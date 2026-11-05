import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.time_utils import DeformNetwork
import os
from utils.system_utils import searchForMaxIteration
from utils.general_utils import get_expon_lr_func


class GateNet(nn.Module):
    """Predicts a gate g in (0,1) per Gaussian from its canonical position."""
    def __init__(self, n_freq=6, width=64):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq).float())
        in_dim = 3 + 3 * 2 * n_freq
        self.net = nn.Sequential(
            nn.Linear(in_dim, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )
        # start with the gate mostly open (~0.88) so training begins like the baseline
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, x):
        xf = x.unsqueeze(-1) * self.freqs
        enc = torch.cat([x, torch.sin(xf).flatten(1), torch.cos(xf).flatten(1)], dim=-1)
        return torch.sigmoid(self.net(enc))


class DeformModel:
    def __init__(self, is_blender=False, is_6dof=False):
        self.deform = DeformNetwork(is_blender=is_blender, is_6dof=is_6dof).cuda()
        self.gate = GateNet().cuda()
        # turn the gate on for training with:  SPLATWISE_GATE=1 python train.py ...
        self.use_gate = (os.environ.get("SPLATWISE_GATE", "0") == "1") and not is_6dof
        self.last_gate = None
        self.skip_thr = float(os.environ.get("SPLATWISE_SKIP", "0"))
        self.optimizer = None
        self.spatial_lr_scale = 5

    def step(self, xyz, time_emb):
        if not self.use_gate:
            return self.deform(xyz, time_emb)
        g = self.gate(xyz)  # (N, 1)
        self.last_gate = g
        if self.skip_thr > 0 and not torch.is_grad_enabled():
            # inference only: closed Gaussians get zero deformation and skip the network
            idx = (g.squeeze(-1) >= self.skip_thr).nonzero().squeeze(1)
            N = xyz.shape[0]
            dx, dr, ds = self.deform(xyz[idx], time_emb[idx])
            gm = g[idx]
            d_xyz = xyz.new_zeros(N, 3).index_put((idx,), dx * gm)
            d_rotation = xyz.new_zeros(N, 4).index_put((idx,), dr * gm)
            d_scaling = xyz.new_zeros(N, 3).index_put((idx,), ds * gm)
            return d_xyz, d_rotation, d_scaling
        d_xyz, d_rotation, d_scaling = self.deform(xyz, time_emb)
        return d_xyz * g, d_rotation * g, d_scaling * g

    def train_setting(self, training_args):
        l = [
            {'params': list(self.deform.parameters()),
             'lr': training_args.position_lr_init * self.spatial_lr_scale,
             "name": "deform"}
        ]
        if self.use_gate:
            l.append({'params': list(self.gate.parameters()), 'lr': 1e-3, "name": "gate"})
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.deform_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                       lr_final=training_args.position_lr_final,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.deform_lr_max_steps)

    def save_weights(self, model_path, iteration):
        out_weights_path = os.path.join(model_path, "deform/iteration_{}".format(iteration))
        os.makedirs(out_weights_path, exist_ok=True)
        torch.save(self.deform.state_dict(), os.path.join(out_weights_path, 'deform.pth'))
        if self.use_gate:
            torch.save(self.gate.state_dict(), os.path.join(out_weights_path, 'gate.pth'))

    def load_weights(self, model_path, iteration=-1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, "deform"))
        else:
            loaded_iter = iteration
        weights_path = os.path.join(model_path, "deform/iteration_{}/deform.pth".format(loaded_iter))
        self.deform.load_state_dict(torch.load(weights_path))
        gate_path = os.path.join(model_path, "deform/iteration_{}/gate.pth".format(loaded_iter))
        if os.path.exists(gate_path):
            self.gate.load_state_dict(torch.load(gate_path))
            self.use_gate = True
        else:
            self.use_gate = False

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "deform":
                lr = self.deform_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr