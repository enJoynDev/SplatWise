import os
import torch
import torchvision
from argparse import ArgumentParser
from scene import Scene, DeformModel
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state


def gate_colors(g):
    # g in [0,1], shape (N,1): closed/static -> blue, open/dynamic -> red
    blue = torch.tensor([0.10, 0.30, 1.00], device=g.device)
    red = torch.tensor([1.00, 0.15, 0.10], device=g.device)
    return blue * (1 - g) + red * g


def main(dataset, iteration, pipeline, n_views, stretch):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        deform = DeformModel(dataset.is_blender, dataset.is_6dof)
        deform.load_weights(dataset.model_path)
        if not deform.use_gate:
            print("No gate.pth found in this model folder. Use a gated model.")
            return

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        xyz = gaussians.get_xyz
        g = deform.gate(xyz)  # (N,1), one value per Gaussian
        gf = g.flatten()
        q = torch.quantile(gf, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=gf.device))
        print(f"Gaussians: {gf.numel()}  mean={gf.mean():.3f}  std={gf.std():.3f}")
        print(f"quantiles 5/25/50/75/95: {[round(v, 3) for v in q.tolist()]}")
        print(f"closed(<0.05): {(gf < 0.05).float().mean() * 100:.1f}%   open(>0.5): {(gf > 0.5).float().mean() * 100:.1f}%")
        for t in (0.005, 0.01, 0.02, 0.03, 0.05):
            print(f"gate<{t}: {(gf < t).float().mean() * 100:.1f}% of Gaussians")

        gc = g
        if stretch:  # rescale to full blue-red range (useful when values are bunched together)
            gc = (g - g.min()) / (g.max() - g.min() + 1e-8)
        colors = gate_colors(gc)

        views = scene.getTestCameras()
        idxs = torch.linspace(0, len(views) - 1, n_views).long().tolist()
        out_dir = os.path.join(dataset.model_path, "gate_viz")
        os.makedirs(out_dir, exist_ok=True)

        for k, i in enumerate(idxs):
            view = views[i]
            time_input = view.fid.unsqueeze(0).expand(xyz.shape[0], -1)
            d_xyz, d_rot, d_scale = deform.step(xyz.detach(), time_input)
            normal = render(view, gaussians, pipeline, background, d_xyz, d_rot, d_scale, dataset.is_6dof)["render"]
            viz = render(view, gaussians, pipeline, background, d_xyz, d_rot, d_scale, dataset.is_6dof,
                         override_color=colors)["render"]
            gt = view.original_image[0:3, :, :]
            # left to right: ground truth | normal render | gate map (blue static, red dynamic)
            torchvision.utils.save_image(torch.cat([gt, normal, viz], dim=2),
                                         os.path.join(out_dir, f"gate_{k:02d}.png"))
        print(f"Saved {len(idxs)} images to {out_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Gate visualisation")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--n_views", default=6, type=int)
    parser.add_argument("--stretch", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    main(model.extract(args), args.iteration, pipeline.extract(args), args.n_views, args.stretch)