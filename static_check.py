import torch
from argparse import ArgumentParser
from scene import Scene, DeformModel
from gaussian_renderer import GaussianModel
from arguments import ModelParams, get_combined_args
from utils.general_utils import safe_state


def main(dataset, iteration):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        deform = DeformModel(dataset.is_blender, dataset.is_6dof)
        deform.load_weights(dataset.model_path)
        xyz = gaussians.get_xyz
        N = xyz.shape[0]
        disp = []
        for t in torch.linspace(0, 1, 20):
            time_input = t.view(1, 1).cuda().expand(N, -1)
            d_xyz, _, _ = deform.step(xyz.detach(), time_input)
            disp.append(d_xyz.norm(dim=-1))
        md = torch.stack(disp).max(0).values  # max movement of each Gaussian over time
        ref = torch.quantile(md, 0.95)
        print(f"Gaussians={N}  p95 max-motion={ref.item():.4f}")
        for f in (0.01, 0.02, 0.05, 0.10):
            print(f"STATIC motion<{f:.2f}*p95: {(md < f * ref).float().mean().item() * 100:.1f}%")


if __name__ == "__main__":
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    main(model.extract(args), args.iteration)