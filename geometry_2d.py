"""Inspect an InstantGS-2D checkpoint with the official diff_surfel_rasterization backend.

Use -m MODEL -o OUT --test-views 0 1 for held-out geometry only. Add --steps 8
--train-views 8 for a short, fixed-count geometry refinement. The input model
is never changed. All distances are in the original COLMAP scene units.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.graphics_utils import world_to_camera
from utils.system_utils import CFG_ARGS_FILENAME, point_cloud_path, search_for_max_iteration


def check_finite(label, *values):
    if not torch.stack([torch.isfinite(x.detach()).all() for x in values]).all().item():
        raise FloatingPointError(f"Nonfinite {label}")


def load_view(cameras, index, resolution, background):
    from diff_surfel_rasterization import GaussianRasterizationSettings
    from utils.image_prefetch import decode_rgb, image_shape

    row = cameras.indices[index]
    meta = cameras.info[row]
    with Image.open(meta.image_path) as image:
        pixels = np.empty(image_shape(image.size, resolution), np.uint8)
        decode_rgb(image, pixels)
    _, h, w = pixels.shape
    device = background.device
    gt = torch.from_numpy(pixels).to(device=device, dtype=torch.float32).div_(255)
    tx, ty = math.tan(meta.fov_x / 2), math.tan(meta.fov_y / 2)
    pose = world_to_camera(cameras.rotations[row], cameras.translations[row], dtype=np.float32)
    view = torch.tensor(pose.T.copy(), device=device)
    # Transposed world-to-camera and projection matrices, as in 2DGS.
    near, far = 0.01, 100.
    q = far / (far - near)
    projection = view.new_tensor([[1 / tx, 0, 0, 0], [0, 1 / ty, 0, 0],
                                  [0, 0, q, 1], [0, 0, -near * q, 0]])
    settings = GaussianRasterizationSettings(
        image_height=h, image_width=w, tanfovx=tx, tanfovy=ty, bg=background,
        scale_modifier=1., viewmatrix=view, projmatrix=(view @ projection).contiguous(),
        sh_degree=3, campos=(-view[3, :3] @ view[:3, :3].T).contiguous(),
        prefiltered=False, debug=False)
    return meta.image_name, settings, gt


def surface_normals(depth, camera):
    """Central differences of unprojected points, in world coordinates."""
    h, w = depth.shape
    # Match 2DGS depth_to_normal's ray convention (principal point W/2,H/2).
    x = (torch.arange(w, device=depth.device) * (2. / w) - 1.) * camera.tanfovx
    y = (torch.arange(h, device=depth.device) * (2. / h) - 1.) * camera.tanfovy
    points = torch.stack((depth * x, depth * y[:, None], depth), dim=-1)
    down = points[2:, 1:-1] - points[:-2, 1:-1]
    right = points[1:-1, 2:] - points[1:-1, :-2]
    normal = F.normalize(torch.cross(down, right, dim=-1), dim=-1)
    return F.pad(normal @ camera.viewmatrix[:3, :3].T, (0, 0, 1, 1, 1, 1))


def render(camera, geometry, appearance, depth_ratio):
    from diff_surfel_rasterization import GaussianRasterizer

    xyz, log_scales, rotation = geometry
    opacity, sh = appearance
    rgb, _, aux = GaussianRasterizer(raster_settings=camera)(
        means3D=xyz, means2D=torch.zeros_like(xyz), shs=sh, opacities=opacity,
        scales=log_scales.exp(), rotations=F.normalize(rotation, dim=-1))
    if aux.shape != (7, *rgb.shape[1:]):
        raise ValueError(f"Expected the official 7-channel 2DGS auxiliary map, got {aux.shape}")
    check_finite("reference rasterizer output", rgb, aux)
    alpha = aux[1]
    if not (alpha > 0).any().item():
        raise ValueError("Empty geometry map, check the source cameras and 2DGS build")
    # Avoid 0/0 on uncovered pixels, including during backpropagation.
    expected = aux[0] / alpha.clamp_min(1.e-8)
    depth = torch.lerp(expected, aux[5], depth_ratio)
    normal = aux[2:5].permute(1, 2, 0) @ camera.viewmatrix[:3, :3].T
    surface = surface_normals(depth, camera)
    check_finite("depth or normals", expected, depth, surface, normal)
    return dict(rgb=rgb, alpha=alpha, depth=depth, depth_expected=expected, depth_median=aux[5],
                normal=normal, surface_normal=surface, distortion=aux[6])


def refine(args, scene, config, background, geometry, appearance):
    from utils.loss_utils import ssim

    count = min(args.steps, args.train_views, len(scene.train_cameras.indices))
    indices = np.linspace(0, len(scene.train_cameras.indices) - 1, count, dtype=int).tolist()
    views = [load_view(scene.train_cameras, i, config["resolution"], background) for i in indices]
    for t in geometry:
        t.requires_grad_(True)
    rates = (1.e-5 * float(scene.radius), 1.e-3, 5.e-4)
    optim = torch.optim.Adam([dict(params=[p], lr=rate) for p, rate in zip(geometry, rates)])
    history = []
    for step in range(args.steps):
        name, camera, gt = views[step % count]
        optim.zero_grad(set_to_none=True)
        maps = render(camera, geometry, appearance, args.depth_ratio)
        rgb = maps["rgb"]
        photo = 0.8 * F.l1_loss(rgb, gt) + 0.2 * (1 - ssim(rgb, gt))
        dist = maps["distortion"].mean()
        surface = maps["surface_normal"] * maps["alpha"].detach()[..., None]
        consistency = (1 - (maps["normal"] * surface).sum(-1)).mean()
        loss = photo + args.lambda_dist * dist + args.lambda_normal * consistency
        check_finite("loss", loss, photo, dist, consistency)
        loss.backward()
        if any(t.grad is None for t in geometry):
            raise RuntimeError("Missing gradient in geometry refinement")
        grad_norm = torch.nn.utils.clip_grad_norm_(geometry, 1., error_if_nonfinite=True)
        optim.step()
        check_finite("updated parameters", *geometry)
        row = dict(step=step + 1, train_index=indices[step % count], image=name,
                   total=loss.item(), photometric=photo.item(), distortion=dist.item(),
                   normal_consistency=consistency.item(), grad_norm=grad_norm.item())
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    return history


def preview(path, values):
    Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def export_view(path, name, camera, target, maps):
    path.mkdir(parents=True, exist_ok=True)
    arrays = {k: t.detach().cpu().numpy() for k, t in maps.items()}
    arrays["rgb"] = arrays["rgb"].transpose(1, 2, 0)
    arrays["gt"] = target.permute(1, 2, 0).cpu().numpy()
    h, w = arrays["alpha"].shape
    intrinsics = np.array([[w / (2 * camera.tanfovx), 0, w / 2],
                           [0, h / (2 * camera.tanfovy), h / 2], [0, 0, 1]], dtype=np.float32)
    np.savez_compressed(path / "geometry.npz", **arrays, image_name=name,
                        world_to_camera=camera.viewmatrix.T.cpu().numpy(), K=intrinsics)
    for key in ("rgb", "gt", "alpha"):
        preview(path / f"{key}.png", arrays[key])
    mask = arrays["alpha"] > 0
    for key in ("normal", "surface_normal"):
        n = arrays[key]
        unit = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.e-8)
        preview(path / f"{key}.png", (unit * 0.5 + 0.5) * mask[..., None])
    ranges = {}
    for key in ("depth", "distortion"):
        values = arrays[key]
        lo, hi = np.percentile(values[mask], [1, 99])
        if key == "distortion":
            lo = 0.
        ranges[key] = [float(lo), float(hi)]
        preview(path / f"{key}.png", mask * (values - lo) / max(hi - lo, 1.e-12))
    mse = np.square(np.clip(arrays["rgb"], 0, 1) - arrays["gt"]).mean(dtype=np.float64)
    return dict(image=name, size=[w, h], psnr=-10 * math.log10(max(float(mse), 1.e-15)),
                mean_alpha=float(arrays["alpha"].mean()), mean_distortion=float(arrays["distortion"].mean()),
                png_ranges=ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model-path", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-s", "--source-path", type=Path, help="override the saved COLMAP scene path")
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--test-views", type=int, nargs="+", default=[0], help="zero-based indices in the test split")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--train-views", type=int, default=8, help="number of evenly spaced training views")
    parser.add_argument("--lambda-dist", type=float, default=1.)
    parser.add_argument("--lambda-normal", type=float, default=.05)
    parser.add_argument("--depth-ratio", type=float, default=0., help="0 for expected depth and 1 for median depth")
    args = parser.parse_args()
    if args.steps < 0 or args.train_views < 1 or not 0 <= args.depth_ratio <= 1:
        parser.error("need nonnegative steps, positive train-views and depth-ratio in [0,1]")
    if not all(0 <= v < math.inf for v in (args.lambda_dist, args.lambda_normal)):
        parser.error("regularization weights must be finite and nonnegative")
    from scene.dataset_readers import read_colmap_scene_info
    from scene.gaussian_model import GaussianModel

    config = json.loads((args.model_path / CFG_ARGS_FILENAME).read_text())
    if not config.get("eval"):
        parser.error("held-out testing requires an InstantGS-2D checkpoint trained with --eval")
    if args.source_path:
        config["source_path"] = str(args.source_path.resolve())
    config.setdefault("resolution", -1)
    scene = read_colmap_scene_info(config["source_path"], config["images"], True, require_point_cloud=False)
    if len(set(args.test_views)) != len(args.test_views) or any(
            i < 0 or i >= len(scene.test_cameras.indices) for i in args.test_views):
        parser.error(f"provide distinct test indices from 0 through {len(scene.test_cameras.indices) - 1}")
    iteration = search_for_max_iteration(args.model_path) if args.iteration == -1 else args.iteration
    source = Path(point_cloud_path(args.model_path, iteration))
    model = GaussianModel()
    model.load_ply(str(source))
    params = model.gaussian_parameters
    geometry = (params.xyz.detach().clone(), params.scaling[:, :2].detach().contiguous(),
                params.rotation.detach().clone())
    appearance = (model.get_opacity.detach().contiguous(), model.get_features.detach().contiguous())
    check_finite("input parameters", *geometry, *appearance)
    background = geometry[0].new_full((3,), float(config.get("white_background", False)))
    result = dict(checkpoint=str(source.resolve()), splats=len(geometry[0]), steps=args.steps,
                  backend="diff_surfel_rasterization", depth_ratio=args.depth_ratio,
                  normal_space="world, alpha-weighted disk normals and unit surface normals",
                  lambda_normal=args.lambda_normal, lambda_dist=args.lambda_dist, train=[], test={})
    if args.steps:
        out = (args.output / "refined").resolve()
        if out == args.model_path.resolve():
            parser.error("the refined model must be separate from the input model")
        result["train"] = refine(args, scene, config, background, geometry, appearance)
        with torch.no_grad():
            params.xyz.copy_(geometry[0])
            params.scaling[:, :2].copy_(geometry[1])
            params.rotation.copy_(geometry[2])
            refined_iteration = iteration + args.steps
            checkpoint = point_cloud_path(out, refined_iteration)
            model.save_ply(checkpoint)
            result["refined_checkpoint"] = checkpoint
            config.update(model_path=str(out), iterations=refined_iteration)
            (out / CFG_ARGS_FILENAME).write_text(json.dumps(config, indent=2) + "\n")
    with torch.no_grad():
        for i in args.test_views:
            name, camera, gt = load_view(scene.test_cameras, i, config["resolution"], background)
            maps = render(camera, geometry, appearance, args.depth_ratio)
            summary = export_view(args.output / "test" / f"{i:05d}", name, camera, gt, maps)
            result["test"][str(i)] = summary
            print(f"test {i} {name} PSNR {summary['psnr']:.3f} dB", flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
