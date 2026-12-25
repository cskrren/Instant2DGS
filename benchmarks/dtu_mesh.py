"""Produce masked DTU meshes from one full-view Instant2DGS checkpoint."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
import torch

from mesh_2d import camera_tensor, fuse_gpu, load_cuda, now, render_maps
from mesh_open3d import _open3d
from mesh_views import native_views


def open3d_mesh(cameras, depths, colors, output):
    """Same scalable RGB-D volume and principal point as the 2DGS DTU script."""
    o3d = _open3d()
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=0.004, sdf_trunc=0.016, color_type=integration.TSDFVolumeColorType.RGB8)
    for cam, depth, rgb in zip(cameras, depths.cpu().numpy(), colors.cpu().numpy(), strict=True):
        w, h = cam["W"], cam["H"]
        intrinsics = o3d.camera.PinholeCameraIntrinsic(
            w, h, cam["fx"], cam["fy"], (w - 1) / 2, (h - 1) / 2)
        frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(depth), depth_scale=1.,
            depth_trunc=3., convert_rgb_to_intensity=False)
        volume.integrate(frame, intrinsics, np.asarray(cam["world_to_camera"], np.float64))
    mesh = volume.extract_triangle_mesh()
    if not len(mesh.triangles) or not o3d.io.write_triangle_mesh(str(output), mesh):
        raise RuntimeError(f"Failed to extract mesh at {output}")


@torch.no_grad()
def extract(model, out, repeats):
    cfg = json.loads((model / "config.json").read_text())
    if cfg["eval"] or cfg["resolution"] != 2:
        raise ValueError("Use all DTU views at -r 2 without --eval")
    out.mkdir(parents=True, exist_ok=True)
    render, cameras = native_views(model, -1, None, lanes=3)
    images = Path(cfg["source_path"]) / cfg["images"]

    def background(cam):
        with Image.open(images / (cam["name"] + ".png")) as im:
            return np.asarray(im.getchannel("A").resize((cam["W"], cam["H"]))) < 128

    with ThreadPoolExecutor(max_workers=8) as pool:
        mask = torch.as_tensor(np.stack(list(pool.map(background, cameras))), device="cuda")
    packed = camera_tensor(cameras)
    lib = load_cuda(16)
    samples = []
    for i in range(-2, repeats):
        last = i == repeats - 1
        start = now()
        depth, rgb = render_maps(render, cameras, "median", 0., 3., lib=lib)
        depth.masked_fill_(mask, 0.)
        rendered = now()
        # Match the .004 voxel and .016 truncation of scalable fusion.
        stats = fuse_gpu(lib, packed, depth, rgb, np.zeros(3), 2.048, 512, 4., 1,
                         out / "cuda.ply" if last else None, start=rendered)
        if i >= 0:
            samples.append(1000 * (rendered - start + stats["integrate_s"] + stats["extract_s"]))
        if last:
            open3d_mesh(cameras, depth, rgb, out / "open3d.ply")
        del depth, rgb
    result = dict(views=len(cameras), algorithm_ms=median(samples), samples_ms=samples,
                  grid=512, retries=render.retries, faces=stats["faces"], device=torch.cuda.get_device_name())
    (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    extract(args.model, args.out, args.repeat)
