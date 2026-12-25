"""Generate deterministic previews from held-out test renders or scored DTU triangles."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def rgb(paths, output, index):
    # One fixed view and center crop for all models. Only the full frame is resampled.
    name = f"{index:05d}.png"
    files = [paths[0] / "gt" / name] + [p / "renders" / name for p in paths]
    frames = [Image.open(f).convert("RGB") for f in files]
    w, h = frames[0].size
    if any(frame.size != (w, h) for frame in frames):
        raise ValueError("Mismatched resolutions")
    tile = min(512, w)
    height = round(h * tile / w)
    crop = min(h, tile // 2)
    x, y = (w - tile) // 2, (h - crop) // 2
    box = (x, y, x + tile, y + crop)
    sheet = Image.new("RGB", ((tile + 4) * len(frames) - 4, height + crop + 4), "#192231")
    for i, frame in enumerate(frames):
        sheet.paste(frame.resize((tile, height), Image.Resampling.LANCZOS), ((tile + 4) * i, 0))
        sheet.paste(frame.crop(box), ((tile + 4) * i, height + 4))
    sheet.save(output, quality=95, method=6)


def geometry(paths, output, camera_file, index):
    import cv2
    from mesh_open3d import _open3d

    o3d = _open3d()
    projection = np.load(camera_file)[f"world_mat_{index}"][:3, :4].astype(np.float64)
    intrinsics, rotation, position, *_ = cv2.decomposeProjectionMatrix(projection)
    center = (position[:3, 0] / position[3, 0]).astype(np.float32)
    width, height = 800, 600
    y, x = np.mgrid[:height, :width].astype(np.float32)
    pixels = np.stack((2 * x + .5, 2 * y + .5, np.ones_like(x)), axis=-1)
    directions = (pixels @ np.linalg.inv(intrinsics).T @ rotation).astype(np.float32)
    rays = o3d.core.Tensor(np.concatenate((np.broadcast_to(center, directions.shape), directions), axis=-1))
    sheet = Image.new("RGB", ((width + 4) * len(paths) - 4, height), "#465362")
    for i, root in enumerate(paths):
        mesh = o3d.io.read_triangle_mesh(str(root / "culled_mesh.ply"))
        if not len(mesh.triangles):
            raise ValueError(f"No triangles for {root}")
        scene = o3d.t.geometry.RaycastingScene(nthreads=8)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        hit = scene.cast_rays(rays, nthreads=8)
        normal = hit["primitive_normals"].numpy() @ rotation.T.astype(np.float32)
        normal[np.sum(normal * (directions @ rotation.T), axis=-1) > 0] *= -1
        key = normal @ np.array([-.40, -.52, -.754], np.float32)
        fill = normal @ np.array([.8, .2, -.5657], np.float32)
        light = .17 + .69 * np.maximum(0, key) + .17 * np.maximum(0, fill)
        color = np.clip((light[..., None] ** .84) * [229, 237, 242], 0, 255).astype(np.uint8)
        color[~np.isfinite(hit["t_hit"].numpy())] = [23, 32, 43]
        sheet.paste(Image.fromarray(color), ((width + 4) * i, 0))
    sheet.save(output, quality=95, method=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--cameras", type=Path, help="DTU cameras.npz for mesh previews")
    parser.add_argument("--index", type=int, default=None)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.cameras:
        geometry(args.paths, args.output, args.cameras, 23 if args.index is None else args.index)
    else:
        rgb(args.paths, args.output, 0 if args.index is None else args.index)
