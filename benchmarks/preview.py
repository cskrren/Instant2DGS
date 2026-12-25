"""Render a matched DTU photo, original 2DGS and two scored Sprint meshes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.getenv("SPRINT_OUT", ROOT / "output/sprint"))


def open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        if exc.name != "open3d":
            raise
        import pybind as o3d
    return o3d

# View and upper-left corner of the inspection crop, chosen from the RGB photos.
# Source images are 1554 x 1162. The evaluation masks instead use 1600 x 1200.
REGIONS = {
    24: (23, 812, 410),    # stepped gable and windows
    40: (31, 520, 140),    # lintel and opening
    65: (23, 480, 467),    # orbit and nasal cavity
    83: (23, 506, 191),    # nose, eyes and beard
    97: (23, 620, 579),    # upper tin rim and adjacent packaging
    105: (23, 535, 208),   # muzzle and eyes
    110: (31, 527, 754),   # hands and crossed legs
}
BACKGROUND = (22, 30, 40)
HIGHLIGHT = (245, 177, 83)
TILE = 518
ZOOM_H = 292
THUMB_H = 387
GAP = 5
HEAD = 79
LABELS = ("Input photo", "Original 2DGS", "Sprint baseline", "Sprint optimized")
METHODS = ("input", "ref", "old", "new")


def camera(data, view):
    """Use the training crop's calibration, in coordinates of the scored meshes."""
    import numpy as np
    o3d = open3d()
    from colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat

    col = data / "sparse" / "0"
    poses = read_extrinsics_binary(col / "images.bin")
    by_name = {Path(p.name).stem: p for p in poses.values()}
    pose = by_name[f"{view:04d}"]
    intr = read_intrinsics_binary(col / "cameras.bin")[pose.camera_id]
    if intr.model != "PINHOLE":
        raise ValueError(intr.model)
    fx, fy, cx, cy = intr.params
    w, h = intr.width, intr.height
    with Image.open(data / "images" / pose.name) as f:
        raw = f.copy()
    if raw.size != (w, h) or raw.mode != "RGBA":
        raise ValueError((raw.size, raw.mode))
    center_rot = qvec2rotmat(pose.qvec)
    center = -center_rot.T @ pose.tvec
    with np.load(data / "cameras.npz") as cal:
        scale = cal["scale_mat_0"]
        np.testing.assert_allclose(scale[:3, :3], scale[0, 0] * np.eye(3))
        np.testing.assert_allclose(scale, cal[f"scale_mat_{view}"])
    # Match original2d/scripts/eval_dtu/evaluate_single_scene.py exactly.
    eye = center * scale[0, 0] + scale[:3, 3]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    sensor = np.stack(((xx + .5 - cx) / fx, (yy + .5 - cy) / fy, np.ones_like(xx)), axis=-1)
    sensor = sensor.astype(np.float32)
    rot = center_rot.astype(np.float32)
    rays = np.empty((h, w, 6), np.float32)
    rays[:, :, :3] = eye
    rays[:, :, 3:] = sensor @ rot
    photo = Image.new("RGB", raw.size, BACKGROUND)
    alpha = raw.getchannel("A")
    photo.paste(raw, (0, 0), alpha)
    params = dict(image=pose.name, size=[w, h], intrinsics=intr.params.tolist(),
                  eye_mm=eye.tolist(), world_to_camera_rotation=rot.tolist())
    return photo, np.asarray(alpha) >= 128, o3d.core.Tensor(rays), rot, sensor, params


def render(folder, rays, rot, sensor, mask, threads):
    """Flat triangle normals, two-sided lighting in the camera frame, no smoothing."""
    import numpy as np
    o3d = open3d()

    path = folder / "culled_mesh.ply"
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not len(mesh.triangles):
        raise ValueError(f"Missing triangles at {path}")
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    result = scene.cast_rays(rays, nthreads=threads)
    hit = np.isfinite(result["t_hit"].numpy())
    n = result["primitive_normals"].numpy() @ rot.T
    n[np.sum(n * sensor, axis=-1) > 0] *= -1
    key = np.maximum(0, n @ np.array([-.40, -.52, -.754], np.float32))
    fill = np.maximum(0, n @ np.array([.8, .2, -.5657], np.float32))
    lum = (.17 + .69 * key + .17 * fill) ** .84
    frame = np.clip(lum[..., None] * np.array([229, 237, 242], np.float32), 0, 255).astype(np.uint8)
    frame[~hit] = BACKGROUND
    metric = json.loads((folder / "results.json").read_text())
    iou = (hit & mask).sum() / (hit | mask).sum()
    if not np.isfinite(metric["overall"]) or iou < .55:
        raise ValueError(f"Check camera alignment and coverage at {path} ({iou})")
    return Image.fromarray(frame), dict(
        mesh=str(path), triangles=len(mesh.triangles), chamfer_mm=metric["overall"],
        mesh_sha256=sha256(path.read_bytes()).hexdigest(),
        image_sha256=sha256(frame.tobytes()).hexdigest(), mask_iou=float(iou))


def draw_sheet(frames, labels, captions, box, dest):
    sheet = Image.new("RGB", (len(frames) * (TILE + GAP) - GAP, HEAD + THUMB_H + GAP + ZOOM_H),
                      (14, 20, 28))
    title = ImageFont.load_default(size=31)
    sub = ImageFont.load_default(size=21)
    draw = ImageDraw.Draw(sheet)
    for i, (frame, label, caption) in enumerate(zip(frames, labels, captions, strict=True)):
        offset = (TILE + GAP) * i
        draw.text((offset + 15, 4), label, font=title, fill="#e9f1f8")
        draw.text((offset + 15, 45), caption, font=sub, fill="#adc0d3")
        preview = frame.resize((TILE, THUMB_H), Image.Resampling.LANCZOS)
        sheet.paste(preview, (offset, HEAD))
        sheet.paste(frame.crop(box), (offset, HEAD + THUMB_H + GAP))
        l, t, r, b = box
        shape = (offset + round(l * TILE / frame.width), HEAD + round(t * THUMB_H / frame.height),
                 offset + round(r * TILE / frame.width) - 1, HEAD + round(b * THUMB_H / frame.height) - 1)
        draw.rectangle(shape, outline=HIGHLIGHT, width=3)
        draw.line((offset, HEAD + THUMB_H + 2, offset + TILE - 1, HEAD + THUMB_H + 2),
                  fill=HIGHLIGHT, width=2)
    sheet.save(dest, compress_level=3)
    sheet.save(dest.with_suffix(".webp"), quality=94, method=5)


def save_views(dest, frames, meta):
    """Write a self-consistent sheet and manifest from the four original RGB frames."""
    if len(frames) != len(METHODS) or meta['scene'] != dest.name:
        raise ValueError(f"Unexpected frame count or scene at {dest}")
    box = tuple(meta["crop"])
    if (box[2] - box[0], box[3] - box[1]) != (TILE, ZOOM_H):
        raise ValueError(f"Unexpected crop size at {dest}")
    if any(frame.mode != "RGB" or list(frame.size) != meta['size'] for frame in frames):
        raise ValueError(f"Unexpected frame dimensions or format at {dest}")
    if box[0] < 0 or box[1] < 0 or box[2] > frames[0].width or box[3] > frames[0].height:
        raise ValueError(f"Invalid crop at {dest}")
    stats = {k: meta['results'][k] for k in METHODS[1:]}
    for k, frame in zip(METHODS[1:], frames[1:], strict=True):
        if sha256(frame.tobytes()).hexdigest() != stats[k]['image_sha256']:
            raise ValueError(f"RGB image hash mismatch for {dest.name}/{k}")
    captions = [f"DTU {dest.name[4:]}   /   camera {meta['camera']:04d}"]
    for k, run in zip(METHODS[1:], ("30k", meta["old"], meta["new"]), strict=True):
        captions.append(f"{run}   /   Chamfer {stats[k]['chamfer_mm']:.3f} mm")
    labels = LABELS if meta['old'] != meta['new'] else (*LABELS[:2], "Repeat A", "Repeat B")
    dest.mkdir(parents=True, exist_ok=True)
    for k, frame in zip(METHODS, frames, strict=True):
        frame.save(dest / f"{k}.png", compress_level=3)
        frame.crop(box).save(dest / f"{k}_crop.png")
    draw_sheet(frames, labels, captions, box, dest.with_suffix(".png"))
    digest = sha256(dest.with_suffix(".webp").read_bytes()).hexdigest()
    meta = dict(meta, labels=labels, methods=METHODS, results=stats, webp_sha256=digest)
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


def process(scan, args):
    import numpy as np

    view, x, y = REGIONS[scan]
    name = f"scan{scan}"
    dirs = [args.reference / name]
    dirs.extend(args.scores / f"{tag}800_half" / name for tag in (args.old, args.new))
    for folder in dirs:
        for fname in ("results.json", "culled_mesh.ply"):
            if not (folder / fname).is_file():
                raise FileNotFoundError(folder / fname)
    photo, mask, rays, rot, sensor, params = camera(args.data / name, view)
    box = (x, y, x + TILE, y + ZOOM_H)
    if box[2] > photo.width or box[3] > photo.height:
        raise ValueError(box)
    dest = args.out / name
    frames = [photo]
    stats = {}
    for k, folder in zip(METHODS[1:], dirs, strict=True):
        frame, record = render(folder, rays, rot, sensor, mask, args.threads)
        frames.append(frame)
        stats[k] = record
        print(name, k, record["triangles"], round(record["mask_iou"], 4), flush=True)
    meta = dict(scene=name, camera=view, crop=box, **params,
                results=stats, old=args.old, new=args.new,
                changed_pixels=int(np.any(np.asarray(frames[-2]) != np.asarray(frames[-1]), axis=-1).sum()))
    save_views(dest, frames, meta)
    print("done", name, "differing preview pixels", meta["changed_pixels"], flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(os.getenv("GGGS_ROOT", ROOT / "refinement/official")) / "scene"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scans", nargs="+", default=list(REGIONS), type=int, choices=tuple(REGIONS))
    p.add_argument("--old", default="v5old")
    p.add_argument("--new", default="v5final")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", type=Path, default=OUTPUT / "views")
    p.add_argument("--reference", type=Path, default=OUTPUT / "scores/ref")
    p.add_argument("--scores", type=Path, default=OUTPUT / "scores")
    p.add_argument("--data", type=Path, default=Path(os.getenv("DTU", ROOT / "data/DTU")))
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads needs to be positive")
    if not all(tag and Path(tag).name == tag for tag in [args.old, args.new]):
        p.error("expected run names for --old and --new")
    for s in args.scans:
        process(s, args)
