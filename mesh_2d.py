"""Export an Instant2DGS checkpoint as a colored, bounded triangle mesh."""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import torch

from mesh_options import add_mesh_arguments, depth_patch_size, resolve_mesh_arguments
from mesh_views import native_views, reference_views


class Grid(ct.Structure):
    _fields_ = [(k, ct.c_float) for k in ("x", "y", "z", "pitch")] + [("n", ct.c_int)]


def load_cuda(patch=32):
    if patch not in (16, 32):
        raise ValueError("Expected depth patch size 16 or 32")
    source = Path(__file__).resolve().parent / "mesh" / "tsdf.cu"
    arch = "sm_%d%d" % torch.cuda.get_device_capability()
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = Path(os.getenv("INSTANTGS_MESH_CACHE", Path.home() / ".cache/instant2dgs"))
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"tsdf-{arch}-{patch}-{key}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            target = Path(tmp) / lib.name
            subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=" + arch, "--shared",
                            "-Xcompiler=-fPIC", f"-DIGS_PATCH={patch}", str(source), "-o", str(target)], check=True)
            target.replace(lib)
    mod = ct.CDLL(str(lib))
    mod.patch = patch
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    mod.angle_median.argtypes = [p, p, i, i, p, p, p, p]
    mod.pack_maps.argtypes = [p, p, p, i, i, i, f, f, p]
    mod.mask_blocks.argtypes = [p, p, i, i, i, Grid, i, p, p, p, p]
    mod.fuse.argtypes = [p, p, p, i, i, i, Grid, f, i, p, i, p, p, p, p]
    mod.mesh_cells.argtypes = [p, i, p, i, p, p, p, p]
    mod.emit_cells.argtypes = [p, i, p, p, p]
    mod.mesh_verts.argtypes = [p, i, p, p, Grid, p, p, p, p, p, p, p]
    mod.pack_ply.argtypes = [p, p, i, p, i, p, p, p]
    return mod


def launch(kernel, *args):
    code = kernel(*(x.data_ptr() if torch.is_tensor(x) else x for x in args),
                  torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"{kernel.__name__} failed with CUDA error {code}")


def now():
    torch.cuda.synchronize()
    return perf_counter()


def focus(cameras):
    # Least-squares intersection of the optical axes, as in 2DGS.
    matrices = np.stack([c["world_to_camera"] for c in cameras]).astype(np.float64)
    r, t = matrices[:, :3, :3], matrices[:, :3, 3:]
    centers = -r.transpose(0, 2, 1) @ t
    dirs = r[:, 2, :, None]
    proj = np.eye(3) - dirs @ dirs.transpose(0, 2, 1)
    center = np.linalg.lstsq(proj.mean(0), (proj @ centers).mean(0), rcond=None)[0]
    radius = np.linalg.norm(centers - center, axis=1).min()
    return center.ravel(), float(radius)


def camera_tensor(cameras):
    rows = [np.r_[c["world_to_camera"][:3].ravel(), c["fx"], c["fy"],
                  (c["W"]-1)*.5, (c["H"]-1)*.5] for c in cameras]
    return torch.as_tensor(np.array(rows, dtype=np.float32), device="cuda")


def _direct_mesh(render, depth_mode, lib):
    if lib is not None and depth_mode == "median":
        return getattr(render, "render_mesh", None)
    return None


def render_maps(render, cameras, depth_mode, alpha_min, max_depth, *, lib=None):
    h, w = cameras[0]["H"], cameras[0]["W"]
    if any((c["H"], c["W"]) != (h, w) for c in cameras):
        raise ValueError("Choose cameras with the same image dimensions")
    depth = torch.empty((len(cameras), h, w), device="cuda", dtype=torch.float32)
    colors = torch.empty((*depth.shape, 3), device="cuda", dtype=torch.uint8)
    direct = _direct_mesh(render, depth_mode, lib)
    if direct is not None:
        direct(depth, colors, alpha_min, max_depth)
        return depth, colors
    buf = depth.new_empty((6, h, w))
    plane = 3 if depth_mode == "expected" else 5
    if lib is not None:
        stream = torch.cuda.current_stream().cuda_stream
        pack = lib.pack_maps
        args = (buf.data_ptr(), depth.data_ptr(), colors.data_ptr(), h*w)
        for i in range(len(cameras)):
            render(i, out=buf)
            if pack(*args, i, plane, alpha_min, max_depth, stream):
                raise RuntimeError(f"CUDA map packing failed for view {i}")
        return depth, colors
    zero = depth.new_zeros(())
    for i in range(len(cameras)):
        image = render(i, out=buf)
        d = image[plane]
        ok = (image[4] >= alpha_min) & (d > 0) & (d < max_depth)
        torch.where(ok, d, zero, out=depth[i])
        colors[i].copy_(image[:3].permute(1, 2, 0).mul(255).round_())
    return depth, colors


def write_ply(path, packed, nv, nf):
    # Keep pinned memory bounded even for a several-hundred-MiB mesh. Copy
    # the next chunk on the current stream while the CPU writes the last one.
    start = perf_counter()
    chunk = min(4 << 20, packed.numel())
    host = torch.empty((2, chunk), device="cpu", dtype=torch.uint8, pin_memory=True)
    buffers = [memoryview(row.numpy()) for row in host]
    ready = [torch.cuda.Event(), torch.cuda.Event()]

    def enqueue(slot, offset):
        part = packed[offset:offset+chunk]
        host[slot, :len(part)].copy_(part, non_blocking=True)
        ready[slot].record()

    enqueue(0, 0)
    waiting = perf_counter()-start
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {nv}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 f"element face {nf}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        for i, offset in enumerate(range(0, packed.numel(), chunk)):
            slot = i % 2
            t = perf_counter()
            if offset+chunk < packed.numel():
                enqueue(1-slot, offset+chunk)
            ready[slot].synchronize()
            waiting += perf_counter()-t
            f.write(buffers[slot][:min(chunk, packed.numel()-offset)])
    return waiting


def fuse_gpu(lib, cameras, depth, colors, center, extent, n, trunc_voxels, min_views,
             output, dense=False, *, start=None):
    """Fuse RGB-D and extract the surface. Supply prepacked cameras for timed runs.

    A null output skips validation, packing and PLY I/O for benchmark repetitions.
    """
    if (not depth.is_cuda or depth.device != colors.device or depth.dtype != torch.float32 or
            colors.dtype != torch.uint8 or not depth.is_contiguous() or not colors.is_contiguous() or
            depth.ndim != 3 or colors.shape != (*depth.shape, 3) or len(cameras) != len(depth) or
            depth.device.index != torch.cuda.current_device()):
        raise ValueError("Expected contiguous float32 [V,H,W] and uint8 [V,H,W,3] on current GPU")
    if n % 8 or not 8 <= n <= 1024 or not 1 <= len(cameras) <= 65535:
        raise ValueError("Resolution must be a multiple of 8 in [8,1024] and 1..65535 views")
    v, h, w = depth.shape
    cams = cameras if torch.is_tensor(cameras) else camera_tensor(cameras)
    if (cams.device != depth.device or cams.dtype != torch.float32 or cams.shape != (v, 16)
            or not cams.is_contiguous() or cams.data_ptr() % 16):
        raise ValueError("Expected aligned, contiguous float32 camera rows [V,16] on current GPU")
    if start is None:
        start = now()
    pitch = extent / n
    grid = Grid(*(np.asarray(center) - extent / 2), pitch, n)
    total_blocks = (n // 8)**3
    blocks, expanded, ranges, count = None, None, None, total_blocks
    if not dense:
        # The four range tables cover 1x1, 1x2, 2x1 and 2x2 depth patches.
        patch = lib.patch
        ranges = torch.empty((4*v, (h+patch-1)//patch, (w+patch-1)//patch, 2),
                             device="cuda", dtype=torch.float32)
        mask = torch.zeros(total_blocks, dtype=torch.int32, device="cuda")
        expanded = torch.empty_like(mask, dtype=torch.uint8)
        launch(lib.mask_blocks, cams, depth, v, w, h, grid, math.ceil((trunc_voxels+1)/8),
               mask, expanded, ranges)
        blocks = torch.nonzero(expanded).reshape(-1)
        count = len(blocks)
        if not count:
            raise ValueError("No observed depth in bounds. Check center, extent or max-depth")
    field = torch.empty(n**3, device="cuda", dtype=torch.float32)
    rgb = torch.empty(n**3, device="cuda", dtype=torch.int32)
    launch(lib.fuse, cams, depth, colors, v, w, h, grid, trunc_voxels*pitch, min_views,
           blocks, count, field, rgb, ranges)
    integrated = now()

    # One bit per cell. Compact in grid order via prefix sums over 1024-cell groups.
    valid = torch.zeros(n**3 // 8, dtype=torch.uint8, device="cuda")
    counts = torch.empty((n**3 + 1023) // 1024, dtype=torch.int32, device="cuda")
    launch(lib.mesh_cells, field, n, blocks, count, expanded, valid, counts)
    ends = counts.cumsum(0, dtype=torch.int32)
    num = int(ends[-1].item())
    if not 0 < num <= (2**31-256)//7:
        raise ValueError(f"Invalid number of occupied cells {num}. Check camera bounds and resolution")
    cells = torch.empty(num, dtype=torch.int64, device="cuda")
    launch(lib.emit_cells, valid, n, ends, cells)
    index = torch.empty_like(rgb)
    points = torch.empty((num, 3), dtype=torch.float32, device="cuda")
    color = torch.empty_like(points, dtype=torch.uint8)
    triangles = torch.empty((6*num, 3), dtype=torch.int32, device="cuda")
    total = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch(lib.mesh_verts, cells, num, field, rgb, grid, valid, index, points, color, triangles, total)
    nf = int(total.item())
    if not 0 < nf <= 6*num:
        raise RuntimeError(f"Invalid triangle count {nf}")
    extracted = now()
    stats = dict(integrate_s=integrated-start, extract_s=extracted-integrated, total_s=extracted-start,
                 vertices=num, faces=nf, voxel_size=pitch, sdf_trunc=trunc_voxels*pitch,
                 block_fraction=count/total_blocks)
    if output is None:
        return stats

    del field, rgb, index, valid, counts, ends, cells, ranges
    packed = torch.empty(num*15 + nf*13, device="cuda", dtype=torch.uint8)
    error = torch.zeros_like(total)
    launch(lib.pack_ply, points, color, num, triangles, nf, packed, error)
    if error.item():
        raise RuntimeError("Nonfinite vertex or invalid face")
    checked = perf_counter()
    transfer = write_ply(output, packed, num, nf)
    end = perf_counter()
    stats.update(pack_s=checked-extracted, transfer_s=transfer, write_s=end-checked-transfer,
                 total_s=end-start, output=str(output))
    return stats


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--iteration", type=int, default=-1)
    add_mesh_arguments(parser)
    parser.add_argument("--backend", choices=["gpu", "dense", "open3d"], default="gpu")
    parser.add_argument("--center", type=float, nargs=3)
    parser.add_argument("--extent", type=float, help="Side length in scene units")
    parser.add_argument("--max-depth", type=float)
    parser.add_argument("--alpha-min", type=float, default=0.)
    parser.add_argument("--min-views", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1, help="Measured runs (only the last run writes a PLY)")
    parser.add_argument("--warmup", type=int, nargs="?", const=1, default=0,
                        help="Untimed warm-up runs (one if no count is supplied)")
    a = parser.parse_args(argv)
    resolve_mesh_arguments(parser, a)
    if a.warmup < 0:
        parser.error("Expected a nonnegative warm-up count")
    if a.output.suffix.lower() != ".ply" or a.repeat < 1 or not 0 <= a.alpha_min <= 1:
        parser.error("Expected a .ply output, positive repeats and alpha in [0,1]")
    if a.output.name == "point_cloud.ply" or (a.output.parent.resolve() == a.model.resolve()
            and a.output.stem in {"input", "config", "results", "cameras", "per_view"}):
        parser.error("Use a separate output path to protect Gaussian checkpoints")
    return a


@torch.no_grad()
def export_mesh(a, *, live=None):
    a.output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if a.renderer == "native":
        queued = a.depth == "median" and a.alpha_min == 0. and a.backend != "open3d"
        render, cameras = native_views(a.model, a.iteration, a.views, live=live,
                                       lanes=a.lanes if queued else 0)
    else:
        render, cameras = reference_views(a.model, a.iteration, a.views, live=live)
    loaded = now()
    lib = None
    if a.backend == "open3d":
        from mesh_open3d import fuse_open3d, _open3d
        _open3d()
        if a.min_views != 1:
            raise ValueError("Open3D does not support min-views")
    else:
        lib = load_cuda(depth_patch_size(cameras[0]["W"], cameras[0]["H"], a.patch))
        packed_cameras = camera_tensor(cameras)
    origin, radius = focus(cameras)
    center = origin if a.center is None else np.array(a.center)
    extent = a.extent if a.extent is not None else 2*radius
    max_depth = a.max_depth if a.max_depth is not None else 2*radius
    if (not np.isfinite(center).all() or not 1 <= a.min_views <= len(cameras) or
            not all(math.isfinite(x) and x > 0 for x in (extent, max_depth, a.trunc_voxels))):
        raise ValueError("Check center, bounds, min-views and truncation")
    ready = now()
    meta = dict(model=str(a.model), live=live is not None, renderer=a.renderer, backend=a.backend,
                views=len(cameras), device=torch.cuda.get_device_name(),
                preset=a.preset, resolution=a.resolution, trunc_voxels=a.trunc_voxels,
                direct_mesh=_direct_mesh(render, a.depth, lib) is not None,
                center=center.tolist(), extent=extent, max_depth=max_depth,
                alpha_min=a.alpha_min, depth=a.depth, min_views=a.min_views, iteration=a.iteration,
                warmup=a.warmup, load_s=loaded-start, init_s=ready-loaded, runs=[],
                lanes=len(getattr(render, "streams", [])), patch=lib.patch if lib else None)
    print(json.dumps(meta), flush=True)
    for k in range(-a.warmup, a.repeat):
        output = a.output if k == a.repeat-1 else None
        begin = now()
        depth, colors = render_maps(render, cameras, a.depth, a.alpha_min, max_depth, lib=lib)
        rendered = now()
        if a.backend == "open3d":
            result = fuse_open3d(cameras, depth, colors, center, extent, a.resolution, max_depth,
                                 a.trunc_voxels, output)
        else:
            result = fuse_gpu(lib, packed_cameras, depth, colors, center, extent, a.resolution,
                              a.trunc_voxels, a.min_views, output, a.backend == "dense", start=rendered)
        result["render_s"] = rendered - begin
        result["algorithm_s"] = result["render_s"] + result["integrate_s"] + result["extract_s"]
        if output:
            result["render_to_ply_s"] = now() - begin
        del depth, colors
        if k >= 0:
            meta["runs"].append(result)
            print(json.dumps(result), flush=True)
    meta["retries"] = getattr(render, "retries", 0)
    meta["medians"] = {key: median(run[key] for run in meta["runs"])
                       for key in ("render_s", "integrate_s", "extract_s", "algorithm_s")}
    print(json.dumps({"medians": meta["medians"]}), flush=True)
    meta["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    meta["elapsed_s"] = perf_counter() - start
    a.output.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
    return meta


def export_after_training(args, scene):
    output = getattr(args, "mesh_output", None) or Path(args.model_path) / "mesh.ply"
    argv = ["-m", str(args.model_path), "-o", str(output), "--iteration", str(args.iterations)]
    # A saved training config can predate the preset and depth options.
    for key in ("preset", "resolution", "trunc_voxels", "depth", "renderer", "views", "patch", "lanes"):
        value = getattr(args, "mesh_" + key, None)
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    return export_mesh(options(argv), live=(scene, args.compact_box_mult))


if __name__ == "__main__":
    export_mesh(options())
