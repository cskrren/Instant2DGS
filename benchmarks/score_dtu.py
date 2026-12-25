"""Call the original 2DGS mask culling and DTU evaluator with reproducible sampling."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from functools import partial
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import numpy as np


def filter_components(source, dest, o3d):
    mesh = o3d.io.read_triangle_mesh(str(source))
    labels, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    if not len(counts) or max(counts) < 50:
        raise ValueError("No connected component has at least 50 faces")
    mesh.remove_triangles_by_mask(counts[np.asarray(labels)] < counts.max())
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if not o3d.io.write_triangle_mesh(str(dest), mesh):
        raise OSError(dest)


def cull(scripts, scan, mesh, target, data):
    # Isolate the GPU mask pass from the CPU worker pool used for sampling.
    import cv2
    import trimesh

    sys.path.insert(0, scripts)
    import evaluate_single_scene as upstream

    def dilate(mask, footprint):
        # Retain upstream's disk footprint, including the behavior at the image edge.
        binary = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        return cv2.dilate(binary, np.asarray(footprint, np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

    original = trimesh.Trimesh.update_vertices

    def reindex(self, mask, inverse=None):
        # Avoid dropping faces twice on Trimesh 5. Upstream applies the original face mask.
        if inverse is None and np.asarray(mask).dtype == bool:
            inverse = np.zeros(len(mask), dtype=np.int64)
            inverse[mask] = np.arange(np.count_nonzero(mask))
        return original(self, mask, inverse=inverse)

    with patch.object(trimesh.Trimesh, "update_vertices", reindex), \
            patch.object(upstream, "binary_dilation", dilate):
        upstream.cull_scan(scan, mesh, target, data)


def score(args):
    try:
        import open3d as o3d
    except ImportError:
        import pybind as o3d
        sys.modules["open3d"] = o3d
    scripts = (args.repo / "scripts/eval_dtu").resolve()
    scene = args.data / f"scan{args.scan}"
    images = list((scene / "images").glob("*.png"))
    if not images or len(images) != len(list((scene / "mask").glob("*.png"))):
        raise ValueError(f"Missing or inconsistent DTU inputs at {scene}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty results directory at {out}")
    source = args.mesh.resolve(strict=True)
    if args.raw:
        source = out / "fuse_post.ply"
        filter_components(args.mesh, source, o3d)
    target = out / "culled_mesh.ply"
    subprocess.run([sys.executable, __file__, "_cull", str(scripts), str(args.scan),
                    str(source), str(target), str(scene.resolve())], check=True)
    script = scripts / "eval.py"
    argv = [str(script), "--data", str(target), "--scan", str(args.scan), "--mode", "mesh",
            "--dataset_dir", str(args.gt.resolve()), "--vis_out_dir", str(out)]
    rng = np.random.default_rng

    def seeded(seed=None):
        return rng(args.seed if seed is None else seed)

    with patch.object(sys, "argv", argv), patch.object(np.random, "default_rng", seeded), \
            patch.object(mp, "Pool", partial(mp.Pool, processes=args.jobs)):
        runpy.run_path(str(script), run_name="__main__")
    values = json.loads((out / "results.json").read_text())
    mean = (values["mean_d2s"] + values["mean_s2d"]) / 2
    if not math.isfinite(mean) or not math.isclose(mean, values["overall"]):
        raise ValueError("Invalid Chamfer distance")
    manifest = dict(dataset="dtu", scene=scene.name, raw=args.raw, seed=args.seed, jobs=args.jobs,
                    mesh=str(args.mesh.absolute()), fast_dilation=True,
                    script_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in scripts.glob("*.py")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    score_record = dict(dataset="dtu", scene=scene.name, metrics=values)
    (out / "score.json").write_text(json.dumps(score_record, allow_nan=False) + "\n")
    print(values)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_cull"]:
        cull(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for field in ("repo", "data", "gt", "mesh", "out"):
            parser.add_argument("--" + field, type=Path, required=True)
        parser.add_argument("--scan", type=int, required=True)
        parser.add_argument("--jobs", type=int, default=8)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--raw", action="store_true", help="Apply the 2DGS largest-component filter")
        args = parser.parse_args()
        if args.jobs < 1:
            parser.error("jobs must be positive")
        os.environ.update(OMP_NUM_THREADS=str(args.jobs), LOKY_MAX_CPU_COUNT=str(args.jobs))
        score(args)
