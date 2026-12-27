"""Reproduce the Sprint DTU experiment, one independent fit per scan."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median
import subprocess

ROOT = Path(__file__).resolve().parent
SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)


def row(out, tag, n, filtered, grid):
    scene = f"scan{n}"
    folder = out / "fits" / scene / tag
    live = json.loads((folder / "live.json").read_text())
    runs = [json.loads(line) for line in (folder / "speed.jsonl").read_text().splitlines()]
    score = json.loads((out / "scores" / f"{tag}800_half" / scene / "results.json").read_text())
    mesh = live["half"]
    if not (live["name"] == scene and live["tag"] == tag and live["steps"] == 800
            and live["ig2_steps"] == 640 and len(runs) == 3
            and all(r["splits"] == "zbothx2" and r["fused_adam"] and r["indexed_ncc"] and r["seed"] == 42 for r in runs)
            and mesh.get("selffence", False) == filtered
            and mesh.get("grid", 512) == grid
            and mesh.get("trunc_voxels", 4.0) == (4.5 if grid == 1024 else 4.0)
            and (not filtered or "normals" in mesh["verified"])
            and mesh["kernel"] == ("zfullx1" if filtered else "vmapx1") and len(mesh["mesh_samples"]) == 16
            and all(k in mesh["verified"] for k in ("depth", "rgb", "vertices_rgb", "oriented_faces"))):
        raise ValueError(f"Unexpected Sprint configuration for {scene}")
    times = dict(init_s=live["train_s"], refine_s=median(r["seconds"] for r in runs),
                 restore_s=live["restore_s"], mesh_s=median(mesh["mesh_samples"]))
    cd = (score["mean_d2s"] + score["mean_s2d"]) / 2
    if not (math.isclose(sum(times.values()), mesh["algorithm_s"])
            and all(0 < v < math.inf for v in times.values())
            and 0 <= cd < math.inf and math.isclose(cd, score["overall"])):
        raise ValueError(f"Invalid timing or score for {scene}")
    return dict(scene=scene, grid=grid, selffence=filtered, accuracy_mm=score["mean_d2s"], completeness_mm=score["mean_s2d"],
                chamfer_mm=cd, **times, algorithm_s=mesh["algorithm_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="new run label, starting with a letter")
    parser.add_argument("--scans", type=int, nargs="+", choices=SCANS, default=SCANS)
    parser.add_argument("--summary-only", action="store_true", help="read existing results without training")
    parser.add_argument("--v1", action="store_true", help="reproduce v1.0 without SelfFence")
    parser.add_argument("--grid", type=int, choices=(512, 768, 1024), default=512,
                        help="TSDF grid resolution per axis (default: 512)")
    args = parser.parse_args()
    if args.v1 and args.grid != 512:
        parser.error("--v1 requires the original 512 grid")
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", args.tag) or len(set(args.scans)) != len(args.scans):
        parser.error("Expected a valid label and distinct scan numbers")
    out = Path(os.getenv("SPRINT_OUT", ROOT / "output/sprint")).resolve()
    if not args.summary_only:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GG_")}
        env.update(EVAL="1", GG_COMPARE="1", GG_SELFFENCE="0" if args.v1 else "1", GG_SEED="42", REPS="3", MESH_REPS="16",
                   MESH_WARMUP="2", GG_TSDF_GRID=str(args.grid), GG_MESH="half", IG2_STEPS="640", NO_SAVE="0", SPRINT_OUT=str(out))
        for n in args.scans:
            subprocess.run([str(ROOT / "sprint"), f"scan{n}", args.tag], env=env, check=True)
    rows = [row(out, args.tag, n, not args.v1, args.grid) for n in args.scans]
    target = out / (args.tag + "_" + "-".join(str(n) for n in args.scans) + ".csv")
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(target)
    print(f"{len(rows)} scans · mean Chamfer {fmean(r['chamfer_mm'] for r in rows):.5f} mm · "
          f"mean algorithm time {fmean(r['algorithm_s'] for r in rows):.4f} s")


if __name__ == "__main__":
    main()
