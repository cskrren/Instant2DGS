"""Aggregate per-scene JSON reports without weighting scenes by view count."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

MIP = ("bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai")
DTU = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
TNT = ("truck", "train")
METHODS = ("reference", "default", "quality")


def read(path):
    return json.loads(path.read_text())


def rgb_rows(root, scenes):
    for scene in scenes:
        report = read(root / "rgb" / f"{scene}.json")
        if report["views"] <= 0 or not 0 <= report["max_gt_delta"] <= 1:
            raise ValueError(f"Invalid test split for {scene}")
        if len(report["methods"]) != len(METHODS):
            raise ValueError(f"Expected three methods for {scene}")
        for name, method in zip(METHODS, report["methods"]):
            metrics = {}
            for metric in ("PSNR", "SSIM", "LPIPS"):
                values = method["per_view"][metric]
                if len(values) != report["views"] or not all(map(math.isfinite, values)):
                    raise ValueError(f"Bad {metric} samples for {scene} / {name}")
                score = fmean(values)
                if not math.isclose(score, method["mean"][metric]):
                    raise ValueError(f"Bad {metric} mean for {scene} / {name}")
                metrics[metric] = score
            yield dict(scene=scene, method=name, test_views=report["views"], **metrics)


def mesh_rows(root, scenes, folder="mesh"):
    for scene in scenes:
        report = read(root / folder / f"{scene}.json")
        if not (report["direct_mesh"] and report["renderer"] == "native" and report["depth"] == "median"
                and report["resolution"] == 768 and report["preset"] == "B"
                and report["trunc_voxels"] == 8 and report["backend"] == "gpu"):
            raise ValueError(f"Expected default CUDA settings for {scene}")
        rows = report["runs"]
        if not rows or len({(r["faces"], r["vertices"]) for r in rows}) != 1:
            raise ValueError(f"Inconsistent mesh size for {scene}")
        for r in rows:
            duration = r["render_s"] + r["integrate_s"] + r["extract_s"]
            if not (all(0 < r[k] < math.inf for k in ("render_s", "integrate_s", "extract_s"))
                    and math.isclose(duration, r["algorithm_s"])):
                raise ValueError(f"Invalid timing for {scene}")
        times = {key + "_ms": 1000 * median(r[key + "_s"] for r in rows)
                 for key in ("render", "integrate", "extract", "algorithm")}
        yield dict(scene=scene, train_views=report["views"], vertices=rows[0]["vertices"],
                   faces=rows[0]["faces"], repeats=len(rows), **times)


def dtu_rows(root, scans):
    for scan in scans:
        for method in ("ref", "open3d", "cuda"):
            row = read(root / "scores" / method / f"scan{scan}" / "results.json")
            distances = (row["mean_d2s"], row["mean_s2d"])
            if not all(0 <= x < math.inf for x in distances) or not math.isclose(fmean(distances), row["overall"]):
                raise ValueError(f"Invalid Chamfer components on scan{scan} / {method}")
            yield dict(scene=f"scan{scan}", method=method, accuracy_mm=distances[0],
                       completeness_mm=distances[1], chamfer_mm=row["overall"])


def save(path, rows):
    records = list(rows)
    if not records:
        raise ValueError("No records")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mip", "dtu", "tnt", "all"), default="all")
    parser.add_argument("--scans", nargs="+", type=int, choices=DTU, default=DTU)
    args = parser.parse_args()
    if len(set(args.scans)) != len(args.scans):
        parser.error("Duplicate scan numbers")
    if args.dataset in ("mip", "all"):
        save(args.output / "mip360.csv", rgb_rows(args.root, MIP))
        save(args.output / "mesh.csv", mesh_rows(args.root, MIP))
    if args.dataset == "tnt" or (args.dataset == "all" and any(
            (args.root / "rgb" / f"{s}.json").is_file() for s in TNT)):
        save(args.output / "tnt_rgb.csv", rgb_rows(args.root, TNT))
    if args.dataset in ("dtu", "all"):
        save(args.output / "dtu.csv", dtu_rows(args.root, args.scans))
