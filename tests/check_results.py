"""Check the released comparison sheets, per-view scores and CUDA timings with the standard library."""
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.summarize import DTU, METHODS, MIP, TNT


def rows(name):
    with (ROOT / "benchmarks" / "results" / name).open() as stream:
        return list(csv.DictReader(stream))


def check_views(scenes, scores, views, training):
    keys = {(scene, method) for scene in scenes for method in METHODS}
    for table in (scores, training):
        assert len(table) == len(keys)
        assert {(r["scene"], r["method"]) for r in table} == keys
    assert sum(int(r["test_views"]) for r in scores) == len(views)
    for scene in scenes:
        identifiers = None
        for method in METHODS:
            def matches(row):
                return row["scene"] == scene and row["method"] == method

            score, = filter(matches, scores)
            train, = filter(matches, training)
            assert int(train["disks"]) > 0 and 0 < float(train["train_s"]) < float("inf")
            samples = list(filter(matches, views))
            assert [int(r["index"]) for r in samples] == list(range(int(score["test_views"])))
            cameras = [r["camera"] for r in samples]
            assert cameras and len(set(cameras)) == len(cameras)
            assert identifiers is None or identifiers == cameras
            identifiers = cameras
            for metric in ("PSNR", "SSIM", "LPIPS"):
                value = fmean(float(r[metric]) for r in samples)
                assert isfinite(value) and isclose(value, float(score[metric]))


def check_mesh():
    samples = rows("mesh_runs.csv")
    assert len(samples) == len(MIP) * 36
    for label, count, table in [("shared", 12, "mesh.csv"), ("idle_at_launch", 24, "mesh_idle.csv")]:
        report = rows(table)
        assert [r["scene"] for r in report] == list(MIP)
        for r in report:
            block = [s for s in samples if s["load"] == label and s["scene"] == r["scene"]]
            assert [int(s["run"]) for s in block] == list(range(1, count + 1))
            assert int(r["repeats"]) == count
            keys = ("render_ms", "integrate_ms", "extract_ms", "algorithm_ms")
            for s in block:
                assert all(0 < float(s[k]) < float("inf") for k in keys)
                assert isclose(sum(float(s[k]) for k in keys[:-1]), float(s["algorithm_ms"]))
            for k in keys:
                assert isclose(median(float(s[k]) for s in block), float(r[k]))


def check_geometry():
    scores = rows("dtu.csv")
    clock = rows("dtu_timings.csv")
    samples = rows("dtu_runs.csv")
    assert len(samples) == len(DTU) * 9 and len(scores) == len(DTU) * 3
    assert [r["scene"] for r in clock] == [f"scan{n}" for n in DTU]
    for r in clock:
        block = [s for s in scores if s["scene"] == r["scene"]]
        assert {s["method"] for s in block} == {"ref", "open3d", "cuda"}
        for s in block:
            pair = float(s["accuracy_mm"]), float(s["completeness_mm"])
            assert all(isfinite(x) and x >= 0 for x in pair)
            assert isclose(fmean(pair), float(s["chamfer_mm"]))
        runs = [s for s in samples if s["scene"] == r["scene"]]
        assert [int(s["run"]) for s in runs] == list(range(1, 10))
        assert isclose(median(float(s["algorithm_ms"]) for s in runs), float(r["cuda_median_ms"]))


if __name__ == "__main__":
    check_views(MIP, rows("mip360.csv"), rows("per_view.csv"), rows("mip360_training.csv"))
    check_views(TNT, rows("tnt_rgb.csv"), rows("tnt_per_view.csv"), rows("tnt_training.csv"))
    check_mesh()
    check_geometry()
    for name in (*MIP, *TNT, *(f"scan{n}" for n in DTU)):
        with (ROOT / "assets" / f"{name}.webp").open("rb") as stream:
            header = stream.read(12)
            assert header[:4] == b"RIFF" and header[8:] == b"WEBP"
    print("Verified per-view scores, mesh medians, DTU distances and comparison sheets.")
