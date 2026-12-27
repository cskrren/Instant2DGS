"""Check the released DTU metrics, paired timings, V6 diagnostics and matched WebP sheets."""
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import random
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "results"
SCANS = [f"scan{n}" for n in (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)]
METHODS = ("ref", "v5old", "v5final")


def read(name):
    with (DATA / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def indexed(name, *columns):
    records = read(name)
    result = {tuple(r[k] for k in columns): r for r in records}
    assert len(records) == len(result), f"Duplicate keys in {name}"
    return result


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12), (a, b)


def check_geometry():
    scores = indexed("dtu", "scene", "method")
    assert set(scores) == {(s, m) for s in SCANS for m in METHODS}
    cd = {key: float(r["chamfer_mm"]) for key, r in scores.items()}
    for key, r in scores.items():
        a, b = float(r["accuracy_mm"]), float(r["completeness_mm"])
        assert 0 < a < 20 and 0 < b < 20
        close((a + b) / 2, cd[key])
    for method, expected in zip(METHODS, (0.755694, 0.585973, 0.595543)):
        assert round(fmean(cd[s, method] for s in SCANS), 6) == expected
    assert [s for s in SCANS if cd[s, "v5final"] >= cd[s, "ref"]] == ["scan40"]

    delta = {s: cd[s, "v5final"] - cd[s, "v5old"] for s in SCANS}
    assert sum(x < 0 for x in delta.values()) == 6
    assert round(100 * (delta["scan110"] + delta["scan24"]) / sum(delta.values()), 1) == 97.7

    views = json.loads((DATA / "views.json").read_text())
    assert [v["scene"] for v in views] == [f"scan{n}" for n in (24, 40, 65, 83, 97, 105, 110)]
    gallery = (DATA / "README.md").read_text()
    for v in views:
        scene = v["scene"]
        assert (v["old"], v["new"]) == METHODS[1:]
        assert v["labels"] == ["Input photo", "Original 2DGS", "Sprint baseline", "Sprint optimized"]
        assert v["methods"] == ["input", "ref", "old", "new"]
        assert v["image"] == f"{v['camera']:04d}.png"
        x, y, x2, y2 = v["crop"]
        assert (x2 - x, y2 - y) == (518, 292)
        assert 0 <= x < x2 <= v["size"][0] and 0 <= y < y2 <= v["size"][1]
        for key, method in zip(v["methods"][1:], METHODS):
            close(v["results"][key]["chamfer_mm"], cd[scene, method])
        image = (ROOT / "assets" / f"{scene}.webp").read_bytes()
        assert image[:4] == b"RIFF" and image[8:12] == b"WEBP"
        assert sha256(image).hexdigest() == v["webp_sha256"]
        assert f"../../assets/{scene}.webp" in gallery


def check_timings():
    mesh = indexed("mesh_pairs", "scene", "repeat")
    refine = indexed("refine_pairs", "scene", "repeat")
    checks = indexed("mesh_checks", "scene")
    timings = read("dtu_timings")
    stages = ("init_s", "refine_s", "restore_s", "mesh_s", "algorithm_s")
    for rows, means in ((read("baseline_timings"), [598.52, 593.49, 1.24, 59.71, 1252.95]),
                        (timings, [590.75, 536.88, 1.24, 29.31, 1158.18])):
        assert [r["scene"] for r in rows] == SCANS
        for r in rows:
            close(r["algorithm_s"], sum(float(r[k]) for k in stages[:-1]))
        assert [round(1000 * fmean(float(r[k]) for r in rows), 2) for k in stages] == means
    assert len(mesh) == 240 and len(refine) == 120 and len(checks) == 15
    assert sum(int(r["views"]) for r in timings) == 855
    for r in timings:
        scene = r["scene"]
        close(r["refine_s"], median(float(r[f"refine_{i}_s"]) for i in (1, 2, 3)))
        check = checks[scene,]
        assert check["views"] == r["views"] and r["lanes"] == "6"
        assert all(len(bytes.fromhex(check[k])) == 32 for k in ("depth", "rgb", "vertices_rgb", "oriented_faces"))
        for key in ("render_s", "integrate_s", "extract_s", "mesh_s"):
            close(r[key], median(float(mesh[scene, str(i)][key]) for i in range(16)))
    for row in mesh.values():
        for prefix in ("legacy_", ""):
            stages = [float(row[prefix + k]) for k in ("render_s", "integrate_s", "extract_s")]
            assert min(stages) > 0
            close(sum(stages), row[prefix + "mesh_s"])
        assert float(row["mesh_s"]) < float(row["legacy_mesh_s"]) and row["faster"] == "1"
    for row in refine.values():
        assert int(row["tight_capacity"]) < int(row["legacy_capacity"])
        assert 0 < float(row["sprint_s"]) < float(row["legacy_s"])
    for rows, count, expected in (
        (mesh, 16, {"legacy_mesh_s": 57.33, "mesh_s": 29.31}),
        (refine, 8, {"legacy_s": 595.48, "tight_only_s": 584.04, "sprint_s": 555.43}),
    ):
        for key, target in expected.items():
            medians = [median(float(rows[s, str(i)][key]) for i in range(count)) for s in SCANS]
            assert round(1000 * fmean(medians), 2) == target
    assert round(fmean(float(r["algorithm_s"]) for r in timings), 6) == 1.158177


def check_diagnostics():
    trials = indexed("v6/trials", "scene", "seed", "config")
    groups = indexed("v6/blocks", "scene", "seed")
    assert set(groups) == {(s, "42") for s in SCANS} | {
        (s, seed) for s in ("scan24", "scan110", "scan118") for seed in ("43", "44", "45")}
    assert len(trials) == 144
    for key, block in groups.items():
        group = [trials[key + (c,)] for c in "abcdrs"]
        assert {int(r["order"]) for r in group} == set(range(1, 7))
        assert len({r["initial_sha256"] for r in group}) == 1
        for row in group:
            assert int(row["peak"]) <= int(row["cap"])
            close((float(row["d2s_mm"]) + float(row["s2d_mm"])) / 2, row["cd_mm"])
        a, b, c, d, r, s = (float(row["cd_mm"]) for row in group)
        old, new = (a + r) / 2, (d + s) / 2
        for label, value in (("old", old), ("new", new), ("tight_only", b), ("skip_only", c),
                             ("combined", new - old), ("tight_effect", ((b - old) + (new - c)) / 2),
                             ("skip_effect", ((c - old) + (new - b)) / 2), ("interaction", new - c - b + old)):
            close(block[label], value)
    for r in read("v6/summary"):
        values = [float(groups[s, "42"][r["metric"]]) for s in SCANS]
        close(fmean(values), r["mean_mm"])
        close(median(values), r["median_mm"])
        if r["metric"] == "combined":
            rng = random.Random(42)
            means = sorted(sum(rng.choices(values, k=15)) / 15 for _ in range(10000))
            close(means[249], r["low_mm"])
            close(means[9749], r["high_mm"])
    ordered = read("v6/ordered")
    assert [r["scene"] for r in ordered] == SCANS
    assert sum(int(r["geometry_equal"]) for r in ordered) == 6
    for r in ordered:
        assert r["repeat_equal"] == r["capacity_equal"] == "1"
        assert r["repeat_snapshot_diff"] == r["capacity_snapshot_diff"] == "0"
        close(float(r["new_cd_mm"]) - float(r["old_cd_mm"]), r["delta_mm"])


def check_release():
    scores = indexed("v1/scenes", "scene", "version")
    rounds = indexed("v1/rounds", "scene", "version", "round")
    ref = indexed("dtu", "scene", "method")
    assert len(scores) == 30 and len(rounds) == 120
    for scene in SCANS:
        a, b = (scores[scene, version] for version in ("v0.7", "v1.0"))
        assert a["initial_sha256"] == b["initial_sha256"]
        for row in (a, b):
            close(row["cd_mm"], (float(row["d2s_mm"]) + float(row["s2d_mm"])) / 2)
            samples = [rounds[scene, row["version"], str(i)] for i in range(4)]
            for field in ("train_ms", "refine_ms", "restore_ms", "mesh_ms", "total_ms"):
                close(row[field], median(float(r[field]) for r in samples))
        assert float(b["total_ms"]) < float(a["total_ms"])
        assert (float(b["cd_mm"]) < float(ref[scene, "ref"]["chamfer_mm"])) == (scene != "scan40")
    for pair in read("v1/paired"):
        field = pair["metric"]
        changes = [float(scores[s, "v1.0"][field]) - float(scores[s, "v0.7"][field]) for s in SCANS]
        close(fmean(changes), pair["delta"])
        assert sum(v < 0 for v in changes) == int(pair["lower_scenes"])
    views = json.loads((DATA / "v1/views.json").read_text())
    assert len({v["scene"] for v in views}) == 7
    for v in views:
        scene = v["scene"]
        close(v["ref"]["chamfer_mm"], ref[scene, "ref"]["chamfer_mm"])
        close(v["ours"]["chamfer_mm"], scores[scene, "v1.0"]["cd_mm"])
        image = ROOT / "assets/v1" / (scene + ".webp")
        assert sha256(image.read_bytes()).hexdigest() == v["webp_sha256"]


if __name__ == "__main__":
    check_release()
    print("Verified v1.0 against original 2DGS and v0.7: 15 scans, 120 timed rounds, 7 matched views.")
    check_geometry()
    check_timings()
    check_diagnostics()
    print("Verified 15 DTU scans, 7 comparison sheets, 120 refinement triples, 240 mesh pairs and 174 V6 scores.")
