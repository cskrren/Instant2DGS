"""Run live 2D initialization, GGGS refinement, CUDA meshing and optional DTU scoring."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CAPS = {24: 270000, 65: 210000, 105: 240000, 37: 410000, 40: 410000, 63: 300000, 69: 300000}
LARGE = {55, 83, 97, 106, 110, 114, 118, 122}
MODES = {"GG_DRIFT": "drift_v6", "GG_FACTORIAL": "ablate_v6",
         "GG_REFINE_AB": "bench_refine", "GG_QUALITY_AB": "quality_v5"}
MESHES = {"half": ["half"], "native": ["live"], "solid": ["solid"],
          "both": ["live", "solid"], "all": ["live", "solid", "half"]}


def flag(key, default="0"):
    value = os.getenv(key, default)
    if value not in ("0", "1"):
        raise ValueError(f"Expected {key}=0 or 1")
    return value == "1"


def configure(n):
    env = os.environ
    modes = [script for key, script in MODES.items() if flag(key)]
    if len(modes) > 1:
        raise ValueError("Use one diagnostic mode at a time")
    mode = modes[0] if modes else "live_joint"
    cap = CAPS.get(n, 450000 if n in LARGE else 1400000)
    mesh = env.setdefault("GG_MESH", "half")
    if mesh not in MESHES:
        raise ValueError(f"Unknown GG_MESH={mesh}")
    if mesh == "half" and n in LARGE:
        env.setdefault("GG_VIEW_CAP", "1100000")
    env.setdefault("GG_AUTO_SORT", "0" if env.get("GG_CAP") else "1")
    env.setdefault("GG_CAP", str(cap))
    env.setdefault("GG_SEED", "42")
    env.setdefault("GG_TIED", "0")
    env.setdefault("GG_BACKEND", "pipeline")
    env.setdefault("GG_DIRECT", "1")
    env.setdefault("GG_FROZEN", "1")
    env.setdefault("IG2_STEPS", "640")
    env.setdefault("REPS", "1")
    env["CUDA_VISIBLE_DEVICES"] = env.get("GPU_START", env.get("CUDA_VISIBLE_DEVICES", "0"))
    if not env["CUDA_VISIBLE_DEVICES"] or "," in env["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("Select one GPU using GPU_START or CUDA_VISIBLE_DEVICES")
    if env["GG_BACKEND"] not in ("pipeline", "legacy"):
        raise ValueError("Use GG_BACKEND=pipeline or legacy")
    if flag("GG_COMPARE") and (mesh == "native" or env["GG_BACKEND"] != "pipeline"):
        raise ValueError("GG_COMPARE needs the continuous depth pipeline")
    for key in ("GG_AUTO_SORT", "GG_TIED", "GG_DIRECT", "GG_PRIORITY"):
        flag(key)
    for key in ("REPS", "MESH_REPS", "GG_CAP", "GG_VIEW_CAP"):
        if int(env.get(key, "1")) <= 0:
            raise ValueError(f"Expected positive {key}")
    if not flag("NO_SAVE"):
        env.pop("NO_SAVE", None)
    elif mode != "live_joint":
        raise ValueError("Use NO_SAVE only for regular Sprint timing")
    for key in ("DENSE_VARIANTS", "GG_SCHEDULE"):
        env.pop(key, None)
    frozen = flag("GG_FROZEN") and mode not in ("bench_refine", "quality_v5", "ablate_v6")
    env.update(JOINT="1", FUSED="1", STRATIFY="0", SPLITS="zfixedx2" if frozen else "zfastx2",
               GATE="1.5", FALLBACK=".01", LR=".00014", END=".000008", COLOR=".45",
               SCALE=".016", OPAC=".14", ROT=".0045", NORMAL=".14")
    # Only fixed-count direct refinement may omit densification statistics.
    if (mode == "live_joint" and frozen and flag("GG_DIRECT") and not flag("GG_TIED")
            and not flag("GG_TRACE") and not flag("DETAIL") and not flag("GG_LEGACY")):
        env["SPLITS"] = "zbothx2"
    supported = mode == "live_joint" and mesh == "half" and env["GG_BACKEND"] == "pipeline"
    grid = env.get("GG_TSDF_GRID", "512")
    if grid not in ("512", "768", "1024") or (grid != "512" and not supported):
        raise ValueError("GG_TSDF_GRID must be 512, or 768/1024 for the half-resolution live pipeline")
    # Preserve explicit kernel benchmarks and diagnostic modes.
    default_filter = supported and env.get("GG_VIEW_KERNEL", "zfullx1") == "zfullx1"
    env.setdefault("GG_SELFFENCE", "1" if default_filter else "0")
    if flag("GG_SELFFENCE") and not default_filter:
        raise ValueError("GG_SELFFENCE=1 requires the half-resolution live pipeline with zfullx1")
    return mode


def outputs(mode, tag):
    if flag("NO_SAVE") or mode == "bench_refine":
        return []
    if mode == "drift_v6":
        return [tag + k for k in "ad"] if flag("GG_PROBE_MESH") else []
    if mode == "ablate_v6":
        return [tag + k for k in "abcdrs"]
    if mode == "quality_v5":
        return [tag + k + "800_half" for k in "ab"]
    return [tag + "800_" + k for k in MESHES[os.environ["GG_MESH"]]]


def verify_inputs(n, data, gt, score):
    prefix = f"DTU/scan{n}/"
    targets = {f"Points/stl/stl{n:03d}_total.ply", f"ObsMask/ObsMask{n}_10.mat",
               f"ObsMask/Plane{n}.mat"}
    count = 0
    for line in (REPO / "benchmarks/dtu.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        folder, relative = name.split("/", 1)
        if name.startswith(prefix):
            path = data / relative
        elif score and folder == "DTU_Official" and relative in targets:
            path = gt / relative
        else:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected input checksum for {path}")
        count += 1
    if not count:
        raise ValueError(f"No DTU benchmark manifest for scan{n}")
    print(f"Verified {count} inputs for scan{n}")


def main():
    parser = argparse.ArgumentParser(prog="./sprint", description=__doc__)
    parser.add_argument("scene", help="DTU scan, e.g. scan24")
    parser.add_argument("tag", nargs="?", help="fresh output label, generated if omitted")
    parser.add_argument("--check-data", action="store_true", help="verify inputs and exit without CUDA")
    args = parser.parse_args()
    tag = args.tag or time.strftime("sprint_%Y%m%d_%H%M%S_") + str(os.getpid())
    if not re.fullmatch(r"scan[1-9][0-9]*", args.scene) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", tag):
        parser.error("Expected scanNN and an optional alphanumeric tag starting with a letter")
    n = int(args.scene[4:])
    mode = configure(n)
    names = outputs(mode, tag)
    data, gt, ref, out = (Path(os.environ[k]) for k in ("DTU", "DTU_GT", "REF", "SPRINT_OUT"))
    evaluator = ref / "scripts/eval_dtu/eval.py"
    available = evaluator.is_file() and (gt / f"Points/stl/stl{n:03d}_total.ply").is_file()
    score = bool(names) and flag("EVAL", "1" if available else "0")
    verify_inputs(n, data, gt, score)
    if args.check_data:
        return
    if score and not evaluator.is_file():
        raise FileNotFoundError(f"Set REF to the original 2DGS checkout. Missing {evaluator}")
    if names and not score:
        print("DTU scoring disabled. Set REF, DTU_GT and EVAL=1 to score the exported mesh.")
    if not (HERE / "libjoint.so").is_file() or not any(REPO.glob("_instantgs*.so")):
        raise FileNotFoundError("Build the Instant2DGS and Sprint extensions first (see README)")
    if os.getenv("GG_DISKS") and not Path(os.environ["GG_DISKS"]).is_file():
        raise FileNotFoundError(os.environ["GG_DISKS"])
    meshes = out / "meshes" / args.scene
    scores = out / "scores"
    if (out / "fits" / args.scene / tag).exists() or any(
            (meshes / (k + ".ply")).exists() or (scores / k / args.scene).exists() for k in names):
        raise FileExistsError("Choose a fresh tag")
    log = out / "log" / f"{args.scene}_{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Run {tag} on {args.scene} · {log}")
    commands = [[sys.executable, "-u", str(HERE / f"{mode}.py"), args.scene, tag]]
    if mode == "live_joint":
        commands[0].append("800")
    if score:
        for key in names:
            commands.append([sys.executable, "-u", str(REPO / "benchmarks/score_dtu.py"),
                             "--repo", str(ref), "--data", str(data), "--gt", str(gt),
                             "--scan", str(n), "--mesh", str(meshes / f"{key}.ply"), "--raw",
                             "--out", str(scores / key / args.scene), "--seed", "0",
                             "--jobs", os.getenv("SCORE_JOBS", "10")])
    with log.open("x") as stream:
        for command in commands:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                if proc.wait():
                    raise SystemExit(proc.returncode)
    for key in names:
        print(f"Mesh: {meshes / (key + '.ply')}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
