"""Generate Sprint's CUDA sources in a new scratch directory. No GPU is needed."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from graph_patch import once


REVISION = "23b418c2f0f19b30b251acad6fe13445dae968c7"
HERE = Path(__file__).resolve().parent


def checkout(source, out):
    git = ["git", "-C", str(source)]
    if not (source / "submodules/diff-gaussian-rasterization/setup.py").is_file():
        raise ValueError("Point GGGS_ROOT at the GGGS checkout described in the README")
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected GGGS {REVISION}, found {revision}")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "scene", "arguments", "utils",
                          "gaussian_renderer", "submodules"], check=True)
    # Only tracked source from the pinned commit. No local binaries or build caches.
    archive = subprocess.check_output(git + ["archive", REVISION, "LICENSE.md",
                                           "submodules/diff-gaussian-rasterization",
                                           "submodules/simple-knn", "submodules/warp-patch-ncc"])
    out.mkdir()
    subprocess.run(["tar", "-xf", "-", "-C", str(out)], input=archive, check=True)
    knn = out / "submodules/simple-knn/simple_knn.cu"
    knn.write_text("#include <cfloat>\n" + knn.read_text())


def patch(root, name, *args):
    subprocess.run([sys.executable, str(HERE / (name + "_patch.py")), str(root), *args], check=True)


def modify_base(base):
    (base / ".sprint-work").touch()
    for name in ("graph", "sparse", "event", "cull"):
        patch(base, name)
    cu = base / "cuda_rasterizer"
    config = cu / "config.h"
    text, count = re.subn(r"int BLOCK_([XY]) += 16", r"int BLOCK_\1 = 8", config.read_text())
    if count != 2:
        raise ValueError("Unexpected GGGS tile size")
    config.write_text(text)
    for name in ("render_forward.cu", "render_backward.cu"):
        path = cu / name
        path.write_text(once(path.read_text(), "dim3(BLOCK_X / 2, BLOCK_Y / 2)",
                             "dim3(BLOCK_X / 2, 32 / (BLOCK_X / 2))"))
    setup = base / "setup.py"
    setup.write_text(once(setup.read_text(), '"--use_fast_math",',
                          '"--use_fast_math",\n                    "-Xptxas=-v",'))


def generate(source, out, ordered):
    if not __debug__:
        raise RuntimeError("Source generation requires Python assertions")
    checkout(source, out)
    base = out / "submodules/diff-gaussian-rasterization"
    modify_base(base)
    os.environ.update(GG_LOCAL="36", GG_UNROLL="2", GG_QUICK_ROUNDS="3")
    shared = ("grad", "spill", "long", "compact", "warp", "pack", "early")
    # Training uses a 2x crop, a higher alpha cut-off and T <= 0.02.
    # Mesh rendering uses the entire frame and T <= 0.01.
    variants = {
        "zfastx2": ("thin", "quick"),
        "zfixedx2": ("thin", "quick", "frozen"),
        "zbothx2": ("thin", "quick", "frozen", "queue", "nostat"),
        "zfullx1": ("quick",),
        "vmapx1": ("quick", "maponly"),
        "vsmallx1": ("quick", "maponly", "shortspill"),
    }
    if ordered:
        variants["zordx2"] = (*variants["zfastx2"], "ordered")
        variants["zordfixedx2"] = (*variants["zfixedx2"], "ordered")
        subprocess.run([sys.executable, str(HERE / "ordered_normals.py"),
                        str(out / "ordered.cu")], check=True)
    for key, features in variants.items():
        root = out / key
        shutil.copytree(base, root, ignore=shutil.ignore_patterns("third_party"))
        (root / "third_party").symlink_to(base / "third_party", target_is_directory=True)
        crop = key[-1]
        os.environ["GG_STOP"] = ".02" if crop == "2" else ".01"
        if crop == "2":
            patch(root, "crop", crop)
        for feature in shared + features:
            patch(root, feature)
        print(f"Generated {key}", flush=True)
    (out / "variants.txt").write_text("\n".join(variants) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gggs", type=Path)
    parser.add_argument("out", type=Path, help="a new directory for generated sources")
    parser.add_argument("--ordered", action="store_true", help="also generate diagnostic kernels")
    opt = parser.parse_args()
    generate(opt.gggs.resolve(), opt.out.resolve(), opt.ordered)
