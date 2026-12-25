"""Use one GT image and one RGB metric implementation for every method."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image
import torch

from utils.image_utils import ImageMetrics, load_lpips


def pixels(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).contiguous()


@torch.no_grad()
def compare(paths, out):
    if len(paths) < 2:
        raise ValueError("Need at least two methods")
    names = sorted(p.name for p in (paths[0] / "gt").glob("*.png"))
    if not names:
        raise ValueError("Empty test set")
    for path in paths:
        for folder in ("gt", "renders"):
            if sorted(p.name for p in (path / folder).glob("*.png")) != names:
                raise ValueError(f"Mismatched file list in {path / folder}")

    models = [ImageMetrics(load_lpips()) for _ in paths]
    max_delta = 0
    for name in names:
        gt = pixels(paths[0] / "gt" / name)
        for path, metrics in zip(paths, models, strict=True):
            other_gt = pixels(path / "gt" / name)
            prediction = pixels(path / "renders" / name)
            if prediction.shape != gt.shape or other_gt.shape != gt.shape:
                raise ValueError(f"Resolution mismatch at {path}/{name}")
            delta = int((gt.short() - other_gt).abs().max())
            if delta > 1:
                raise ValueError(f"GT differs by {delta} levels at {path}/{name}")
            max_delta = max(delta, max_delta)
            metrics.add([(prediction.cuda(), gt.cuda())])

    report = dict(views=len(names), max_gt_delta=max_delta, filenames=names, methods=[])
    for metrics in models:
        values = {k: v.tolist() for k, v in metrics.per_view_scores().items()}
        mean = {k: fmean(v) for k, v in values.items()}
        print(mean)
        report["methods"].append(dict(mean=mean, per_view=values))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("methods", nargs="+", type=Path, help="directories with renders/ and gt/")
    args = parser.parse_args()
    compare(args.methods, args.out)
