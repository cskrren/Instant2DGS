"""Validate compact / float round-trip and compare saved renders with official 2DGS."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry_2d import load_view, render
from scene.dataset_readers import read_colmap_scene_info
from scene.gaussian_model import GaussianModel
from utils.system_utils import point_cloud_path, search_for_max_iteration


@torch.no_grad()
def check(model_path, exported):
    config = json.loads((model_path / "config.json").read_text())
    assert config["eval"]
    it = search_for_max_iteration(model_path)
    m = GaussianModel()
    m.load_ply(point_cloud_path(model_path, it))
    assert m.get_scaling.size(1) == 2
    assert torch.all(m.gaussian_parameters.scaling[:, 2] == -20)
    copy = GaussianModel()
    copy.load_ply(exported)
    rounding = {}
    for key in ("get_xyz", "get_scaling", "get_rotation", "get_opacity", "get_features"):
        a, b = getattr(m, key), getattr(copy, key)
        rounding[key] = (a - b).abs().max().item()
        assert torch.isfinite(a).all() and torch.equal(a, b), key
    del a, b, copy
    cams = read_colmap_scene_info(config["source_path"], config["images"], True, require_point_cloud=False)
    params = m.gaussian_parameters
    geometry = (params.xyz, params.scaling[:, :2].contiguous(), params.rotation)
    appearance = (m.get_opacity.contiguous(), m.get_features.contiguous())
    background = params.xyz.new_full((3,), float(config.get("white_background", False)))
    method = f"ours_{it}"
    images = model_path / "test" / method
    per_view = json.loads((model_path / "per_view.json").read_text())[method]["PSNR"]
    rows = []
    for i in range(len(cams.test_cameras.indices)):
        key = f"{i:05d}.png"
        name, cam, gt = load_view(cams.test_cameras, i, config["resolution"], background)
        output = render(cam, geometry, appearance, 0.)
        def read(kind):
            with Image.open(images / kind / key) as img:
                return torch.from_numpy(np.array(img)).to(device=gt.device).permute(2, 0, 1) / 255.
        assert torch.allclose(gt, read("gt"), atol=1/255), name
        rgb = output["rgb"].clamp(0., 1.)
        def psnr(a, b):
            return -10 * math.log10(max(1.e-15, float((a-b).square().mean())))
        rows.append(dict(view=key, image=name, native=per_view[key], reference=psnr(rgb, gt),
                         pair=psnr(rgb, read("renders")), alpha=float(output["alpha"].mean())))
    assert len(rows) == len(per_view) and rows
    mean = {k:statistics.fmean(r[k] for r in rows) for k in ["native", "reference", "pair", "alpha"]}
    return {"disks":len(params.xyz), "round_trip_max_abs":rounding, "psnr_db_and_alpha":mean, "test":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path, required=True)
    parser.add_argument("--float-ply", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.float_ply), indent=2, allow_nan=False))
