"""Render only test RGB with the external, unmodified 2DGS renderer."""
import argparse
from pathlib import Path
import sys

import torch
from PIL import Image


@torch.no_grad()
def export(repo, scene, model, images, out):
    # The two implementations have Python modules with the same names.
    # Run this script as a separate process in the 2DGS environment.
    sys.path.insert(0, str(repo.resolve()))
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    from scene.dataset_readers import readColmapSceneInfo
    from utils.camera_utils import cameraList_from_camInfos

    parser = argparse.ArgumentParser()
    pipeline = PipelineParams(parser).extract(parser.parse_args([]))
    data = readColmapSceneInfo(str(scene), images, True)
    opts = argparse.Namespace(resolution=-1, data_device="cuda")
    views = cameraList_from_camInfos(data.test_cameras, 1., opts)
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(model / "point_cloud/iteration_30000/point_cloud.ply"))
    background = torch.zeros(3, device="cuda")
    for folder in ("renders", "gt"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    for i, camera in enumerate(views):
        rgb = render(camera, gaussians, pipeline, background)["render"]
        for folder, image in (("gt", camera.original_image[:3]), ("renders", rgb)):
            if not torch.isfinite(image).all():
                raise ValueError(f"Non-finite {folder} at view {i}")
            # Match utils.render_utils.save_img_u8 in the original repository.
            pixels = image.permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            Image.fromarray(pixels).save(out / folder / f"{i:05d}.png")
    (out / "views.txt").write_text("".join(v.image_name + "\n" for v in views))
    print(f"Rendered {len(views)} reference views")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--images", required=True)
    args = parser.parse_args()
    export(args.repo, args.scene, args.model, args.images, args.out)
