"""CPU baseline following the bounded RGB-D fusion path in 2DGS."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def _open3d():
    # A standalone Open3D CPU extension can be on sys.path without its GUI package.
    try:
        import pybind as o3d
    except ImportError:
        import open3d as o3d
    return o3d


def fuse_open3d(cameras, depths, colors, center, extent, resolution, max_depth, trunc_voxels, output):
    """Fuse filtered camera-Z images and RGB, crop to a cube and write a colored PLY.

    Times exclude module import and upstream rendering. Transfer covers the
    blocking host copies. Integration includes RGB-D construction. Extraction
    includes the crop, since Open3D's scalable volume has no fixed bounds.
    """
    o3d = _open3d()
    if depths.ndim != 3 or not len(cameras) or len(cameras) != depths.shape[0]:
        raise ValueError("Expected one [H,W] depth image per camera")
    if colors.shape != (*depths.shape, 3) or colors.device != depths.device:
        raise ValueError("Expected [V,H,W,3] RGB images on the same device as depths")
    if depths.dtype != torch.float32 or colors.dtype != torch.uint8:
        raise TypeError("Expected float32 depth and uint8 RGB")
    if not all(np.isfinite(v) and v > 0 for v in (extent, resolution, max_depth, trunc_voxels)):
        raise ValueError("Extent, resolution, maximum depth and truncation must be positive and finite")
    if torch.is_tensor(center):
        center = center.detach().cpu().numpy()
    center = np.asarray(center, dtype=np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a finite 3D box center")

    voxel = float(extent) / resolution
    truncation = voxel * trunc_voxels
    if depths.is_cuda:
        torch.cuda.synchronize(depths.device)
    start = perf_counter()
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=truncation,
                                            color_type=integration.TSDFVolumeColorType.RGB8)
    transfer = 0.
    _, height, width = depths.shape
    for i, camera in enumerate(cameras):
        if (camera["W"], camera["H"]) != (width, height):
            raise ValueError(f"Camera {i} size does not match its RGB-D images")
        intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, camera["fx"], camera["fy"],
                                                       (width - 1) / 2, (height - 1) / 2)
        extrinsic = np.asarray(camera["world_to_camera"], dtype=np.float64)
        # Bound host memory use to one view, with no aliases to the input tensors.
        before = perf_counter()
        depth = depths[i].detach().to("cpu", copy=True).contiguous().numpy()
        rgb = colors[i].detach().to("cpu", copy=True).contiguous().numpy()
        transfer += perf_counter() - before
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(depth), depth_scale=1.,
            depth_trunc=float(max_depth), convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, extrinsic)
    integrated = perf_counter()

    bounds = o3d.geometry.AxisAlignedBoundingBox(center - extent / 2, center + extent / 2)
    mesh = volume.extract_triangle_mesh().crop(bounds)
    extracted = perf_counter()
    vertices, faces = len(mesh.vertices), len(mesh.triangles)
    if not faces:
        raise RuntimeError("Open3D TSDF produced no triangles inside the requested box")
    stats = dict(transfer_s=transfer, integrate_s=integrated - start - transfer,
                 extract_s=extracted - integrated, total_s=extracted - start,
                 vertices=vertices, faces=faces, voxel_size=voxel, sdf_trunc=truncation)
    if output is None:
        return stats
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output), mesh, write_ascii=False):
        raise OSError(f"Open3D failed to write {output}")
    written = perf_counter()
    stats.update(write_s=written - extracted, total_s=written - start, output=str(output))
    return stats
