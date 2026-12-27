"""SelfFence (arXiv:2612.38340): per-view depth and normal filtering before fusion."""
import math

import torch
import torch.nn.functional as F


def _threshold(angles, valid, lib=None):
    """Lower median plus two sample standard deviations, independently per view."""
    count = valid.sum((1, 2), keepdim=True)
    index = (count - 1).clamp_min(0) // 2
    if lib is not None and angles.is_cuda and angles.dtype == torch.float32:
        from mesh_2d import launch
        views = angles.shape[0]
        median = angles.new_empty((views, 1, 1))
        bins = torch.empty((views, 32, 256), device=angles.device, dtype=torch.int32)
        launch(lib.angle_median, angles.contiguous(), valid.contiguous(), views,
               angles[0].numel(), index.int(), median, bins)
    else:
        ordered = angles.masked_fill(~valid, math.inf).flatten(1).sort().values
        median = ordered.gather(1, index.flatten(1)).unsqueeze(-1)
    mean = (angles * valid).sum((1, 2), keepdim=True) / count.clamp_min(1)
    variance = ((angles - mean).square() * valid).sum((1, 2), keepdim=True)
    std = (variance / (count - 1).clamp_min(1)).sqrt()
    return (median + 2 * (std + 1e-8)).masked_fill(count < 100, math.inf)


def depth_mask(depth, rays, rendered, lib=None):
    """Reject grazing rays, then test normal agreement on the surviving pixels."""
    xyz = depth[:, None] * rays
    dy = xyz[:, :, 2:, 1:-1] - xyz[:, :, :-2, 1:-1]
    dx = xyz[:, :, 1:-1, 2:] - xyz[:, :, 1:-1, :-2]
    normal = F.pad(F.normalize(torch.linalg.cross(dy, dx, dim=1), dim=1), (1, 1, 1, 1))

    def angle(v):
        # Surface normals are unoriented.
        return (F.normalize(v, dim=1) * normal).sum(1).abs().clamp_max_(1.).acos_()

    incidence = angle(rays)
    valid = depth > 0
    limit = _threshold(incidence, valid, lib)
    keep = valid & (incidence <= limit.masked_fill(limit > math.pi / 2, math.radians(80)))
    disagreement = angle(rendered)
    return keep & (disagreement <= _threshold(disagreement, keep, lib))


def camera_rays(packed, size):
    """Unproject pixel centers at unit camera-space Z using TSDF intrinsics."""
    h, w = size
    x = torch.arange(w, device=packed.device, dtype=torch.float32)
    y = torch.arange(h, device=packed.device, dtype=torch.float32)
    fx, fy, cx, cy = (p[:, None, None] for p in packed[:, 12:].unbind(-1))
    return torch.stack(torch.broadcast_tensors(
        (x[None, None, :] - cx) / fx, (y[None, :, None] - cy) / fy,
        torch.ones_like(fx)), 1)
