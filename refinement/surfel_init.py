"""Lift trained Instant2DGS surfels into a GGGS initialization.

    python surfel_init.py disks.ply warm2.ply --thickness 0.25

Or call init_gggs(target, source, thickness=.25) before optimizer creation.
Source can be a PLY path or a finalized Instant2DGS GaussianModel. The latter
stays on device. The scene must subsequently set the spatial learning-rate
scale and call target.compute_3D_filter(cameras). Optionally call floor_normal
after that filter is available. No camera transforms or coordinate changes.
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np

_XYZ = ['x', 'y', 'z']
_DC = [f'f_dc_{i}' for i in range(3)]
_REST = [f'f_rest_{i}' for i in range(45)]
_ROT = [f'rot_{i}' for i in range(4)]
_SHAPE = ['opacity', 'scale_0', 'scale_1']
_FIELDS = _XYZ + ['nx', 'ny', 'nz'] + _DC + _REST + _SHAPE + ['scale_2'] + _ROT + ['filter_3D']
_DTYPE = np.dtype([(k, '<f4') for k in _FIELDS])


def _log_ratio(thickness):
    if not 0 < thickness <= 1:
        raise ValueError('thickness must lie in (0, 1] relative to the smaller tangent radius')
    return math.log(thickness)


def _read(source, thickness):
    from plyfile import PlyData

    ratio = _log_ratio(thickness)
    data = PlyData.read(source, mmap='r')
    v = data['vertex'].data
    names = v.dtype.names
    if not len(v) or sorted(k for k in names if k.startswith('scale_')) != ['scale_0', 'scale_1']:
        raise ValueError('expected nonempty two-scale surfels')
    for k in _XYZ + _DC + _SHAPE + _ROT:
        if k not in names or v.dtype[k] != np.float32:
            raise ValueError(f'expected float32 {k}')
    types = {v.dtype[k] for k in names if k.startswith('f_rest_')}
    if not set(_REST).issubset(names) or sum(k.startswith('f_rest_') for k in names) != 45:
        raise ValueError('expected degree-3 SH')
    exponents = None
    if types == {np.dtype('i1')} and 'f_rest_exponent' in data:
        e = data['f_rest_exponent'].data
        if len(e) != (len(v) + 31) // 32 or any(
                k not in e.dtype.names or e.dtype[k] != np.int8 for k in _REST):
            raise ValueError('expected 45 signed exponents for every 32 surfels')
        exponents = np.stack([e[k] for k in _REST], axis=1)
        if (exponents < -126).any():
            raise ValueError('invalid compact SH exponent')
    elif types != {np.dtype('<f4')} or 'f_rest_exponent' in data:
        raise ValueError('expected compact SH plus exponents or float32 SH alone')

    out = np.zeros(len(v), dtype=_DTYPE)
    chunk = 32768
    for lo in range(0, len(v), chunk):
        src, dst = v[lo:lo + chunk], out[lo:lo + chunk]
        for k in _XYZ + _DC + _SHAPE + _ROT:
            dst[k] = src[k]
        # The two tangent axes and the wxyz frame match GGGS. Normal is local Z.
        dst['scale_2'] = np.minimum(src['scale_0'], src['scale_1']) + ratio
        rows = dst.view('<f4').reshape(len(src), -1)
        sh = rows[:, 9:54]
        for j, key in enumerate(_REST):
            sh[:, j] = src[key]
        if exponents is not None:
            exp = exponents[lo // 32:(lo + chunk) // 32]
            np.ldexp(sh, np.repeat(exp, 32, axis=0)[:len(src)], out=sh)
        if not np.isfinite(rows).all() or (np.square(rows[:, 58:62]).sum(axis=1) < 1e-24).any():
            raise ValueError('non-finite surfel or degenerate rotation')
    return out


def convert(source, destination, thickness=.25):
    """Write a new float GGGS PLY. Never replace an existing file."""
    from plyfile import PlyData, PlyElement

    vertices = _read(source, thickness)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        PlyData([PlyElement.describe(vertices, 'vertex')], byte_order='<').write(f)
    return len(vertices)


def init_gggs(target, source, thickness=.25, device=None):
    """Install independent trainable GGGS parameters, leaving source unchanged."""
    import torch

    if target.max_sh_degree != 3 or getattr(target, 'optimizer', None) is not None:
        raise ValueError('expected a fresh degree-3 GGGS model')
    ratio = _log_ratio(thickness)
    with torch.no_grad():
        if isinstance(source, (str, os.PathLike)):
            vertices = _read(source, thickness)
            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            a = torch.from_numpy(vertices.view('<f4').reshape(len(vertices), -1)).to(device)
            xyz, dc = a[:, :3], a[:, 6:9].unsqueeze(1)
            rest = a[:, 9:54].reshape(-1, 3, 15).transpose(1, 2)
            opacity, scales, rotation = a[:, 54:55], a[:, 55:58], a[:, 58:62]
        else:
            p = source.gaussian_parameters
            xyz, dc, opacity, rotation = p.xyz, p.dc, p.opacity, p.rotation
            rest = source.get_features_rest
            # Native Instant2DGS reserves a third column as padding.
            tangent = p.scaling[:, :2]
            scales = torch.cat((tangent, tangent.amin(dim=1, keepdim=True) + ratio), dim=1)
            if device is None:
                device = xyz.device

        n = len(xyz)
        values = [(xyz, (n, 3)), (dc, (n, 1, 3)), (rest, (n, 15, 3)),
                  (opacity, (n, 1)), (scales, (n, 3)), (rotation, (n, 4))]
        if not n or any(t.shape != expected for t, expected in values):
            raise ValueError('unexpected Instant2DGS parameter dimensions')
        # Refine updates these tensors in place. Never alias the 2D source model.
        (target._xyz, target._features_dc, target._features_rest,
         target._opacity, target._scaling, target._rotation) = [
            torch.nn.Parameter(t.to(device=device, dtype=torch.float32, copy=True,
                                    memory_format=torch.contiguous_format)) for t, _ in values]
        sg = target.max_sg_degree
        target._sg_axis = torch.nn.Parameter(target._xyz.new_zeros((n, sg, 3)))
        target._sg_sharpness = torch.nn.Parameter(target._xyz.new_zeros((n, sg)))
        target._sg_color = torch.nn.Parameter(target._xyz.new_zeros((n, sg, 3)))
        target.filter_3D = target._xyz.new_zeros((n, 1))
        target.active_sh_degree, target.active_sg_degree = target.max_sh_degree, sg
    return target


def floor_normal(target, factor=1.):
    """Optional filter-relative lower bound on the new radius, capped at the shorter tangent."""
    import torch

    if not math.isfinite(factor) or factor < 0:
        raise ValueError('expected a finite nonnegative filter factor')
    if factor:
        with torch.no_grad():
            s = target._scaling
            limit = (target.filter_3D[:, 0] * factor).log()
            s[:, 2].copy_(torch.minimum(s[:, :2].amin(dim=1), torch.maximum(s[:, 2], limit)))
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--thickness', type=float, default=.25, help='normal / smaller tangent radius')
    args = parser.parse_args()
    print('Converted', convert(args.source, args.destination, args.thickness), 'surfels')
