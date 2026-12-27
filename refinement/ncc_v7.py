"""Indexed NCC for the fixed-count v1.0 refinement path."""
import ctypes as ct
import os
from pathlib import Path
import torch

_LIB = ct.CDLL(str(Path(os.getenv('NCC_V7_LIB', Path(__file__).with_name('libncc_v7.so'))).resolve()))
void, i32, real = ct.c_void_p, ct.c_int, ct.c_float
_LIB.ncc_v7_gate.restype = _LIB.ncc_v7_patch.restype = None
_LIB.ncc_v7_gate.argtypes = [void, i32, i32, i32, i32, real, real, *([void]*7), real, real, i32, void, i32]
_LIB.ncc_v7_patch.argtypes = [void, i32, i32, i32, real, real, *([void]*13)]


@torch.no_grad()
def joint_loss(lib, launch, W, H, ww, hh, fx, fy, pair, bank, row, d, norm, col,
               uv, gray, rgb, pix, rays, cache, counter, trace, crop, stride,
               tol, fallback, threshold, ncc_w, color_w, normal_w, marks=()):
    """Look up both images and the UV cell in NCC without staging full frames."""
    n = ww * hh
    assert d.numel() == n and norm.shape == col.shape == (3, n)
    assert all(x.is_contiguous() for x in (d, norm, col, gray, rgb, uv, pix, rays))
    assert all(x.dtype == torch.float32 for x in (d, norm, col, gray, rgb, row, rays, cache, trace))
    assert uv.dtype == torch.int32 and all(x.dtype == torch.int64 for x in (pair, bank, pix, counter))
    lib.joint_output.restype = None
    cc, gd, weights, dg = d.new_empty((4, n)).unbind()
    gn = d.new_empty((n, 3))
    ok = d.new_empty((n,), dtype=torch.bool)
    cg, ng = d.new_empty((2, 3, n)).unbind()
    parts = d.new_empty(((n + 255) // 256, 3))
    # The gate depends on raw depth only. Keep cache writes even on NCC rejects.
    confidence = None
    if tol:
        confidence = torch.empty_like(d)
        launch(_LIB.ncc_v7_gate, W, H, ww, hh, real(fx), real(fy), pair, d, uv, row[35:44],
               row[44:47], cache, confidence, real(tol), real(fallback), crop, bank, stride)
    if marks:
        marks[3].record()  # gate
    launch(_LIB.ncc_v7_patch, n, W, H, real(fx), real(fy), d, norm, uv, row[35:44],
           row[44:47], gray, pair, bank, confidence, cc, gd, gn, ok)
    if marks:
        marks[4].record()  # indexed NCC
    launch(lib.joint_output, n, W*H, d, col, rgb, pix, pair, bank, cc, ok,
           confidence, real(threshold), real(color_w / (3*n)), gd, gn, counter, trace,
           real(ncc_w), weights, parts, cg, dg, ng)
    if marks:
        marks[5].record()  # output and RGB
    if normal_w:
        launch(lib.normals, ww, hh, d, norm, rays, bank, dg, ng, real(normal_w))
    if marks:
        marks[6].record()
    return cg, dg, ng
