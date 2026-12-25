"""Fused operations around the existing NCC, visibility and normal kernels."""
import ctypes as ct
import torch


@torch.no_grad()
def joint_loss(lib, launch, W, H, ww, hh, fx, fy, pair, bank, row, d, norm, col,
               uv, gray, rgb, pix, rays, cache, counter, trace, crop, stride,
               tol, fallback, threshold, ncc_w, color_w, normal_w, marks=()):
    """Gradients of the sampled (RGB, median depth, normal) outputs.

    All tensor inputs must have the contiguous, channel-first layout in refine.py.
    Sampling indices, schedule and trace stay resident on the device during replay.
    """
    n = ww * hh
    assert d.numel() == n and norm.shape == col.shape == (3, n)
    assert all(x.is_contiguous() for x in (d, norm, col, gray, rgb, uv, pix, rays))
    assert all(x.dtype == torch.float32 for x in (d, norm, col, gray, rgb, row, rays, cache, trace))
    assert uv.dtype == torch.int32 and all(x.dtype == torch.int64 for x in (pair, bank, pix, counter))
    lib.joint_inputs.restype = lib.joint_output.restype = None
    f = ct.c_float
    safe, cc, gd, weights, dg = d.new_empty((5, n)).unbind()
    normT, gn = d.new_empty((2, n, 3)).unbind()
    coord = uv.new_empty((n, 2))
    images = gray.new_empty((2, H*W))
    ok = d.new_empty((n,), dtype=torch.bool)
    cg, ng = d.new_empty((2, 3, n)).unbind()
    parts = d.new_empty(((n + 255) // 256, 3))
    launch(lib.joint_inputs, n, W*H, d, norm, uv, gray, pair, bank, safe,
           normT, coord, images, ok)
    if marks:
        marks[3].record()
    launch(lib.patch, n, W, H, f(fx), f(fy), safe, normT, coord, row[35:44],
           row[44:47], images[0], images[1], cc, gd, gn, ok)
    if marks:
        marks[4].record()
    confidence = None
    if tol:
        confidence = torch.empty_like(d)
        launch(lib.gate, W, H, ww, hh, f(fx), f(fy), pair, d, coord, row[35:44],
               row[44:47], cache, confidence, f(tol), f(fallback), crop, bank, stride)
    launch(lib.joint_output, n, W*H, d, col, rgb, pix, pair, bank, cc, ok,
           confidence, f(threshold), f(color_w / (3*n)), gd, gn, counter, trace,
           f(ncc_w), weights, parts, cg, dg, ng)
    if marks:
        marks[5].record()
    if normal_w:
        launch(lib.normals, ww, hh, d, norm, rays, bank, dg, ng, f(normal_w))
    if marks:
        marks[6].record()
    return cg, dg, ng
