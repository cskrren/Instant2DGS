"""Exercise the joint loss and its graph replay against the original loss."""
from pathlib import Path
import ctypes as ct
import sys
import torch
from joint import joint_loss

lib = ct.CDLL(str(Path(sys.argv[1] if len(sys.argv) > 1 else 'libjoint.so').resolve()))
for fn in (lib.patch, lib.gate, lib.normals):
    fn.restype = None


def launch(fn, *args):
    fn(ct.c_void_p(torch.cuda.current_stream().cuda_stream),
       *(ct.c_void_p(t.data_ptr()) if torch.is_tensor(t) else t for t in args))


torch.manual_seed(42)
f = ct.c_float
W, H = 193, 153
fx, fy = 139., 146.
dev = 'cuda'


def check(w, h, crop, stride, tol, threshold, normal_w):
    n = w*h
    banks = crop**2 * stride**2
    d = torch.rand(n, device=dev) * .07 + 1.1
    d[::13] = .2
    d[1::73] = 0.
    norm = torch.randn(3, n, device=dev)*.04
    norm[2] -= 1
    rgb = torch.rand(3, 3, H, W, device=dev)
    gray = rgb.mean(1)
    gray[2] = gray[1] + .03 * torch.rand_like(gray[1])
    col = torch.rand(3, n, device=dev)
    pix = torch.randint(W*H, (banks, n), device=dev)
    pix[:, :7] = torch.arange(7, device=dev)
    uv = torch.stack((pix % W, pix // W), -1).int()
    rays = torch.randn(banks, 3, n, device=dev)
    rays[:, 2] = 1.
    row = torch.zeros(60, device=dev)
    row[35:44] = torch.eye(3, device=dev).reshape(-1)
    row[44:47] = torch.tensor([.0025, -.001, .003], device=dev)
    pair = torch.tensor([1, 2], device=dev)
    bank = torch.tensor([banks-1], device=dev)
    counter = torch.tensor([1], device=dev)
    trace = torch.zeros(4, 3, device=dev)
    cache = torch.full((3, n*crop**2), 1.15, device=dev)
    cache[2, :n//3] = 0
    ref_cache, ref_trace = cache.clone(), trace.clone()

    def joint():
        return joint_loss(lib, launch, W, H, w, h, fx, fy, pair, bank, row, d, norm, col,
                          uv, gray, rgb, pix, rays, cache, counter, trace, crop, stride,
                          tol, .02, threshold, .6, .45, normal_w)

    def original():
        coord = uv.index_select(0, bank)[0]
        normT = norm.T.contiguous()
        im1, im2 = gray.index_select(0, pair).unbind()
        cc, gd = torch.zeros_like(d), torch.zeros_like(d)
        gn = torch.zeros_like(normT)
        ok = torch.zeros_like(d, dtype=torch.bool)
        safe = torch.where(d > .2, d, 1.)
        launch(lib.patch, n, W, H, f(fx), f(fy), safe, normT, coord, row[35:44],
               row[44:47], im1, im2, cc, gd, gn, ok)
        valid = ok & (cc > threshold) & (cc < 1) & (d > .2)
        weights = valid.float()
        if tol:
            conf = torch.empty_like(d)
            launch(lib.gate, W, H, w, h, f(fx), f(fy), pair, d, coord, row[35:44],
                   row[44:47], ref_cache, conf, f(tol), f(.02), crop, bank, stride)
            weights *= conf
        num = weights.sum().clamp_min(1)
        factor = -.6*weights/num
        dg = torch.nan_to_num(gd*factor, nan=0., posinf=0., neginf=0.)
        ng = torch.nan_to_num(gn.T*factor, nan=0., posinf=0., neginf=0.).contiguous()
        image = rgb.index_select(0, pair[:1])[0].view(3, -1)
        err = col - image.index_select(1, pix.index_select(0, bank)[0])
        cg = err.sign()*(.45/(3*n))
        ref_trace.index_copy_(0, counter, torch.stack((
            num, torch.where(valid, cc*weights, 0.).sum()/num, err.abs().mean())).view(1, 3))
        if normal_w:
            launch(lib.normals, w, h, d, norm, rays, bank, dg, ng, f(normal_w))
        return cg, dg, ng

    original()
    joint()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = joint()
    for step in range(2):
        if step:
            pair.copy_(pair.flip(0))
            bank.zero_()
            counter.add_(1)
        graph.replay()
        expected = original()
        errors = []
        for a, b in zip((*results, trace, cache), (*expected, ref_trace, ref_cache)):
            errors.append(float((a-b).norm()/b.norm().clamp_min(1.e-10)))
            torch.testing.assert_close(a, b, rtol=3.e-5, atol=3.e-7)
        assert max(errors) < 3.e-5
        assert float(trace[1, 0]) > 10 if threshold < 1 else float(trace[1, 0]) == 1
        print('joint', n, 'gate', tol, 'step', step, 'relative errors', errors)


with torch.cuda.stream(torch.cuda.Stream()):
    check(95, 76, 2, 1, 1.5, .1, .14)
    check(47, 37, 2, 2, 0., .1, 0.)
    check(31, 29, 1, 1, 1.5, 1., .14)
