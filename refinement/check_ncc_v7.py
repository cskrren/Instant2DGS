"""Check the two captured loss graphs against each other with dynamic inputs."""
import ctypes as ct
from pathlib import Path
import torch
from joint import joint_loss as original
from ncc_v7 import joint_loss as candidate

lib = ct.CDLL(str(Path(__file__).with_name('libjoint.so').resolve()))
for fn in (lib.joint_inputs, lib.joint_output, lib.patch, lib.gate, lib.normals):
    fn.restype = None


def launch(fn, *args):
    fn(ct.c_void_p(torch.cuda.current_stream().cuda_stream),
       *(ct.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x for x in args))


def check(w, h, crop, stride, tol, normal_w, threshold=.1):
    n, banks = w*h, crop**2*stride**2
    W, H = 2*w*stride*crop+1, 2*h*stride*crop+1
    fx, fy = W*.8, H*.95
    rgb = torch.rand(3, 3, H, W, device='cuda')
    gray = rgb.mean(1)
    gray[2] = gray[1]+.015*gray[0]
    pix = torch.randint(W*H, (banks,n), device='cuda')
    pix[:, :5] = torch.arange(5, device='cuda')  # forced NCC border rejects
    uv = torch.stack((pix%W, pix//W), -1).int()
    col = torch.rand(3, n, device='cuda')
    norm = torch.randn(3, n, device='cuda')*.04
    norm[2] -= 1.
    rays = torch.randn(banks, 3, n, device='cuda')
    rays[:, 2] = 1.
    z = 1.1+.07*torch.rand(n, device='cuda')
    z[::13] = .2
    z[::73] = 0.
    d = z.clone()
    pair = torch.tensor([1,2], device='cuda')
    bank = torch.tensor([banks-1], device='cuda')
    counter = torch.tensor([0], device='cuda')
    row = torch.zeros(60, device='cuda')
    row[35:44] = torch.eye(3, device='cuda').reshape(-1)
    row[44:47] = torch.tensor([.0004, -.0002, .001], device='cuda')
    init = torch.full((3, n*crop**2), 1.15, device='cuda')
    init[2,:n//3] = 0.
    init[2,n//2:] = .25

    def capture(fn):
        cache, trace = init.clone(), torch.zeros(4, 3, device='cuda')
        inputs = (lib, launch, W, H, w, h, fx, fy, pair, bank, row, d, norm, col,
                  uv, gray, rgb, pix, rays, cache, counter, trace, crop, stride,
                  tol, .01, threshold, .6, .45, normal_w)
        for _ in range(2):
            fn(*inputs)
        cache.copy_(init)
        trace.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = fn(*inputs)
        return graph, (*outputs, trace, cache)

    ref, old = capture(original)
    test, new = capture(candidate)
    worst = 0.
    for i in range(4):
        counter.fill_(i)
        if i == 1:
            pair.copy_(pair.flip(0))
            bank.zero_()
        if i == 2:
            d.fill_(.2)  # all NCC pixels rejected, even after a valid replay
        if i == 3:
            d.copy_(z)
            bank.fill_(banks//2)
            pair.copy_(pair.flip(0))
        ref.replay()
        test.replay()
        for name, x, y in zip(('rgb','depth','norm','trace','cache'), old, new):
            if normal_w and name == 'depth':
                # Normal loss has unordered FP32 atomic adds into depth.
                err = float((x-y).norm()/x.norm().clamp_min(1.e-10))
                worst = max(worst,err)
                torch.testing.assert_close(x,y,atol=3.e-7,rtol=3.e-5)
                assert err < 3.e-5
            else:
                assert torch.equal(x.view(torch.uint8),y.view(torch.uint8)), (name, i, float((x-y).abs().max()))
        if i == 2 or threshold >= 1.:
            assert float(new[3][i,0]) == 1.
            if not normal_w or i == 2:
                assert torch.count_nonzero(new[1]) == torch.count_nonzero(new[2]) == 0
        if i == 0 and threshold < 1.:
            assert float(new[3][i,0]) > 10.
    print('NCC OK', w, h, 'gate', tol, 'normal', normal_w,
          'threshold', threshold, 'max depth relative L2', worst, flush=True)


if __name__ == '__main__':
    torch.manual_seed(731)
    with torch.cuda.stream(torch.cuda.Stream()):
        check(194,145,2,1,1.5,0.)
        check(194,145,2,1,1.5,.14)
        check(47,37,2,2,0.,0.)
        check(31,29,1,1,1.5,.14,threshold=1.)
