"""Replay fixed-order normal gradients and compare to the production kernel."""
from pathlib import Path
import ctypes as ct
import sys
import torch

reference = ct.CDLL(str(Path('libjoint.so').resolve())).normals
ordered = ct.CDLL(sys.argv[1]).normals_ordered_v6
for fn in (reference, ordered):
    fn.restype = None
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, *([ct.c_void_p]*6), ct.c_float]
torch.manual_seed(427)


def check(w, h, masked, initial):
    n = w*h
    d = 1.2+torch.rand(n,device='cuda')*.08
    if masked:
        d[::17] = .2
        d[3::41] = 0.
    normal = torch.randn(3,n,device='cuda')
    rays = torch.randn(4,3,n,device='cuda')
    rays[:,2] = 1
    bank = torch.tensor([3],device='cuda')
    gd = initial*torch.randn_like(d)/n
    gn = initial*torch.randn_like(normal)/n
    before = (gd,gn)
    actual = (gd.clone(),gn.clone())
    stream = torch.cuda.current_stream()

    def launch(fn, pair):
        fn(stream.cuda_stream,w,h,*(v.data_ptr() for v in (d,normal,rays,bank,*pair)),.14)

    launch(ordered,actual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for x,y in zip(actual,before):
            x.copy_(y)
        launch(ordered,actual)
    for idx in (3,0):
        bank.fill_(idx)
        expected = (gd.clone(),gn.clone())
        launch(reference,expected)
        graph.replay()
        first = [t.clone() for t in actual]
        for _ in range(8):
            graph.replay()
            if not all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(actual,first)):
                raise AssertionError('Ordered replay changed bit patterns')
        errors=[]
        for a,b,start in zip(actual,expected,before):
            signal = (b-start).norm()
            err = float((a-b).norm()/signal.clamp_min(1e-15))
            if not err < 5e-6 or (n>16 and not signal>0):
                raise AssertionError((w,h,idx,err,float(signal)))
            errors.append(err)
        print('ordered-normal',w,h,'masked',masked,'initial',initial,'bank',idx,
              'relative l2 (depth, normal)',errors,'8/8 exact replays',flush=True)


with torch.cuda.stream(torch.cuda.Stream()):
    check(2,2,False,1.)
    check(31,23,True,0.)
    check(194,145,False,1.)
    check(194,145,True,1.)
