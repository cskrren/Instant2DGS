"""Compare the packed Adam and ordinary hot.cu after graph replay."""
import ctypes as ct
from pathlib import Path
import sys
import torch


base = ct.CDLL(str(Path(__file__).with_name('libjoint.so').resolve()))
fast = ct.CDLL(str(Path(sys.argv[1] if len(sys.argv)>1 else 'libadam_v7.so').resolve()))
for fn, n in ((base.prep, 7), (base.step, 15), (fast.step, 15)):
    fn.restype = None
    fn.argtypes = [ct.c_void_p, ct.c_int]+[ct.c_void_p]*n


def launch(fn, count, *args):
    fn(ct.c_void_p(torch.cuda.current_stream().cuda_stream), count,
       *(ct.c_void_p(x.data_ptr()) for x in args))


def unpack(x, n):
    a=x[:4*n].view(n,4)
    return torch.cat((a[:,:3].reshape(-1), x[8*n:].reshape(3,n).t().reshape(-1),
                      a[:,3],x[4*n:8*n]))


def run(n, count):
    params = [torch.randn(n,c,device='cuda') for c in (3,3,1,4)]
    params[1].sub_(4.)
    filt = torch.rand_like(params[2])*.04
    gs = [torch.zeros_like(x) for x in params]
    lr = torch.zeros(6,device='cuda')
    def prepare(fn, fused):
        state=[x.clone() for x in params]
        sc,op,r=[torch.empty_like(t) for t in state[1:]]
        m=torch.zeros(11*n,device='cuda')
        v=torch.zeros_like(m)
        assert all(t.data_ptr()%16==0 for t in (state[3],r,gs[3],m,v))
        def activate():
            launch(base.prep,n,*state[1:],filt,sc,op,r)
        def reset():
            for x,t in zip(state,params):x.copy_(t)
            m.zero_()
            v.zero_()
            activate()
        def one():
            launch(fn,n,*state,filt,sc,op,r,*gs,m,v,lr)
            if not fused:activate()
        reset()
        one()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            one()
        reset()
        return graph, (*state,sc,op,r,m,v), reset

    ref, refvals, reset_ref = prepare(base.step,False)
    new, newvals, reset_new = prepare(fast.step,True)
    rates=torch.tensor([[.00014,.016,.14,.0045,1/(1-.9**i),1/(1-.999**i)]
                        for i in range(1,count+1)],device='cuda',dtype=torch.float32)
    names=('xyz','scale','opacity','rotation','sc','op','rot','m','v')
    errors=torch.zeros(9,device='cuda')
    any_diff=torch.zeros(9,device='cuda',dtype=torch.bool)
    for epoch in range(2):
        reset_ref()
        reset_new()
        for i in range(count):
            lr.copy_(rates[i])
            for g in gs:
                g.normal_()
                g[::17]=0.
            if i == 2:
                gs[1][::37,1]=float('inf')
                gs[3][::13,2]=float('nan')
            ref.replay()
            new.replay()
            if i in (0,1,2,7,count-1):
                for j,(x,y) in enumerate(zip(refvals,newvals)):
                    if j >= 7:y=unpack(y,n)
                    errors[j]=torch.maximum(errors[j],(x-y).abs().max())
                    any_diff[j] |= (x.view(torch.int32)!=y.view(torch.int32)).any()
                    torch.testing.assert_close(x,y,rtol=2.e-5,atol=3.e-6)
    diffs=any_diff.tolist()
    print('Adam P',n,'replays',2*count,'max abs',dict(zip(names,errors.tolist())),
          'non-bitwise fields',[key for key,changed in zip(names,diffs) if changed],flush=True)


if __name__=='__main__':
    torch.manual_seed(733)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(257,32)
        run(8192,32)
        run(80173,32)
