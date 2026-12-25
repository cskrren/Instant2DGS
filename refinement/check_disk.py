import os,sys
os.environ.update(SPLITS='zfastx2',JOINT='1')
from refine import *
disk=ct.CDLL(sys.argv[1])
disk.diskstep.restype=None
torch.manual_seed(0)
P=1024
def rand(k):return torch.randn(P,k,device='cuda',requires_grad=True)
x,s,o,q=[rand(k) for k in [3,3,1,4]]
params=(x,s,o,q)
f=torch.rand_like(o)
ratio=.25
def constrained():
    t=s[:,:2].min(dim=1,keepdim=True).values
    return torch.cat((s[:,:2],torch.minimum(t,torch.maximum(t+math.log(ratio),f.log()))),dim=1)
sc,op,r=[torch.empty_like(w) for w in (s,o,q)]
launch(lib.prep,P,s,o,q,f,sc,op,r)
m=torch.zeros(11*P,device='cuda')
v=torch.zeros_like(m)
lr=[.0001,.01,.1,.004]
optim=torch.optim.Adam([dict(params=[w],lr=l) for w,l in zip(params,lr)],eps=1e-15)
test=[w.detach().clone() for w in params]
test[1]=constrained().detach().clone()
for i in range(1,11):
    launch(lib.prep,P,*test[1:],f,sc,op,r)
    scales=torch.hypot(constrained().exp(),f)
    alpha=o.sigmoid()*(constrained().exp()/scales).prod(1,keepdim=True)
    rot=F.normalize(q,dim=1)
    for w,k in zip((scales,alpha,rot),(sc,op,r)): torch.testing.assert_close(w,k,atol=3.e-6,rtol=1.e-5)
    grads=[torch.randn_like(w) for w in params]
    optim.zero_grad()
    torch.autograd.backward((x,scales,alpha,rot),grads);optim.step()
    rates=torch.tensor(lr+[1/(1-.9**i),1/(1-.999**i)],device='cuda')
    launch(disk.diskstep,P,*test,f,sc,op,r,*grads,m,v,rates,ct.c_float(ratio),ct.c_float(1.))
    errs=[(w-z).abs().max().item() for w,z in zip(test,(x,constrained(),o,q))]
    print(i,errs)
    assert max(errs)<.00005
