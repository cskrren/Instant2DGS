"""Compare manual CUDA backward with autograd including independent per-pixel losses."""
from pathlib import Path
import os
os.environ.update(GG_STRIDE='1',GG_CAP='600000',JOINT='1')
exec(Path('check_fast.py').read_text().split('def test(step,phase,st):')[0])
from direct_vjp import launch_forward,launch_backward
bg=torch.zeros(6,device='cuda')
base=render(c,stub,SimpleNamespace(debug=False),bg,0.)
alt,ctx=launch_forward(c,stub,bg,0.)
names=['render','median_depth','normal']
for k in names:torch.testing.assert_close(base[k],alt[k],atol=1.e-5,rtol=1.e-5)
weights=[torch.randn_like(base[k]) for k in names]
expected=torch.autograd.grad([base[k] for k in names],(x,S,o,q),grad_outputs=weights)
actual=launch_backward(ctx,*weights)
for a,b in zip(expected,actual):
    rel=float((a-b).norm()/a.norm().clamp_min(1e-8))
    print('relative error',rel)
    assert rel<1.e-4
