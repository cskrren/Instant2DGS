"""Compare sprint's geometry VJP with/without frozen-degree-3 specialization."""
from pathlib import Path
import os
os.environ.update(GG_STRIDE='1',GG_CAP='600000',JOINT='1',SPLITS='zfixedx2')
exec(Path('check_fast.py').read_text().split('def test(step,phase,st):')[0])
from direct_vjp import launch_forward
from diff_gaussian_rasterization import _RasterizeGaussians as op
from pipeline_views import extension

bg=torch.zeros(6,device='cuda')
stub.active_sh_degree=3
stub.get_features=torch.randn(P,16,3,device='cuda')*.12
upstream=None

@torch.no_grad()
def run(kernel, enabled, trainable=False):
    global upstream
    os.environ['GG_FROZEN']=str(int(enabled))
    raster._C=extension(kernel)
    stub.get_features.requires_grad_(trainable)
    pack,ctx=launch_forward(c,stub,bg,0.)
    outputs=[pack[k] for k in ['render','median_depth','normal']]
    if upstream is None:
        upstream=[torch.randn_like(v) for v in outputs]
    dc,dd,dn=upstream
    grad=op.backward(ctx,dc,None,dd,dc.new_zeros(ctx.shapes[-1]),dn)
    return outputs,grad

for sg in [0,2]:
    stub.active_sg_degree=sg
    stub.get_sg_axis=F.normalize(torch.randn(P,sg,3,device='cuda'),dim=2)
    stub.get_sg_sharpness=torch.rand(P,sg,device='cuda')
    stub.get_sg_color=torch.rand(P,sg,3,device='cuda')
    out,ref=run('zfastx2',False)
    assert ref[2].abs().max()>0
    for on,requires in [(False,False),(True,False),(True,True)]:
        got,g=run('zfixedx2',on,requires)
        assert all(torch.equal(a,b) for a,b in zip(out,got))
        freeze=on and not requires
        if freeze:
            assert all(t.count_nonzero()==0 for t in g[2:6])
            assert not g[2].is_contiguous()
        ids=[0,8,7,9]+([] if freeze else [2,3,4,5])
        err=[float((g[i]-ref[i]).norm()/ref[i].norm().clamp_min(1.e-8)) for i in ids]
        print('SG',sg,'frozen',freeze,'trainable',requires,'relative',err)
        assert max(err)<1.e-4
