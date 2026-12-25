"""Compare sampled GGGS forward values and backward gradients against a masked dense pass."""
from refine import *
from types import SimpleNamespace
torch.manual_seed(5)
W,H=229,155
a=torch.zeros((4,4),device='cuda');a[0,0]=a[1,1]=2;a[2,2]=a[2,3]=1;a[3,2]=-.1
c=SimpleNamespace(FoVx=2*math.atan(.5),FoVy=2*math.atan(.5),image_height=H,image_width=W,
    full_proj_transform=a,world_view_transform=torch.eye(4,device='cuda'),camera_center=torch.zeros(3,device='cuda'))
P=4096
x=torch.rand(P,3,device='cuda')-.5;x[:,2]+=1.5
S=torch.rand(P,3,device='cuda')*.04+.01
q=F.normalize(torch.rand(P,4,device='cuda'),dim=1)
o=torch.rand(P,1,device='cuda')*.7+.1
for t in (x,S,o,q):t.requires_grad_()
stub=SimpleNamespace(get_xyz=x,get_scaling_n_opacity_with_3D_filter=(S,o),get_rotation=q,
        active_sh_degree=0,active_sg_degree=0,get_features=torch.rand(P,1,3,device='cuda'),
        get_sg_axis=torch.empty(P,0,3,device='cuda'),get_sg_sharpness=torch.empty(P,0,device='cuda'),get_sg_color=torch.empty(P,0,3,device='cuda'))
os.environ['GG_CAP']='600000'
def test(step,phase,st):
    os.environ['GG_STRIDE']=str(step)
    pack=render(c,stub,SimpleNamespace(debug=False),torch.tensor([0.,0.,0.,float(phase),0.,0.],device='cuda'),0.)
    assert pack['radii'][-1]<600000
    out=[pack[k][:,phase//st::st,phase%st::st].contiguous() for k in ('render','median_depth','normal')]
    grads=torch.autograd.grad(sum(t.square().sum() for t in out),(x,S,o,q))
    return torch.cat([t.detach().reshape(-1) for t in out]),torch.cat([t.reshape(-1) for t in grads])
for st in [2,4]:
    for phase in [0,st**2-1]:
        d,g=test(1,phase,st);s,h=test(st,phase,st)
        err=(h-g).norm()/g.norm()
        print(st,phase,'max abs',float((d-s).abs().max()),'grad rel',float(err),flush=True)
        assert (d-s).abs().max()<1e-4 and err<1e-3
# Cross-extension check. Run with the same tile size, crop and split count.
if os.getenv("DUMP_RAYS"):
    torch.save(test(1,0,1),os.environ["DUMP_RAYS"])
if os.getenv("CHECK_RAYS"):
    ref,grad=torch.load(os.environ["CHECK_RAYS"],weights_only=True)
    v,g=test(1,0,1)
    rel=(g-grad).norm()/grad.norm()
    print('unculled comparison',float((v-ref).abs().max()),float(rel))
    assert (v-ref).abs().max()<1.e-4 and rel<1.e-3
if os.getenv('CHECK_CROP'):
    # Tile-aligned synthetic camera. Compare one noncentral crop with the
    # corresponding part of an uncropped frame, using the same physical rays.
    crop=int(os.environ['SPLITS'].split('x')[-1])
    assert crop in (2,4)
    os.environ['GG_STRIDE']='1'
    W,H=256,192
    w,h=W//crop,H//crop
    c.image_width,c.image_height=W,H
    pipe=SimpleNamespace(debug=False)
    bg=torch.zeros(6,device='cuda')
    ref=render(c,stub,pipe,bg,0.)
    assert ref['radii'][-1]<600000
    for gx,gy in [(0,0),(crop//2,crop//2),(crop-1,crop-1)]:
        sub=copy.copy(c)
        sub.image_width,sub.image_height=w,h
        sub.FoVx=sub.FoVy=2*math.atan(.5/crop)
        offset=torch.tensor([gx,gy],device='cuda')-(crop-1)*.5
        sub.full_proj_transform=a.clone()
        sub.full_proj_transform[:,:2]=crop*a[:,:2]-2*offset[None,:]*a[:,3:4]
        other=bg.clone()
        other[4:]=offset*torch.tensor([w,h],device='cuda')
        reg=render(sub,stub,pipe,other,0.)
        keys=('render','median_depth','normal')
        vr=torch.cat([ref[k][:,gy*h:(gy+1)*h,gx*w:(gx+1)*w] for k in keys])
        vs=torch.cat([reg[k] for k in keys])
        def backward(v):
            return torch.cat([t.flatten() for t in torch.autograd.grad(v.square().sum(),(x,S,o,q),retain_graph=True)])
        gr=backward(vr);gs=backward(vs)
        e=(vr-vs).norm()/vr.norm()
        eg=(gr-gs).norm()/gr.norm()
        print('crop',gx,gy,'rel forward,grad',float(e.detach()),float(eg.detach()))
        assert e<.001 and eg<.02
