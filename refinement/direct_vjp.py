"""Call the upstream autograd function directly when the dense loss supplies its own VJP."""
import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, _RasterizeGaussians

class Context:
    def save_for_backward(self,*tensors):
        self.saved_tensors=tensors

@torch.no_grad()
def launch_forward(cam,model,bg,kernel):
    opts=GaussianRasterizationSettings(
        image_height=cam.image_height,image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx/2),tanfovy=math.tan(cam.FoVy/2),
        kernel_size=kernel,bg=bg,scale_modifier=1.,viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,sh_degree=model.active_sh_degree,sg_degree=model.active_sg_degree,
        campos=cam.camera_center,prefiltered=False,require_depth=True,debug=False)
    ctx=Context()
    scale,opacity=model.get_scaling_n_opacity_with_3D_filter
    empty=bg.new_empty(0)
    c,rad,d,a,n=_RasterizeGaussians.forward(ctx,model.get_xyz,None,
        model.get_features,model.get_sg_axis,model.get_sg_sharpness,model.get_sg_color,empty,
        opacity,scale,model.get_rotation,empty,opts)
    ctx.shapes=(c.shape,d.shape,n.shape,a.shape)
    return dict(render=c,radii=rad,median_depth=d,normal=n),ctx

@torch.no_grad()
def launch_backward(ctx,cg,dg,ng):
    c,d,n,a=ctx.shapes
    values=_RasterizeGaussians.backward(ctx,cg.view(c),None,dg.view(d),cg.new_zeros(a),ng.view(n))
    return tuple(values[i] for i in (0,8,7,9))
