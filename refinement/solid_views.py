"""One captured continuous GGGS forward graph feeding Instant2DGS CUDA TSDF."""
from types import SimpleNamespace
import copy
import os
import torch

class SolidViews:
    @torch.no_grad()
    def __init__(self,pc,gg,div=1):
        start=gg.now()
        self.with_normals = os.getenv('GG_SELFFENCE', '0') == '1'
        self.pc=pc
        self.cams=pc.live_cameras
        self.div=div
        self.cap=int(os.getenv('GG_VIEW_CAP','1900000' if div==1 else '800000'))
        self.peak=torch.zeros((),device='cuda',dtype=torch.int32)
        self.ref=copy.copy(self.cams[0])
        self.ref.image_width=(self.ref.image_width+div-1)//div
        self.ref.image_height=(self.ref.image_height+div-1)//div
        self.fields=('camera_center','world_view_transform','full_proj_transform')
        for k in self.fields:setattr(self.ref,k,getattr(self.ref,k).contiguous().clone())
        self.bg=torch.zeros(6,device='cuda')
        self.pipe=SimpleNamespace(debug=False)
        from pipeline_views import extension
        self.ext=extension('zfullx1')
        old=gg.raster._C
        old_cap,old_stride=os.environ['GG_CAP'],os.environ['GG_STRIDE']
        os.environ.update(GG_STRIDE='1',GG_CAP=str(self.cap))
        gg.raster._C=self.ext
        try:
            scale,opacity=pc.get_scaling_n_opacity_with_3D_filter
            self.model=SimpleNamespace(get_xyz=pc.get_xyz,get_scaling_n_opacity_with_3D_filter=(scale,opacity),
                get_rotation=pc.get_rotation,active_sh_degree=pc.active_sh_degree,active_sg_degree=pc.active_sg_degree,
                get_features=pc.get_features,get_sg_axis=pc.get_sg_axis,get_sg_sharpness=pc.get_sg_sharpness,get_sg_color=pc.get_sg_color)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            def render():
                pack=gg.render(self.ref,self.model,self.pipe,self.bg,0.)
                torch.maximum(self.peak,pack['radii'][-1],out=self.peak)
                if self.with_normals:
                    self.normal = pack['normal']
                return pack['median_depth'][0],(pack['render'].clamp(0,1)*255).byte().permute(1,2,0)
            with torch.cuda.stream(stream):
                for _ in range(2):render()
                self.graph=torch.cuda.CUDAGraph()
                self.graph.capture_begin()
                try:self.z,self.rgb=render()
                finally:self.graph.capture_end()
            torch.cuda.current_stream().wait_stream(stream)
        finally:
            gg.raster._C=old
            os.environ.update(GG_CAP=old_cap,GG_STRIDE=old_stride)
        self.setup_s=gg.now()-start

    def maps(self,cameras):
        h,w=self.z.shape
        depth=torch.empty((len(cameras),h,w),device='cuda')
        colors=torch.empty((*depth.shape,3),device='cuda',dtype=torch.uint8)
        if self.with_normals:
            self.normals = depth.new_empty((len(cameras), 3, h, w))
        for i,(a,c) in enumerate(zip(self.cams,cameras,strict=True)):
            if a.image_name!=c['name'] or (h,w)!=(c['H'],c['W']):
                raise ValueError('inconsistent training view indices')
            for k in self.fields:getattr(self.ref,k).copy_(getattr(a,k))
            self.graph.replay()
            depth[i].copy_(self.z)
            colors[i].copy_(self.rgb)
            if self.with_normals:
                self.normals[i].copy_(self.normal)
        self.validate()
        return depth,colors

    def validate(self):
        if int(self.peak)>self.cap:raise RuntimeError('raise GG_VIEW_CAP and rerun')
