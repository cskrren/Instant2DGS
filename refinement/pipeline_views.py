"""Queue continuous GGGS views on independent graphs before Instant2DGS TSDF."""
from pathlib import Path
from types import SimpleNamespace
import copy
import ctypes as ct
import importlib.util
import os
import sys
import weakref
import torch

ROOT = Path(__file__).resolve().parent

def extension(key):
    # Loading the same pybind binary twice under different names can break
    # finalization. Reuse the training or legacy binding if it is already live.
    modname = 'view_' + key + '._C'
    if modname not in sys.modules:
        path = next((ROOT / ('capture' + key) / 'diff_gaussian_rasterization').glob('_C.*so'))
        for name in ('diff_gaussian_rasterization._C','live_views._C'):
            m = sys.modules.get(name)
            if m is not None and Path(m.__file__).resolve() == path.resolve():
                return m
        spec = importlib.util.spec_from_file_location(modname, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[modname] = mod
    return sys.modules[modname]

class Priority:
    def __init__(self, graph):
        self.dll = ct.CDLL(str(ROOT/'libview_priority.so'))
        self.dll.make_view_exec.argtypes = [ct.c_void_p,ct.POINTER(ct.c_void_p)]
        self.dll.launch_view.argtypes = [ct.c_void_p,ct.c_void_p]
        self.dll.drop_view_exec.argtypes = [ct.c_void_p]
        self.handle = ct.c_void_p()
        status = self.dll.make_view_exec(graph.raw_cuda_graph(), ct.byref(self.handle))
        if status:
            raise RuntimeError(f'Cannot instantiate per-node priorities ({status}), use GG_PRIORITY=0')
        self.cleanup = weakref.finalize(self, self.dll.drop_view_exec, self.handle)

    def launch(self, stream):
        status = self.dll.launch_view(self.handle, stream)
        if status:
            raise RuntimeError(f'RGB-D graph launch failed ({status})')

class Lane:
    """The reference pose, graph pool, spill buffers and peak count are private."""
    def __init__(self, scene, gg, warm):
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.graph = torch.cuda.CUDAGraph(keep_graph=True) if scene.priority else torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.stream):
            self.peak = torch.zeros((),device='cuda',dtype=torch.int32)
            self.overflow = torch.zeros((),device='cuda',dtype=torch.float32)
            self.pose = scene.poses[0].clone()
            self.cam = copy.copy(scene.cams[0])
            self.cam.image_height, self.cam.image_width = scene.size
            self.cam.world_view_transform = self.pose[:16].view(4,4)
            self.cam.full_proj_transform = self.pose[16:32].view(4,4)
            self.cam.camera_center = self.pose[32:35]
            def render():
                p = gg.render(self.cam, scene.model, scene.pipe, scene.bg, 0.)
                torch.maximum(self.peak, p['radii'][-1], out=self.peak)
                if scene.compact:
                    torch.maximum(self.overflow,p['mask'].flatten()[0],out=self.overflow)
                if scene.with_normals:
                    self.normal = p['normal']
                return p['median_depth'][0], (p['render'].clamp(0,1)*255).byte().permute(1,2,0).contiguous()
            if warm:
                for _ in range(2):
                    render()
            self.graph.capture_begin()
            try:
                self.depth, self.rgb = render()
            finally:
                self.graph.capture_end()
            self.priority = Priority(self.graph) if scene.priority else None
            # PyTorch 2.8 releases its captured pool on graph-exec destruction.
            # A raw-only capture needs an owning PyTorch executable as well.
            if scene.priority:
                self.graph.instantiate()
        torch.cuda.current_stream().wait_stream(self.stream)

    def submit(self, pose, d, rgb):
        self.pose.copy_(pose)
        if self.priority is None:
            self.graph.replay()
        else:
            self.priority.launch(self.stream.cuda_stream)
        d.copy_(self.depth)
        rgb.copy_(self.rgb)

class PipelineViews:
    @torch.no_grad()
    def __init__(self, pc, gg, div=2, *, lanes=None, key=None, priority=None, adaptive=True):
        start = gg.now()
        self.cams = pc.live_cameras
        self.gg = gg
        self.key = key or os.getenv('GG_VIEW_KERNEL','vmapx1')
        self.with_normals = os.getenv('GG_SELFFENCE', '0') == '1'
        if self.with_normals:
            self.key = 'zfullx1'
        self.compact = self.key=='vsmallx1' and os.getenv('GG_SHORT_SPILL','1')=='1'
        if self.key not in ('vsmallx1','vmapx1','vmquadx1','zfullx1','zquadx1'):
            raise ValueError('Unsupported view kernel')
        self.priority = os.getenv('GG_PRIORITY','1')=='1' if priority is None else priority
        c = self.cams[0]
        self.size = ((c.image_height+div-1)//div, (c.image_width+div-1)//div)
        self.poses = torch.stack([torch.cat((v.world_view_transform.flatten(),
                        v.full_proj_transform.flatten(),v.camera_center.flatten())) for v in self.cams])
        self.bg = torch.zeros(6,device='cuda')
        self.pipe = SimpleNamespace(debug=False)
        self.model = SimpleNamespace(get_xyz=pc.get_xyz,
            get_scaling_n_opacity_with_3D_filter=pc.get_scaling_n_opacity_with_3D_filter,
            get_rotation=pc.get_rotation,active_sh_degree=pc.active_sh_degree,active_sg_degree=pc.active_sg_degree,
            get_features=pc.get_features,get_sg_axis=pc.get_sg_axis,get_sg_sharpness=pc.get_sg_sharpness,
            get_sg_color=pc.get_sg_color)
        self.limit = int(os.getenv('GG_VIEW_CAP','1900000' if div==1 else '800000'))
        estimate = (4 * len(pc.get_xyz) + 210000) * (3 if div==1 else 1)
        self.cap = min(self.limit, ((estimate+8191)//8192)*8192) if adaptive else self.limit
        self.cap = min(self.cap, int(os.getenv('GG_VIEW_INITIAL',str(self.cap))))
        n = int(os.getenv('GG_LANES','6')) if lanes is None else lanes
        if not 1<=n<=8 or self.cap<=0:
            raise ValueError('Expected 1 to 8 lanes and positive sort capacity')
        self.requested = n
        self.retries = 0
        self.spill_retries = 0
        self._build()
        self.setup_s = gg.now()-start

    def _lane_count(self):
        free, _ = torch.cuda.mem_get_info()
        h,w = self.size
        reserve = (4*2**30 + len(self.cams)*h*w*7 +
                   (1 + int(os.getenv('GG_COMPARE','0')=='1')) * 16*512*((h+7)//8)*((w+7)//8)*64)
        per_lane = ((h+7)//8)*((w+7)//8)*64*(128 if self.compact else 512)*16 + 84*self.limit + 256*2**20
        return max(1,min(self.requested,len(self.cams),(free-reserve)//per_lane))

    def _build(self):
        self.n = self._lane_count()
        gg = self.gg
        old = gg.raster._C
        state = dict(GG_CAP=str(self.cap),GG_STRIDE='1',GG_FORWARD_MAPS='1')
        env = {k:os.environ.get(k) for k in [*state,'GG_COMPACT_MAPS']}
        if self.compact:
            state['GG_COMPACT_MAPS']='1'
        gg.raster._C = extension(self.key)
        try:
            os.environ.pop('GG_COMPACT_MAPS',None)
            os.environ.update(state)
            self.lanes = [Lane(self,gg,i==0) for i in range(self.n)]
        finally:
            gg.raster._C = old
            for k,v in env.items():
                if v is None:
                    os.environ.pop(k,None)
                else:
                    os.environ[k] = v
        self.z = self.lanes[0].depth

    @torch.no_grad()
    def maps(self, cameras):
        if any(c['name']!=cam.image_name or (c['H'],c['W'])!=self.size
               for c,cam in zip(cameras,self.cams,strict=True)):
            raise ValueError('inconsistent training view indices')
        depth = torch.empty((len(cameras),*self.size),device='cuda')
        colors = torch.empty((*depth.shape,3),device='cuda',dtype=torch.uint8)
        if self.with_normals:
            self.normals = depth.new_empty((len(cameras), 3, *self.size))
        parent = torch.cuda.current_stream()
        while True:
            # Use disjoint outputs. Join every stream even on exception before
            # returning memory to the allocating stream or reading any count.
            try:
                for lane in self.lanes:
                    lane.stream.wait_stream(parent)
                for i,(pose,d,rgb) in enumerate(zip(self.poses.unbind(),depth.unbind(),colors.unbind(),strict=True)):
                    lane = self.lanes[i % self.n]
                    with torch.cuda.stream(lane.stream):
                        lane.submit(pose,d,rgb)
                        if self.with_normals:
                            self.normals[i].copy_(lane.normal)
            finally:
                for lane in self.lanes:
                    parent.wait_stream(lane.stream)
            self.peak = int(torch.stack([lane.peak for lane in self.lanes]).max())
            spill = self.compact and bool(torch.stack([lane.overflow for lane in self.lanes]).max())
            if not spill and self.peak<=self.cap:
                return depth,colors
            self.validate()
            # Never fuse a partially rendered batch. The same poses and
            # immutable Gaussian model give an exact sort bound on retry.
            if spill:
                self.compact = False
                self.spill_retries += 1
            if self.peak>self.cap:
                if self.retries:
                    raise RuntimeError('inconsistent pair count after retry')
                self.retries += 1
                self.cap = min(self.limit,((self.peak+8191)//8192)*8192)
            del self.lanes,self.z,lane
            torch.cuda.empty_cache()
            self._build()

    def validate(self):
        if self.peak>self.limit:
            raise RuntimeError(f'raise GG_VIEW_CAP to at least {self.peak} and rerun')
