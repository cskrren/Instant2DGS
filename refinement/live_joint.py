"""Run from a clean process. The two upstreams have incompatible top-level scene/utils/arguments imports."""
import os,sys,json,statistics
from pathlib import Path
from types import SimpleNamespace
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import numpy as np
from PIL import Image
root=Path(os.environ['SPRINT_OUT'])
src=Path(os.environ['IG2_ROOT']).resolve(strict=True)
sys.path.insert(0,str(src))
import train as ig
from utils.scene_manager import SceneManager
from mesh_2d import camera_tensor, now
from mesh_pair import measure
from mesh_views import native_views, _live_views
import torch

@contextmanager
def geometry():
    # Retain references to native CUDA classes and the live scene. Only the
    # Python import bindings of conflicting upstream packages need isolation.
    def shadow(name):return name.split('.')[0] in ('scene','arguments','utils')
    old={k:v for k,v in sys.modules.items() if shadow(k)}
    path=sys.path.copy()
    try:
        for k in old:sys.modules.pop(k)
        import refine
        yield refine
    finally:
        for k in tuple(sys.modules):
            if shadow(k):sys.modules.pop(k)
        sys.modules.update(old)
        sys.path[:]=path

def masks(paths):
    # Decode the exact DTU alpha once during 2DGS, then share across mesh modes.
    def decode(path):
        with Image.open(path) as im:return im.getchannel('A')
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(paths,pool.map(decode,paths.values())))

def fit(name,out,pool):
    parser=ArgumentParser(allow_abbrev=False)
    ig.add_scene_arguments(parser,training=True)
    ig.add_training_arguments(parser)
    parser.add_argument('--quiet',action='store_true')
    parser.add_argument('--mesh',action='store_true')
    parser.add_argument('--mesh_output')
    ig.add_mesh_arguments(parser,training=True)
    argv=['-s',str(Path(os.environ['DTU'])/name),'-m',str(out),'-r','2','--iterations','1000','--quiet']
    # Shorten the RGB stage only when requested. Keep three structure
    # densification events and a short EMA tail for the 640-step preset.
    n=int(os.getenv('IG2_STEPS','1000'))
    if n not in (480,640,800,1000):raise ValueError('IG2_STEPS must be 480, 640, 800 or 1000')
    argv[argv.index('--iterations')+1]=str(n)
    if n==480:
        argv.extend('--sh_degree_iterations 90 210 340 --structure_densification_interval 120 '
                    '--densify_until_iter 400 --prune_iterations 300 420 --res_downscale_until_iter '
                    '240 360 --batch_size_until_iter 400'.split())
    if n==640:
        argv.extend('--sh_degree_iterations 110 260 420 --structure_densification_interval 160 '
                    '--densify_until_iter 540 --prune_iterations 400 560 --res_downscale_until_iter '
                    '320 480 --batch_size_until_iter 520'.split())
    jobs=ig.parse_scene_jobs(parser,argv,parse=ArgumentParser.parse_args,check=ig.check_arguments)
    opt=jobs[0]
    ig.resolve_mesh_arguments(parser,opt,training=True)
    ig.prepare_output_and_config(opt)
    opt.metrics_only=True  # no intermediate input PLY or camera dump
    manager=SceneManager(jobs,training=True)
    stream=sys.stdout
    for opt in manager:
        sys.stdout=stream
        from scene import GaussianModel,Scene
        from instantgs import prepare_training_state
        if os.getenv('GG_DISKS'):
            # Reuse a two-scale model without allocating the RGB optimizer or
            # requiring any intermediate file at a particular iteration index.
            from scene.dataset_readers import read_colmap_scene_info
            from utils.system_utils import point_cloud_path
            info=read_colmap_scene_info(opt.source_path,opt.images,opt.eval,
                    require_point_cloud=False,cam_extrinsics=manager.cam_extrinsics)
            train=info.train_cameras
            pc=GaussianModel()
            pc.load_ply(os.environ['GG_DISKS'])
            train.load(manager.prefetch)
            torch.cuda.synchronize()
            manager.prefetch.close()
            scene=SimpleNamespace(gaussians=pc,train_cameras=train,cameras_extent=info.radius,
                background=pc.get_xyz.new_full((3,),float(opt.white_background)),
                save=lambda i:pc.save_ply(point_cloud_path(opt.model_path,i)))
            paths={m.image_name:m.image_path for m in train.metadata()}
            return scene,opt,0.,pool.submit(masks,paths)
        plan=ig.training_schedule(opt)
        scene=Scene(opt,GaussianModel(),schedule=plan,prefetch=manager.prefetch,cam_extrinsics=manager.cam_extrinsics)
        paths={m.image_name:m.image_path for m in scene.train_cameras.metadata()}
        alpha=pool.submit(masks,paths)
        state=prepare_training_state(scene,opt,plan)
        start=now()
        for j in range(1,opt.iterations):
            state.train_step(j)
            if j in plan.density_iterations:state.densify_and_prune(j)
        state.finalize_training()
        train_s=now()-start
        state.release_buffers()
        scene.gaussians.release_training_storage()
        print('Instant2DGS',train_s,'seconds',len(scene.gaussians.get_xyz),'disks',flush=True)
        return scene,opt,train_s,alpha

@torch.no_grad()
def mesh(scene,opt,alpha,out,solid=None):
    if solid is None:render,cams=native_views(None,-1,None,live=(scene,opt.compact_box_mult),lanes=3)
    else:
        cams=_live_views(scene,opt.compact_box_mult,None)[3]
        h,w=solid.z.shape
        for c in cams:
            c.update(fx=c['fx']*w/c['W'],fy=c['fy']*h/c['H'],W=w,H=h)
    def mask(c):
        return np.asarray(alpha[c['name']].resize((c['W'],c['H'])))<128
    with ThreadPoolExecutor(8) as pool:
        bg=torch.as_tensor(np.stack(list(pool.map(mask,cams))),device='cuda')
    packed=camera_tensor(cams)
    return measure(solid,render if solid is None else None,cams,bg,packed,out)

def refine_scene(name,tag,steps,live):
    solid=half=None
    p=live.gaussians.gaussian_parameters
    print('tensors',[(v.shape,v.dtype) for v in (p.xyz,p.scaling,p.opacity,p.rotation,p.dc,live.gaussians.get_features_rest,live.train_cameras.cameras[0].original_image)],flush=True)
    method=os.getenv('GG_MESH','half')
    if method not in ('native','solid','half','both','all'):raise ValueError(method)
    with geometry() as refine:
        pc=refine.run(name,tag,steps,2,1,disks=live.gaussians,live=live,return_model=True)
        from solid_views import SolidViews
        def build(div):
            if os.getenv('GG_BACKEND','pipeline')=='legacy':
                return SolidViews(pc,refine,div)
            from pipeline_views import PipelineViews
            engine=PipelineViews(pc,refine,div)
            if os.getenv('GG_COMPARE')=='1':
                engine.reference=SolidViews(pc,refine,div)
            return engine
        # The two modes are alternatives. Avoid keeping two sets of large
        # multi-stream spill buffers alive when exporting all depths.
        if method in ('half','all'):half=build(2)
        if method=='all':solid=SolidViews(pc,refine)
        elif method in ('solid','both'):solid=build(1)
    return pc,solid,half

def run(name,tag,steps):
    out=root/'fits'/name/tag
    meshfile=root/'meshes'/name/(tag+str(steps)+'_live.ply')
    if meshfile.exists():raise FileExistsError(meshfile)
    out.mkdir(parents=True,exist_ok=False)
    meshfile.parent.mkdir(exist_ok=True,parents=True)
    wall=now()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(1) as pool:
        live,opt,train_s,masks_future=fit(name,out/'disks',pool)
        after_fit=now()
        # For a pre-trained model overlap the alpha decode with geometry.
        pc,solid,half=refine_scene(name,tag,steps,live)
        alpha=masks_future.result()
    p=live.gaussians.gaussian_parameters
    method=os.getenv('GG_MESH','half')
    with torch.no_grad():
        start=now()
        p.xyz.copy_(pc._xyz)
        p.rotation.copy_(pc._rotation)
        p.opacity.copy_(pc._opacity)
        p.scaling[:,:2].copy_(pc._scaling[:,:2])
        restore_s=now()-start
    record={}
    if method in ('native','both','all'):record['native']=mesh(live,opt,alpha,meshfile)
    if method in ('half','all'):
        record['half']=mesh(live,opt,alpha,meshfile.with_name(tag+str(steps)+'_half.ply'),half)
        record['half']['peak']=int(half.peak)
        record['half']['setup_s']=half.setup_s
    if method in ('solid','both','all'):
        record['solid']=mesh(live,opt,alpha,meshfile.with_name(tag+str(steps)+'_solid.ply'),solid)
        record['solid']['peak']=int(solid.peak)
        record['solid']['setup_s']=solid.setup_s
    after_mesh=now()
    if not os.getenv('NO_SAVE'):live.save(opt.iterations)
    rows=[json.loads(r) for r in (out/'speed.jsonl').read_text().splitlines()]
    record.update(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                  backend=os.getenv('GG_BACKEND','pipeline'),fit_wall_s=after_fit-wall,through_mesh_wall_s=after_mesh-wall,name=name,tag=tag,steps=steps,disk_ply=os.getenv("GG_DISKS"),ig2_steps=0 if os.getenv("GG_DISKS") else opt.iterations,train_s=train_s,restore_s=restore_s,
                  refine_s=statistics.median(r['seconds'] for r in rows),capture_s=rows[-1]['capture'],
                  gaussians=len(p.xyz),gpu=torch.cuda.get_device_name())
    for k in ('native','half','solid'):
        if k in record:
            record[k]['algorithm_s']=train_s+record['refine_s']+restore_s+record[k]['mesh_s']
    (out/'live.json').write_text(json.dumps(record,indent=2))
    print(record,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
