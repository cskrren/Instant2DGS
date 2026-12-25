"""Compare refinement from identical live 2DGS tensors. No disk quantization."""
import hashlib,json,os,sys
from live_joint import fit,geometry,mesh,root,ThreadPoolExecutor
from pipeline_views import PipelineViews,extension
from solid_views import SolidViews
import torch


def disk_hash(live):
    state=live.gaussians.gaussian_parameters
    h=hashlib.sha256()
    for v in (state.xyz,state.scaling[:,:2],state.opacity,state.rotation,state.dc,live.gaussians.get_features_rest):
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(scene,tag):
    assert os.getenv('IG2_STEPS')=='640' and os.getenv('GG_MESH')=='half'
    if os.getenv('GG_DISKS') or os.getenv('DENSE_VARIANTS'):raise ValueError('Use live initialization')
    out=root/'fits'/scene/tag
    dest=root/'meshes'/scene
    dest.mkdir(exist_ok=True,parents=True)
    for suffix in ['a','b']:
        if (dest/(tag+suffix+'800_half.ply')).exists() or (root/'fits'/scene/(tag+suffix)).exists():
            raise FileExistsError('Use an unused tag')
    out.mkdir(parents=True,exist_ok=False)
    limit=os.environ['GG_CAP']
    os.environ.update(REPS='1',GG_COMPARE='0',MESH_REPS='1',MESH_WARMUP='0',SPLITS='zfastx2')
    with ThreadPoolExecutor(1) as pool:
        live,opt,_,decode=fit(scene,out/'disks',pool)
        masks=decode.result()
    start=disk_hash(live)
    stats={}
    with geometry() as gg:
        exts=[gg.raster._C,extension('zfixedx2')]
        for i,k in enumerate(('zfastx2','zfixedx2')):
            variant=tag+'ab'[i]
            gg.raster._C=exts[i]
            os.environ.update(GG_FROZEN=str(i),GG_AUTO_SORT=str(i),GG_CAP=limit,SPLITS=k,NO_SAVE='1')
            pc=gg.run(scene,variant,800,2,1,disks=live.gaussians,live=live,return_model=True)
            os.environ.pop('NO_SAVE')
            path=dest/(variant+'800_half.ply')
            views=PipelineViews(pc,gg,2) if i else SolidViews(pc,gg,2)
            stats[k]=mesh(live,opt,masks,path,views)
            if start!=disk_hash(live):raise RuntimeError('Live initialization mutated')
            del views,pc
            torch.cuda.empty_cache()
        gg.raster._C=exts[0]
    (out/'control.json').write_text(json.dumps(dict(scene=scene,initial_sha256=start,runs=stats),indent=2))


if __name__=='__main__':compare(*sys.argv[1:])
