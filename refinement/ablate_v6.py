"""A 2x2 GGGS ablation with two within-condition repeats, one live initialization per block."""
import gc, hashlib, json, os, random, sys
from itertools import combinations
from pathlib import Path
import torch
from live_joint import fit,geometry,mesh,root,ThreadPoolExecutor
from quality_v5 import disk_hash
from pipeline_views import PipelineViews,extension


def compare(scene,tag):
    if os.getenv('IG2_STEPS')!='640' or os.getenv('GG_MESH')!='half' or os.getenv('GG_DISKS'):
        raise ValueError('Use the live 640-step Sprint with half-resolution continuous depth')
    if os.getenv('GG_TIED')!='0' or os.getenv('GG_DIRECT')!='1':
        raise ValueError('Expected the default geometry and VJP settings')
    for k in ('GG_TRAIN_INITIAL','GG_TRACE','DETAIL','GG_SCHEDULE','DENSE_VARIANTS'):
        os.environ.pop(k,None)
    seed=int(os.environ['GG_SEED'])
    limit=os.environ['GG_CAP']
    os.environ.update(REPS='1',GG_COMPARE='0',MESH_REPS='1',MESH_WARMUP='0',SPLITS='zfastx2',
                      GG_VIEW_KERNEL='vmapx1',GG_PATCH='16',GG_LANES='6',GG_PRIORITY='1')
    order=list('abcdrs')
    random.Random(8000*int(scene[4:])+seed).shuffle(order)
    out=root/'fits'/scene/tag
    dest=root/'meshes'/scene
    dest.mkdir(exist_ok=True,parents=True)
    for suffix in order:
        if (dest/(tag+suffix+'.ply')).exists() or (root/'fits'/scene/(tag+suffix)).exists() or (root/'scores'/(tag+suffix)/scene).exists():
            raise FileExistsError('Choose a fresh tag')
    out.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(1) as pool:
        live,opt,_,decode=fit(scene,out/'disks',pool)
        masks=decode.result()
    start=disk_hash(live)
    stats=dict(scene=scene,seed=seed,initial_sha256=start,order=order,runs={},xyz_delta={})
    xyz={}
    with geometry() as gg:
        exts=[gg.raster._C,extension('zfixedx2')]
        for suffix in order:
            frozen=int(suffix in 'cds')
            small=int(suffix in 'bds')
            var=tag+suffix
            gg.raster._C=exts[frozen]
            os.environ.update(GG_FROZEN=str(frozen),GG_AUTO_SORT=str(small),GG_CAP=limit,
                              SPLITS=('zfastx2','zfixedx2')[frozen],NO_SAVE='1')
            pc=gg.run(scene,var,800,2,1,disks=live.gaussians,live=live,return_model=True)
            os.environ.pop('NO_SAVE')
            xyz[suffix]=pc._xyz.detach().clone()
            views=PipelineViews(pc,gg,2)
            result=mesh(live,opt,masks,dest/(var+'.ply'),views)
            if start!=disk_hash(live):raise RuntimeError('Live initialization mutated')
            result.update(frozen=frozen,small=small,xyz_sha256=hashlib.sha256(xyz[suffix].cpu().numpy().tobytes()).hexdigest())
            stats['runs'][suffix]=result
            del views,pc
            gc.collect()
            torch.cuda.empty_cache()
        gg.raster._C=exts[0]
        for a,b in combinations(sorted(order),2):
            delta=(xyz[a]-xyz[b]).norm(dim=1)
            stats['xyz_delta'][a+b]=[float(delta.mean()),float(delta.median()),float(delta.max())]
    (out/'ablate.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':compare(*sys.argv[1:])
