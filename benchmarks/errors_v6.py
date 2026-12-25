"""Recover error distributions from the original DTU scorer on the exact retained meshes."""
import hashlib,json,multiprocessing as mp,runpy,sys,tempfile
from functools import partial
from pathlib import Path
import numpy as np
import os
try:
    import open3d as o3d
except ModuleNotFoundError as exc:
    if exc.name != 'open3d':
        raise
    import pybind as o3d

base = Path(__file__).resolve().parents[1]
output = Path(os.getenv("SPRINT_OUT", base / "output/sprint"))
gt = Path(os.getenv("DTU_GT", base / "data/DTU_Official"))
reference = Path(os.getenv("REF", base / "external/2d-gaussian-splatting"))

def summarize(x):
    x=x.ravel()
    d=x[x<20]
    edges=(0,.5,1.,2.,5.,10.,20.)
    return dict(n=len(d),dropped=len(x)-len(d),mean=float(d.mean()),
        percentiles=np.percentile(d,[50,90,95,99]).tolist(),
        bins=[dict(lower=lo,upper=hi,count=len(s),share=len(s)/len(d),contribution_mm=float(s.sum()/len(d)))
              for lo,hi in zip(edges,edges[1:]) for s in [d[(d>=lo)&(d<hi)]]])

if __name__=='__main__':
    scene,tag,order=sys.argv[1:]
    if any(Path(k).name != k or k in ("", "..") for k in (scene,tag)):
        raise ValueError("Invalid scene or tag")
    assert order in ('original','permuted')
    src=output/'scores'/(tag+'800_half')/scene
    mesh=src/'culled_mesh.ply'
    sha=hashlib.sha256(mesh.read_bytes()).hexdigest()
    script=(reference/'scripts/eval_dtu/eval.py').resolve()
    manifest=json.loads((src/'manifest.json').read_text())
    assert manifest['script_sha256']['eval.py']==hashlib.sha256(script.read_bytes()).hexdigest()
    sys.modules['open3d']=o3d
    with tempfile.TemporaryDirectory() as out:
        if order=='permuted':
            m=o3d.io.read_triangle_mesh(str(mesh))
            tri=np.asarray(m.triangles)
            np.random.default_rng(71).shuffle(tri,axis=0)
            mesh=Path(out)/'permuted.ply'
            assert o3d.io.write_triangle_mesh(str(mesh),m)
            checked=o3d.io.read_triangle_mesh(str(mesh))
            assert np.array_equal(np.asarray(m.vertices),np.asarray(checked.vertices))
            assert np.array_equal(tri,np.asarray(checked.triangles))
        sys.argv=[str(script),'--data',str(mesh),'--scan',scene[4:],'--mode','mesh',
                  '--dataset_dir',str(gt.resolve()),'--vis_out_dir',out]
        mp.Pool=partial(mp.Pool,processes=8)
        rng=np.random.default_rng
        np.random.default_rng=lambda seed=None:rng(0 if seed is None else seed)
        sys.path.insert(0,str(script.parent))
        res=runpy.run_path(str(script),run_name='__main__')
        score=json.loads((Path(out)/'results.json').read_text())
    prev=json.loads((src/'results.json').read_text())
    if order=='original' and abs(score['overall']-prev['overall'])>1e-9:
        raise RuntimeError((score,prev))
    record=dict(scene=scene,tag=tag,original_sha256=sha,order=order,score=score,previous=prev,
                d2s=summarize(res['dist_d2s']),s2d=summarize(res['dist_s2d']))
    dest=output/'v6_results/errors'
    dest.mkdir(exist_ok=True,parents=True)
    (dest/f'{scene}_{tag}_{order}.json').write_text(json.dumps(record,indent=2)+'\n')
