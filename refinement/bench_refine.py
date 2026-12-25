"""Paired full 800-step GGGS schedules on the same live Instant2DGS tensors."""
from live_joint import fit,geometry,ThreadPoolExecutor,root
from train_caps import sprint_capacity
import os
import sys


def main(scene,tag):
    assert os.getenv('SPLITS')=='zfastx2' and os.environ['IG2_STEPS']=='640'
    assert os.getenv('GG_DIRECT')=='1' and not os.getenv('GG_DISKS')
    limit=int(os.environ['GG_CAP'])
    small=sprint_capacity(scene,limit)
    kernels=os.environ.get('GG_AB_KERNELS','zfastx2,zfixedx2').split(',')
    variants=[f'zfastx2:{limit}:1']+[f'{key}:{small}:1' for key in kernels]
    os.environ.update(NO_SAVE='1',DENSE_VARIANTS=','.join(variants))
    out=root/'fits'/scene/tag
    out.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(1) as pool:
        live,_,_,masks=fit(scene,out/'disks',pool)
        with geometry() as refine:
            refine.run(scene,tag,800,2,1,disks=live.gaussians,live=live)
        masks.result()


if __name__=='__main__':
    main(*sys.argv[1:])
