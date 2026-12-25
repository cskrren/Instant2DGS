"""Optional patch applied after graph_patch and sparse_patch in scratch build."""
from pathlib import Path
import sys
for stage in ('forward','backward'):
    f=Path(sys.argv[1])/'cuda_rasterizer'/('render_'+stage+'.cu')
    s=f.read_text()
    for suffix,dim,i in (('x','W',4),('y','H',5)):
        # Projection matrices include the off-centre crop. The viewing direction
        # and covariance clamp must also use the full sensor intrinsics.
        old=f'pixf.{suffix} - static_cast<float>({dim} - 1) / 2.f'
        assert s.count(old)==1
        s=s.replace(old,old+f' + bg_color[{i}]')
        old=f'1.3f * tan_fov{suffix};'
        assert s.count(old)==1
        s=s.replace(old,f'1.3f * tan_fov{suffix} * GG_CROP;')
    f.write_text('#define GG_CROP '+sys.argv[2]+'.0f\n'+s)
