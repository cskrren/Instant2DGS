"""Fixed-count direct VJP only. The abs screen statistic is for densification."""
import sys
from pathlib import Path
from graph_patch import once
p=Path(sys.argv[1])/'cuda_rasterizer/render_backward.cu'
s=p.read_text()
assert 'dL_dmean2D[idx].z' not in s
s=once(s, '                warpSum(dL_dmean2D_local.z,warp);','')
s=once(s, '''                if (gg_lane==0)
                    atomicAdd(&dL_dmean2D[id].z,dL_dmean2D_local.z);''','')
p.write_text(s)
