"""Test a higher per-sample alpha cutoff, with consistent binning and gradients."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'cuda_rasterizer'
for name in ['render_forward','render_backward','rasterizer_impl']:
    f=p/(name+'.cu')
    s=f.read_text()
    if name=='rasterizer_impl':
        i=s.index('__device__ __forceinline__ bool acceptTile')
        j=s.index('__global__ void duplicateWithKeys')
        s=s[:i]+s[i:j].replace("255.f","128.f")+s[j:]
    else:
        assert s.count('1.0f / 255.0f')>=2
        s=s.replace('1.0f / 255.0f','1.0f / 128.0f')
    f.write_text(s)
