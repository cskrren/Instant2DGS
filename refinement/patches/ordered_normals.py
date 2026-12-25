"""Emit the fixed-order normal loss backward pass used by the V6 diagnostics."""
from pathlib import Path
import sys

# Keep the same ray equations, border/visibility tests, dot products, and
# normal adjoint. Only change how the four depth increments are combined.
src, sep, _ = (Path(__file__).resolve().parents[1] / 'loss.cuh').read_text().partition('__global__ void target_rgb(')
if not sep or src.count('atomicAdd(') != 4:
    raise ValueError('Review the updated loss.cuh before building this diagnostic')


def replace(old, new):
    global src
    if src.count(old) != 1:
        raise ValueError('Unexpected normal VJP source around '+old)
    src = src.replace(old, new)


replace('__global__ void normal_vjp(int w', '__global__ void normal_dir_v6(int part,int w')
replace('extern "C" void normals(', 'extern "C" void normals_ordered_v6(')
for part, (off, term) in enumerate([('+w', ' dot(gy,dir(i+w))'),
                                    ('-w', '-dot(gy,dir(i-w))'),
                                    ('+1', ' dot(gx,dir(i+1))'),
                                    ('-1', '-dot(gx,dir(i-1))')]):
    # Within one direction i -> i+off is injective. The stream orders the
    # four launches, and __fadd_rn keeps the addition separate from the dot.
    replace(f'atomicAdd(dg+i{off},{term});',
            f'if(part=={part}) dg[i{off}]=__fadd_rn(dg[i{off}],{term});')
replace('    ng[i]+=scale*u.x;', '    if (part!=0) return;\n    ng[i]+=scale*u.x;')
replace('    normal_vjp<<<(w*h+255)/256,256,0,st>>>(w,h,',
        '    for(int part=0;part<4;++part)\n'
        '        normal_dir_v6<<<(w*h+255)/256,256,0,st>>>(part,w,h,')
Path(sys.argv[1]).write_text('#include <cuda_runtime.h>\n#include "mathUtils.h"\n'+src)
