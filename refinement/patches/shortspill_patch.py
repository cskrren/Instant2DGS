"""Use a compact per-tile spill for continuous forward-only views.

The full 512-event implementation remains available in the same binary.
If even one tile needs its original large buffer, its provisional frame is
never integrated. The host retries the camera batch with full storage.
"""
from graph_patch import once
from pathlib import Path
import sys
cu=Path(sys.argv[1])/'cuda_rasterizer'
fw=cu/'render_forward.cu'
s=fw.read_text()
s=once(s,'bool MAPS = false>','bool MAPS = false, bool SMALL = false>')
s=once(s,'constexpr int CAP = 512;','constexpr int CAP = SMALL ? LOCAL + 128 : 512;')
s=once(s,'(size_t)block_id*CAP+(k-LOCAL)','(size_t)block_id*(SMALL ? 128 : CAP)+(k-LOCAL)')
s=once(s,'        rescan_slope=overflow;', '''        rescan_slope=overflow;
        // out_alpha is zeroed on entry and otherwise unused by MAPS.
        if constexpr (SMALL) {
            static_assert(MAPS);
            if (overflow) {
                if (block.thread_rank()==0) atomicExch(out_alpha,1.f);
                return;
            }
        }''')
s=once(s,'#define RENDER_CUDA_CALL(template_depth, template_stride, maps)',
       '#define RENDER_CUDA_CALL(template_depth, template_stride, maps, small)')
s=once(s,'SPLIT_ITERATIONS, template_stride, maps><<<','SPLIT_ITERATIONS, template_stride, maps, small><<<')
import re
s,n=re.subn(r'RENDER_CUDA_CALL\((true|false), ([124]), (true|false)\);',r'RENDER_CUDA_CALL(\1, \2, \3, false);',s)
assert n==7
s=once(s,'else if (std::getenv("GG_FORWARD_MAPS")) RENDER_CUDA_CALL(true, 1, true, false);',
    '''else if (std::getenv("GG_FORWARD_MAPS") && std::getenv("GG_COMPACT_MAPS")) RENDER_CUDA_CALL(true, 1, true, true);
        else if (std::getenv("GG_FORWARD_MAPS")) RENDER_CUDA_CALL(true, 1, true, false);''')
fw.write_text(s)
impl=cu/'rasterizer_impl.cu'
s=impl.read_text()
s=once(s,'sizeof(float4)*512*size_t(tiles)', '''sizeof(float4)*((require_depth && sample==1 && std::getenv("GG_FORWARD_MAPS")
          && std::getenv("GG_COMPACT_MAPS")) ? 128 : 512)*size_t(tiles)''')
impl.write_text(s)
