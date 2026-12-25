"""Cache exactly the accepted ray events. Fall back to scanning on overflow."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'cuda_rasterizer'/'render_forward.cu'
s=p.read_text()
i=s.index('    float T ',s.index('    renderCUDA('))
s=s[:i]+'''    constexpr int CAP = GG_BATCH <= 32 ? 80 : GG_BATCH <= 64 ? 40 : 8;
    __shared__ float3 events[CAP][GG_BATCH];
    int event_count=0;
'''+s[i:]
i=s.index('                Normal[0] += normal.x * aT;')
s=s[:i]+'''                if(event_count<CAP)
                    events[event_count][block.thread_rank()]={t,ray_plane.w,alpha};
                ++event_count;
'''+s[i:]
s=s.replace('        auto iter = [&]', '''        const bool overflow = __syncthreads_or(in_range && event_count>CAP);
        auto iter = [&]''')
i=s.index('            // Iterate over batches',s.index('        auto iter = [&]'))
j=s.index('            if constexpr (FIRST) {',i)
body=s[s.index('                    const bool ball',i):j].split('                }\n                }\n')[0]
assert 'rvacancy' in body
s=s[:i]+'''            if(!overflow){
                if(in_range){
                    for(int k=0;k<event_count;k++){
                        float3 event=events[k][block.thread_rank()];
                        float t_peak=event.x,rsigma=event.y,alpha=event.z;
'''+body+'''                    }
                    }
                }
            }else{
'''+s[i:j]+'''            }
'''+s[j:]
p.write_text(s)
