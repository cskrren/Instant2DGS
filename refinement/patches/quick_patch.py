"""Approximate GGGS median at training time, after grad spill long compact warp pack early.

Use GG_QUICK_ROUNDS=3 for the default cached solver, 4 for more precision.
The original product, outer interval, validity threshold, overflow path and
final implicit derivative are retained. Only the abscissae change.
"""
from pathlib import Path
import os
import sys

from graph_patch import once


CACHED = r"""
        if (!overflow) {
            if (in_range) {
                // Keep both original outer probes, with denser interior probes
                // near the surface selected during front-to-back compositing.
                float lo=depth_min, hi=depth_max, Tlo=1.f, Thi=1.f;
                auto bracket = [&] __device__(auto first_tag) {
                    constexpr bool first = decltype(first_tag)::value;
                    constexpr int inner = first ? 5 : 3;
                    constexpr int begin = first ? 0 : 1;
                    constexpr int end = first ? inner+2 : inner+1;
                    float x[inner+2], q[inner+2];
                    x[0]=lo;
                    x[inner+1]=hi;
                    q[0]=Tlo;
                    q[inner+1]=Thi;
                    if constexpr (first) {
#pragma unroll
                        for (int j=1; j<=5; ++j) {
                            float offset = j==1 ? -0.08f : j==2 ? -0.012f :
                                           j==3 ? 0.f : j==4 ? 0.012f : 0.08f;
                            x[j]=fminf(hi,fmaxf(lo,mDepthinit+offset));
                        }
                    } else {
#pragma unroll
                        for (int j=1; j<=inner; ++j) x[j]=lo+(hi-lo)*(.25f*j);
                    }
#pragma unroll
                    for (int j=begin; j<end; ++j) q[j]=1.f;
#pragma unroll @UNROLL@
                    for (int k=0;k<event_count;++k) {
                        const float3 ev=event_at(k);
#pragma unroll
                        for (int j=begin; j<end; ++j) q[j]*=vacancy(x[j],ev);
                    }
                    if constexpr(first) {
                        in_range = q[0]>=.5f && q[inner+1]<=.5f;
                    }
                    lo=x[0]; hi=x[1]; Tlo=q[0]; Thi=q[1];
#pragma unroll
                    for(int j=1; j<=inner; ++j) {
                        const bool move=q[j]>=.5f;
                        lo=move ? x[j] : lo;
                        hi=move ? x[j+1] : hi;
                        Tlo=move ? q[j] : Tlo;
                        Thi=move ? q[j+1] : Thi;
                    }
                };
                bracket(std::true_type{});
                if (in_range) {
#pragma unroll 1
                    for(int i=0; i<@ROUNDS@; ++i) bracket(std::false_type{});
                    // Keep a strict bracket even for thin splats or a plateau.
                    const float u=__saturatef((Tlo-.5f)/(Tlo-Thi));
                    const float z=lo+(hi-lo)*fmaxf(.125f,fminf(.875f,u));
                    float Tz=1.f;
#pragma unroll @UNROLL@
                    for(int k=0;k<event_count;++k) Tz*=vacancy(z,event_at(k));
                    if(Tz>=.5f) {lo=z; Tlo=Tz;}
                    else {hi=z; Thi=Tz;}
                    const float a=__saturatef((Tlo-.5f)/(Tlo-Thi));
                    mDepth=lo+(hi-lo)*a;
                }
            }
        } else {
"""
VACANCY = r"""                auto vacancy = [] __device__(float z, float3 ev) {
                    const float d=(z-ev.x)*ev.y;
                    const float g=ev.y>0.f ? expf(-.5f*d*d) : 0.f;
                    const float v=1.f-ev.z*g;
                    return (z>ev.x ? 1.f-ev.z : v)*rsqrtf(v);
                };
"""

def patch(root, rounds, unroll):
    if rounds not in (2,3,4,5) or unroll not in (1,2,3,4,8):
        raise ValueError("Unsupported quick solve parameters")
    root=Path(root).resolve(strict=True)
    if not (root / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    path=root/'cuda_rasterizer/render_forward.cu'
    s=path.read_text()
    a=s.index('        auto iter = [&]',s.index('        rescan_slope=overflow;'))
    b=s.index('            if(!overflow){',a)
    c=s.index('            // Iterate over batches',b)
    d=s.index('            }\n            if constexpr (FIRST) {',c)
    e=s.index('\n    }\n    // All threads that treat valid pixel',d)
    if 'float3 event=event_at(k);' not in s[b:c] or s[c:d].count('block.sync();')!=2:
        raise ValueError('Unexpected event cache or fallback')
    cached=once(CACHED,'                auto bracket',VACANCY+'                auto bracket')
    cached=cached.replace('@ROUNDS@',str(rounds)).replace('@UNROLL@',str(unroll))
    overflow=s[a:b]+s[c:d]+s[d+len('            }\n'):e]
    path.write_text(s[:a]+cached+overflow+'\n        }'+s[e:])


if __name__=='__main__':
    patch(sys.argv[1],int(os.getenv('GG_QUICK_ROUNDS','3')),int(os.getenv('GG_UNROLL','2')))
