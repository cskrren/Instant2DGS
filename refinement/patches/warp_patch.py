"""Training-only warp-distributed gradient reduction after grad/spill/long.

Each warp previously reduced 17 scalar channels separately and issued all
atomics from lane 0. Reduce-scatter 16 channels to even lanes, retaining
the additional absolute screen-gradient statistic and the non-geometry path.
"""
from pathlib import Path
import sys

from graph_patch import once


FOLD = r"""
// Match a component bit to a lane bit. A pair of lanes exchanges just the
// value it does not own. Both partners add contributions to their own field.
template<int HALF>
__device__ __forceinline__ void gg_fold_channels(float (&v)[16], unsigned lane) {
    const bool hi=(lane & (2*HALF))!=0;
#pragma unroll
    for(int i=0; i<HALF; ++i) {
        float a=v[i], b=v[i+HALF];
        float send=hi ? a : b;
        float keep=hi ? b : a;
        v[i]=keep+__shfl_xor_sync(0xffffffffu,send,2*HALF);
    }
}
"""

ROUTE = r"""
    const unsigned gg_lane=warp.thread_rank();
    const unsigned gg_field=gg_lane>>1;
    float* gg_base=nullptr;
    int gg_stride=0;
    if constexpr(GEOMETRY) {
        static_assert(C==3 && sizeof(float3)==3*sizeof(float)
                           && sizeof(float4)==4*sizeof(float), "unsupported gradient layout");
        if (gg_field<4) {
            gg_base=reinterpret_cast<float*>(dL_dconic2D)+gg_field;
            gg_stride=4;
        } else if (gg_field<8) {
            gg_base=reinterpret_cast<float*>(dL_dray_planes)+(gg_field-4);
            gg_stride=4;
        } else if (gg_field<11) {
            gg_base=reinterpret_cast<float*>(dL_dnormals)+(gg_field-8);
            gg_stride=3;
        } else if (gg_field<14) {
            gg_base=dL_dcolors+(gg_field-11);
            gg_stride=3;
        } else {
            gg_base=reinterpret_cast<float*>(dL_dmean2D)+(gg_field-14);
            gg_stride=3;
        }
    }
    // Every warp participates in both block barriers, even when all
    // contributions in a batch are beyond the end of every ray it owns.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gg_last=__reduce_max_sync(0xffffffffu,last_contributor);
#else
    const int gg_last=static_cast<int>(max_contributor);
#endif
"""

REDUCE = r"""            if constexpr (GEOMETRY) {
                float gg_v[16]={
                    dL_dconic2D_local.x,dL_dconic2D_local.y,
                    dL_dconic2D_local.z,dL_dconic2D_local.w,
                    dL_dray_planes_local.x,dL_dray_planes_local.y,
                    dL_dtc_local,dL_drsigma_local,
                    dL_dnormals_local.x,dL_dnormals_local.y,dL_dnormals_local.z,
                    dL_dcolors_local[0],dL_dcolors_local[1],dL_dcolors_local[2],
                    dL_dmean2D_local.x,dL_dmean2D_local.y};
                gg_fold_channels<8>(gg_v,gg_lane);
                gg_fold_channels<4>(gg_v,gg_lane);
                gg_fold_channels<2>(gg_v,gg_lane);
                gg_fold_channels<1>(gg_v,gg_lane);
                const float sum=gg_v[0]+__shfl_xor_sync(0xffffffffu,gg_v[0],1);
                warpSum(dL_dmean2D_local.z,warp);
                const int id=collected_id[j];
                if ((gg_lane&1u)==0)
                    atomicAdd(gg_base+id*gg_stride,sum);
                if (gg_lane==0)
                    atomicAdd(&dL_dmean2D[id].z,dL_dmean2D_local.z);
            } else {
"""


def patch(root):
    root=Path(root).resolve(strict=True)
    if not (root / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    f=root/'cuda_rasterizer'/'render_backward.cu'
    s=f.read_text()
    assert 'const bool rescan_slope' in s and 'int GG_STEP = 1' in s
    marker='// Backward version of the rendering procedure.'
    s=once(s,marker,FOLD+'\n'+marker)
    s=once(s,'    // Traverse all Gaussians',ROUTE+'\n    // Traverse all Gaussians')
    s=once(s,'        // Iterate over Gaussians\n        for (int j = 0; j < min(GG_BATCH, toDo); j++) {',
        '''        // A contributor index is zero-based, and n_contrib is one-based.
        const int first=max(0,toDo-gg_last);
        contributor=toDo-first;
        for (int j = first; j < min(GG_BATCH, toDo); j++) {''')
    i=s.index('            warpSum(dL_dcolors_local, warp);')
    j=s.index('\n        }\n    }\n}',i)
    old=s[i:j]
    assert 'atomicAdd(&dL_dray_planes[global_id].w' in old
    s=s[:i]+REDUCE+'\n'.join('    '+line for line in old.splitlines())+'\n            }'+s[j:]
    f.write_text(s)


if __name__=='__main__':
    patch(sys.argv[1])
