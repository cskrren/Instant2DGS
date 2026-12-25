"""Single-stream diagnostic for the GGGS 8x8 training kernel. Never used by Sprint.

One scratch row per sorted Gaussian/tile occurrence and warp. Build descending
lists with atomic integer comparisons, then sum the original FP32 warp values
in that fixed order. Independent warp scheduling can no longer reorder FP adds.
"""
from pathlib import Path
import sys
from graph_patch import once

HELPERS = r"""
namespace {
constexpr int ORDER_N=131072, ORDER_SLOTS=2*524288;
__device__ int ord_head[ORDER_N], ord_next[ORDER_SLOTS];
__device__ float ord_values[ORDER_SLOTS][17];
__global__ void ord_clear(){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<ORDER_N) ord_head[i]=-1;
    if(i<ORDER_SLOTS) ord_next[i]=-1;
}
// At every node retain the greater slot, then insert the smaller one
// downstream. Every unique slot is owned either by one link or one inserter.
__device__ __forceinline__ void ord_insert(int id, int slot) {
    int* link=ord_head+id;
    for (;;) {
        int prev=atomicMax(link,slot);
        if(prev<0) return;
        if(prev==slot) asm volatile("trap;");
        link=ord_next+max(prev,slot);
        slot=min(prev,slot);
    }
}
__global__ void ord_finish(float3* xy,float4* conic,float* rgb,float4* ray,float3* norm) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned id=t/32, c=t%32;
    if(c>=17 || id>=ORDER_N) return;
    int p=ord_head[id];
    if (p<0) return;
    float v=0.f;
    do {
        v=__fadd_rn(v,ord_values[p][c]);
        p=ord_next[p];
    } while(p>=0);
    if (c<4) reinterpret_cast<float*>(conic)[id*4+c]+=v;
    else if(c<8) reinterpret_cast<float*>(ray)[id*4+c-4]+=v;
    else if(c<11) reinterpret_cast<float*>(norm)[id*3+c-8]+=v;
    else if(c<14) rgb[id*3+c-11]+=v;
    else reinterpret_cast<float*>(xy)[id*3+c-14]+=v;
}
} // namespace
"""

REPLACE = r"""                const unsigned slot=2u*(range.x+toDo-j-1)+(block.thread_rank()>>5);
                if(slot>=ORDER_SLOTS || unsigned(id)>=ORDER_N) asm volatile("trap;");
                if ((gg_lane&1u)==0) ord_values[slot][gg_field]=sum;
                if (gg_lane==0) {
                    ord_values[slot][16]=dL_dmean2D_local.z;
                    ord_insert(id,slot);
                }"""

def patch(root):
    path=Path(root).resolve()/'cuda_rasterizer'/'render_backward.cu'
    if not (Path(root) / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    s=path.read_text()
    assert 'point_list[range.x + max_contributor - progress - 1]' in s
    assert 'toDo -= GG_BATCH' in s
    marker='// Match a component bit to a lane bit.'
    s=once(s,marker,HELPERS+'\n'+marker)
    s=once(s,"""                if ((gg_lane&1u)==0)
                    atomicAdd(gg_base+id*gg_stride,sum);
                if (gg_lane==0)
                    atomicAdd(&dL_dmean2D[id].z,dL_dmean2D_local.z);""",REPLACE)
    marker='#define RENDER_CUDA_CALL'
    s=once(s,marker,"""    auto ord_stream=c10::cuda::getCurrentCUDAStream().stream();
    if(require_depth) ord_clear<<<ORDER_SLOTS/256,256,0,ord_stream>>>();
"""+marker)
    marker='#undef RENDER_CUDA_CALL'
    s=once(s,marker,marker+"""
    if(require_depth) ord_finish<<<ORDER_N/8,256,0,ord_stream>>>(
        dL_dmean2D,dL_dconic2D,dL_dcolors,dL_dray_planes,dL_dnormals);""")
    path.write_text(s)


if __name__=='__main__':patch(sys.argv[1])
