"""Compact V2's conservative Gaussian/tile pairs before the device prefix scan.

Use as a build_dense.sh stage after grad spill long. No additional host count
read. Low bits enumerate row-major tiles, the scan preserves Gaussian ID order
on exact depth ties, and radii[P] now measures the surviving pair count.
"""
from pathlib import Path
import sys
from graph_patch import once

KERNELS = r'''
// Use exactly the predicate already present in the uncompressed duplicate pass.
__device__ __forceinline__ bool acceptTile(int x, int y, float2 center, float4 q, float cutoff) {
    if (q.x>0 && q.z>0 && q.y*q.y < .9999f*q.x*q.z) {
        @PREDICATE@
    }
    return true;
}

// One candidate mask per Gaussian per 32 cells of its clipped rectangle.
// The first word is contiguous across Gaussians, used by nearly all splats.
// Large rectangles are cooperatively tested in full warp-sized batches.
__global__ void compactOverlapCount(int P, dim3 grid, const float2* xy, const int* radii,
                                    const float4* conics, uint32_t* masks, uint32_t* counts) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const unsigned lane=threadIdx.x&31;
    uint2 lo={},hi={};
    int n=0;
    if (i<P && radii[i]>0 && !(conics[i].w<1.f/255.f)) {
        getRect(xy[i],radii[i],lo,hi,grid);
        n=(hi.x-lo.x)*(hi.y-lo.y);
    }
    unsigned large=__ballot_sync(~0u,n>32);
    if (n>0 && n<=32) {
        const float4 q=conics[i];
        const float2 center=xy[i];
        const float cutoff=2.f*__logf(255.f*q.w)+.005f;
        unsigned bits=0, k=0;
        for (int y=lo.y;y<hi.y;++y)
            for (int x=lo.x;x<hi.x;++x,++k)
                bits |= unsigned(acceptTile(x,y,center,q,cutoff))<<k;
        masks[i]=bits;
        counts[i]=__popc(bits);
    } else if (i<P && n==0) counts[i]=0;
    while (large) {
        const int src=__ffs(large)-1, id=(i&~31)+src;
        large&=large-1;
        const int a=__shfl_sync(~0u,n,src);
        const int w=__shfl_sync(~0u,int(hi.x-lo.x),src);
        const int x0=__shfl_sync(~0u,int(lo.x),src);
        const int y0=__shfl_sync(~0u,int(lo.y),src);
        const float4 q=conics[id];
        const float2 center=xy[id];
        const float cutoff=2.f*__logf(255.f*q.w)+.005f;
        unsigned total=0;
        for (int k=0;k<a;k+=32) {
            const int t=k+lane;
            const unsigned bits=__ballot_sync(~0u,t<a && acceptTile(x0+t%w,y0+t/w,center,q,cutoff));
            if (!lane) masks[id+(k/32)*P]=bits;
            total+=__popc(bits);
        }
        if (!lane) counts[id]=total;
    }
}

__global__ void compactEmit(int P, const float2* xy, const float* depths,
                            const uint32_t* offsets, uint64_t* keys, uint32_t* ids,
                            int* radii, dim3 grid, uint32_t cap, const uint32_t* masks) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const unsigned lane=threadIdx.x&31;
    if (!i) radii[P]=int(offsets[P-1]);
    const unsigned off=(i>0 && i<P) ? offsets[i-1]:0;
    uint2 lo={},hi={};
    int n=0;
    if (i<P && off<cap && offsets[i]>off) {
        getRect(xy[i],radii[i],lo,hi,grid);
        n=(hi.x-lo.x)*(hi.y-lo.y);
    }
    unsigned large=__ballot_sync(~0u,n>32);
    if (n>0 && n<=32) {
        unsigned bits=masks[i],dst=off;
        const int w=hi.x-lo.x;
        const unsigned tile0=lo.y*grid.x+lo.x;
        const unsigned z=__float_as_uint(depths[i]);
        while (bits && dst<cap) {
            const int t=__ffs(bits)-1;
            bits&=bits-1;
            const unsigned tile=tile0+(t/w)*grid.x+t%w;
            keys[dst]=(uint64_t(tile)<<32)|z;
            ids[dst++]=i;
        }
    }
    while (large) {
        const int src=__ffs(large)-1,id=(i&~31)+src;
        large&=large-1;
        const int a=__shfl_sync(~0u,n,src);
        const int w=__shfl_sync(~0u,int(hi.x-lo.x),src);
        const unsigned tile0=__shfl_sync(~0u,lo.y*grid.x+lo.x,src);
        const unsigned z=__float_as_uint(depths[id]);
        unsigned dst=__shfl_sync(~0u,off,src);
        for(int k=0;k<a;k+=32) {
            const unsigned bits=masks[id+(k/32)*P];
            const unsigned index=dst+__popc(bits & ((1u<<lane)-1u));
            if ((bits&(1u<<lane)) && index<cap) {
                const int t=k+lane;
                const unsigned tile=tile0+(t/w)*grid.x+t%w;
                keys[index]=(uint64_t(tile)<<32)|z;
                ids[index]=id;
            }
            dst+=__popc(bits);
        }
    }
}

'''


def patch(root):
    path = Path(root)/'cuda_rasterizer'/'rasterizer_impl.cu'
    s, sep, tail = path.read_text().partition('int CudaRasterizer::Rasterizer::evaluateTransmittance(')
    if not sep or 'Potential 32-bit Gaussian tile-count overflow' not in s:
        raise ValueError('Expected graph/cull-patched stage')
    lo=s.index('const float lx=x*BLOCK_X')
    hi=s.index('if(m>cutoff)continue;',lo)
    test=s[lo:hi].replace('points_xy[idx]','center').replace(' '*20,' '*8)+'return !(m>cutoff);'
    marker='__global__ void duplicateWithKeys('
    s=once(s,marker,KERNELS.replace('@PREDICATE@',test)+marker)
    s=once(s,'char* chunkptr          = geometryBuffer(chunk_size);','''const size_t mask_start=(chunk_size+127)&~size_t(127);
    char* chunkptr = geometryBuffer(mask_start+sizeof(uint32_t)*size_t(P)*((size_t(tiles)+31)/32));
    auto* masks=reinterpret_cast<uint32_t*>(chunkptr+mask_start);''')
    marker='    // Compute prefix sum over full list of touched tile counts by Gaussians'
    s=once(s,marker,'''    compactOverlapCount<<<(P+255)/256,256,0,stream>>>(
        P,tile_grid,geomState.means2D,radii,geomState.conic_opacity,masks,geomState.tiles_touched);
    CHECK_CUDA(, debug);
'''+marker)
    s=once(s,'    duplicateWithKeys<<<','    compactEmit<<<')
    s=once(s,'tile_grid, num_rendered, geomState.conic_opacity);','tile_grid, num_rendered, masks);')
    path.write_text(s+sep+tail)


if __name__=='__main__':
    patch(sys.argv[1])
