"""Exact tile enumeration with a second work list for broad splats.
Scratch follows GeometryState in the existing captured allocation. The original
prefix scan determines write offsets, independently of the work-list order.
"""
from pathlib import Path
import sys,re
from graph_patch import once

CODE = r"""
// At most 1024 tiles: 10 bits base, 11 bits width, 11 bits area.
constexpr unsigned TINY_LIMIT=12;
__device__ __forceinline__ unsigned rowFor(unsigned t, float rcp) {
    // For t<1024 the half-cell margin is >4000 times the round-off error.
    return __float2uint_rz((float(t)+.5f)*rcp);
}
__global__ void v7SmallCount(int P,dim3 grid,const float2* xy,const int* radii,
        const float4* conics,unsigned* masks,unsigned* counts,unsigned* rect,unsigned* list) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned n=0,w=0;
    uint2 lo={},hi={};
    if (i<P && radii[i]>0 && !(conics[i].w<1.f/@INV@)) {
        getRect(xy[i],radii[i],lo,hi,grid);
        w=hi.x-lo.x;
        n=w*(hi.y-lo.y);
    }
    unsigned large=__ballot_sync(~0u,n>TINY_LIMIT);
    unsigned lane=threadIdx.x&31;
    if(large) {
        unsigned pos=0;
        if(!lane) pos=atomicAdd(list,__popc(large));
        pos=__shfl_sync(~0u,pos,0);
        if(n>TINY_LIMIT)list[1+pos+__popc(large&((1u<<lane)-1))]=i;
    }
    if(i>=P)return;
    if(!n){counts[i]=0;return;}
    rect[i]=(n<<21)|(w<<10)|(lo.y*grid.x+lo.x);
    if(n>TINY_LIMIT)return;
    const float4 q=conics[i];
    const float2 center=xy[i];
    const float cutoff=2.f*__logf(@INV@*q.w)+.005f;
    unsigned bits=0,k=0;
    for(int y=lo.y;y<hi.y;++y)
        for(int x=lo.x;x<hi.x;++x,++k)
            bits |= unsigned(acceptTile(x,y,center,q,cutoff))<<k;
    masks[i]=bits;
    counts[i]=__popc(bits);
}

__global__ void v7LargeCount(unsigned gx,unsigned words,const float2* xy,const float4* conics,
        unsigned* masks,unsigned* counts,const unsigned* rect,const unsigned* list) {
    unsigned lane=threadIdx.x&31;
    for(unsigned j=(blockIdx.x*blockDim.x+threadIdx.x)/32;j<list[0];j+=gridDim.x*(blockDim.x/32)) {
        const unsigned i=list[j+1],v=rect[i],n=v>>21,w=(v>>10)&2047,base=v&1023;
        const unsigned y0=base/gx,x0=base-y0*gx;
        const float inv=__frcp_rn(float(w));
        const float4 q=conics[i];
        const float2 center=xy[i];
        const float cutoff=2.f*__logf(@INV@*q.w)+.005f;
        unsigned count=0;
        for(unsigned k=0;k<n;k+=32) {
            unsigned t=k+lane,y=rowFor(t,inv);
            unsigned bits=__ballot_sync(~0u,t<n && acceptTile(x0+t-y*w,y0+y,center,q,cutoff));
            if(!lane)masks[j*words+(k>>5)]=bits;
            count+=__popc(bits);
        }
        if(!lane)counts[i]=count;
    }
}

__global__ void v7SmallEmit(int P,unsigned gx,const float* depth,const unsigned* offsets,
        uint64_t* keys,unsigned* ids,int* radii,unsigned cap,const unsigned* masks,const unsigned* rect) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(!i)radii[P]=int(offsets[P-1]);
    if(i>=P)return;
    unsigned dst=i?offsets[i-1]:0;
    if(dst>=cap || offsets[i]<=dst)return;
    const unsigned v=rect[i],n=v>>21;
    if(n>TINY_LIMIT)return;
    unsigned w=(v>>10)&2047,base=v&1023,bits=masks[i],z=__float_as_uint(depth[i]);
    float inv=__frcp_rn(float(w));
    while(bits && dst<cap){
        unsigned t=__ffs(bits)-1;
        bits&=bits-1;
        unsigned tile=base+t+rowFor(t,inv)*(gx-w);
        keys[dst]=(uint64_t(tile)<<32)|z;
        ids[dst++]=i;
    }
}

__global__ void v7LargeEmit(unsigned gx,unsigned words,const float* depth,const unsigned* offsets,
        uint64_t* keys,unsigned* ids,unsigned cap,const unsigned* masks,const unsigned* rect,const unsigned* list) {
    unsigned lane=threadIdx.x&31;
    for(unsigned j=(blockIdx.x*blockDim.x+threadIdx.x)/32;j<list[0];j+=gridDim.x*(blockDim.x/32)){
        unsigned i=list[j+1];
        unsigned dst=i?offsets[i-1]:0;
        if(dst>=cap || offsets[i]<=dst)continue;
        unsigned v=rect[i],n=v>>21,w=(v>>10)&2047,base=v&1023,z=__float_as_uint(depth[i]);
        float inv=__frcp_rn(float(w));
        const unsigned word=(32*lane<n)?masks[j*words+lane]:0;
        for(unsigned k=0;k<n;k+=32) {
            unsigned bits=__shfl_sync(~0u,word,k>>5);
            unsigned pos=dst+__popc(bits&((1u<<lane)-1u));
            if((bits&(1u<<lane)) && pos<cap) {
                unsigned t=k+lane;
                unsigned tile=base+t+rowFor(t,inv)*(gx-w);
                keys[pos]=(uint64_t(tile)<<32)|z;
                ids[pos]=i;
            }
            dst+=__popc(bits);
        }
    }
}
"""

def patch(root):
    p=Path(root)/'cuda_rasterizer/rasterizer_impl.cu'
    s=p.read_text()
    at='__global__ void compactOverlapCount('
    # Preserve the final cutoff after thin_patch.py instead of assuming the default upstream cutoff.
    body=s.split(at,1)[1].split('__global__ void compactEmit',1)[0]
    den=re.findall(r'conics\[i\]\.w<1\.f/(\d+\.f)',body)
    if len(den)!=1 or body.count('__logf('+den[0]+'*q.w)')!=2:
        raise ValueError('Review the original overlap predicate')
    s=once(s,at,CODE.replace('@INV@',den[0])+'\n'+at)
    s=once(s,'char* chunkptr = geometryBuffer(mask_start+sizeof(uint32_t)*size_t(P)*((size_t(tiles)+31)/32));',
        '''const unsigned words=(unsigned(tiles)+31)/32;
    const bool queued=tiles<=1024;
    size_t alloc=size_t(P)*words + (queued?size_t(P)*3+1:0);
    char* chunkptr = geometryBuffer(mask_start+sizeof(uint32_t)*alloc);''')
    for marker,code in [('    compactOverlapCount<<<','''    unsigned* rect=queued?masks+size_t(P)*(words+1):nullptr;
    unsigned* list=queued?rect+P:nullptr;
    if(queued) {
        cudaMemsetAsync(list,0,sizeof(unsigned),stream);
        v7SmallCount<<<(P+255)/256,256,0,stream>>>(P,tile_grid,geomState.means2D,radii,
            geomState.conic_opacity,masks,geomState.tiles_touched,rect,list);
        v7LargeCount<<<512,128,0,stream>>>(tile_grid.x,words,geomState.means2D,
            geomState.conic_opacity,masks+P,geomState.tiles_touched,rect,list);
    } else {'''),
        ('    compactEmit<<<','''    if(queued) {
        v7SmallEmit<<<(P+255)/256,256,0,stream>>>(P,tile_grid.x,geomState.depths,geomState.point_offsets,
            binningState.point_list_keys_unsorted,binningState.point_list_unsorted,radii,num_rendered,masks,rect);
        v7LargeEmit<<<512,128,0,stream>>>(tile_grid.x,words,geomState.depths,geomState.point_offsets,
            binningState.point_list_keys_unsorted,binningState.point_list_unsorted,num_rendered,masks+P,rect,list);
    } else {''')]:
        a=s.index(marker)
        b=s.index(');',a)+2
        s=s[:a]+code+'\n'+s[a:b]+'\n    }'+s[b:]
    p.write_text(s)

if __name__=='__main__':patch(sys.argv[1])
