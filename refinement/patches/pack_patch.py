"""Group overflow events by tile and rank instead of by full-image pixel.
Allocate only one slot per sampled ray. Preserve the two original float planes.
"""
from pathlib import Path
from graph_patch import once
import os,sys
cu=Path(sys.argv[1])/'cuda_rasterizer'
f=cu/'render_forward.cu'
s=f.read_text()
s=once(s,'auto slow = reinterpret_cast<float3*>(normal_length + 2*W*H);','''constexpr int ACTIVE=BLOCK_SIZE/(GG_STEP*GG_STEP);
    auto slow = reinterpret_cast<float4*>(normal_length + ((2*W*H+3)&~3));''')
s=once(s,'return (size_t)(k-LOCAL)*W*H+pix_id;', 'return ((size_t)block_id*CAP+(k-LOCAL))*ACTIVE+block.thread_rank();')
s=once(s,'return k<LOCAL ? events[k][block.thread_rank()] : slow[spill_idx(k)];','''if(k<LOCAL)return events[k][block.thread_rank()];
        const float4 r=slow[spill_idx(k)];
        return make_float3(r.x,r.y,r.z);''')
s=once(s,'slow[spill_idx(event_count)]={t,ray_plane.w,alpha};','slow[spill_idx(event_count)]={t,ray_plane.w,alpha,0.f};')
shared=int(os.environ.get('GG_LOCAL',12))
assert 1<=shared<=48
s=once(s,'GG_BATCH<=32 ? 20 : GG_BATCH<=64 ? 12 : 6;',f'GG_BATCH<=32 ? {shared} : GG_BATCH<=64 ? {shared} : 6;')
unroll=int(os.getenv('GG_UNROLL','1'))
if unroll>1:
    for loop in ['for(int k=0;k<event_count;k++){','for (int k = 0; k < event_count; ++k) {']:
        s=once(s,loop,f'#pragma unroll {unroll}\n                    '+loop)
f.write_text(s)
f=cu/'rasterizer_impl.cu'
s=f.read_text()
s=once(s,'(2 + 3 * 512) * N','2 * N')
s=once(s,'size_t img_chunk_size = required<ImageState>(width * height);','''const char* raw_stride = std::getenv("GG_STRIDE");
    int sample = raw_stride ? std::atoi(raw_stride) : 1;
    if (sample != 2 && sample != 4) sample = 1;
    size_t img_chunk_size = required<ImageState>(width * height) + 16
        + sizeof(float4)*512*size_t(tiles)*(BLOCK_SIZE/(sample*sample));''')
f.write_text(s)
