"""Bound shared memory per tile. Back deep rays with an image scratch plane.
Applies to an already grad-patched extension. Preserve exact FP32 event order.
"""
from pathlib import Path
from graph_patch import once
import sys
p=Path(sys.argv[1])/'cuda_rasterizer'
impl=p/'rasterizer_impl.cu'
f=p/'render_forward.cu'
s=f.read_text()
s=once(s,'    constexpr int CAP = GG_BATCH <= 32 ? 80 : GG_BATCH <= 64 ? 40 : 8;', '''    constexpr int LOCAL = GG_BATCH<=32 ? 20 : GG_BATCH<=64 ? 12 : 6;
    constexpr int CAP = 144;
    // One backing plane per deep event, rays are contiguous within each plane.
    auto slow = reinterpret_cast<float3*>(normal_length + 2*W*H);
    auto spill_idx = [=] __device__(int k){ return (size_t)(k-LOCAL)*W*H+pix_id; };''')
s=once(s,'float3 events[CAP][GG_BATCH];','''float3 events[LOCAL][GG_BATCH];
    auto event_at = [&] __device__(int k) {
        return k<LOCAL ? events[k][block.thread_rank()] : slow[spill_idx(k)];
    };''')
s=once(s,'''                if(event_count<CAP)
                    events[event_count][block.thread_rank()]={t,ray_plane.w,alpha};''','''                if(event_count<LOCAL)
                    events[event_count][block.thread_rank()]={t,ray_plane.w,alpha};
                else if(event_count<CAP)
                    slow[spill_idx(event_count)]={t,ray_plane.w,alpha};''')
assert s.count('=events[k][block.thread_rank()];')+s.count('= events[k][block.thread_rank()];')==2
s=s.replace('=events[k][block.thread_rank()];','=event_at(k);').replace('= events[k][block.thread_rank()];','= event_at(k);')
impl.write_text(once(impl.read_text(), 'obtain(chunk, img.normal_length, 2 * N, 128);','obtain(chunk, img.normal_length, (2 + 3 * 144) * N, 128);'))
f.write_text(s)
