"""Specialize the forward pass for RGB-D export, leaving training calls unchanged."""
from pathlib import Path
from graph_patch import once
import sys
path=Path(sys.argv[1])/'cuda_rasterizer/render_forward.cu'
s=path.read_text()
s=once(s,'int GG_STEP = 1>','int GG_STEP = 1, bool MAPS = false>')
# No backward pass is allowed with this specialization. All calculations
# influencing RGB, transmittance, and the continuous median retain their order.
s=once(s,'collected_normals[block.thread_rank()]    = normals[coll_id];',
       'if constexpr (!MAPS) collected_normals[block.thread_rank()] = normals[coll_id];')
s=once(s,'float3 normal    = collected_normals[j];',
       'float3 normal{}; if constexpr (!MAPS) normal = collected_normals[j];')
s=once(s,'n_contrib[pix_id] = last_contributor;', 'if constexpr (!MAPS) n_contrib[pix_id] = last_contributor;')
s=once(s,'out_alpha[pix_id] = 1.f - T;', 'if constexpr (!MAPS) out_alpha[pix_id] = 1.f - T;')
s=once(s,'if (!rescan_slope) {','if constexpr (!MAPS) {\n            if (!rescan_slope) {')
s=once(s,'last_contributor ? Normal[ch] / len_normal : 0.f;',
       'last_contributor ? Normal[ch] / len_normal : 0.f;\n            }')
s=once(s,'if (block.thread_rank() == 0)\n        max_contributors[block_id]',
       'if (!MAPS && block.thread_rank() == 0)\n        max_contributors[block_id]')
s=once(s,'#define RENDER_CUDA_CALL(template_depth, template_stride)',
       '#define RENDER_CUDA_CALL(template_depth, template_stride, maps)')
s=once(s,'SPLIT_ITERATIONS, template_stride><<<','SPLIT_ITERATIONS, template_stride, maps><<<')
for flag in ['true','false']:
    for stride in (1,2,4):
        s=once(s,f'RENDER_CUDA_CALL({flag}, {stride});',f'RENDER_CUDA_CALL({flag}, {stride}, false);')
s=once(s,'else RENDER_CUDA_CALL(true, 1, false);','''else if (std::getenv("GG_FORWARD_MAPS")) RENDER_CUDA_CALL(true, 1, true);
        else RENDER_CUDA_CALL(true, 1, false);''')
path.write_text(s)
