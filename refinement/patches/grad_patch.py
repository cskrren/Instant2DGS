"""Reuse the sorted forward event list for GGGS's median-depth derivative.

Apply to a private extension after graph, sparse, optional crop, event and
cull patches. The two float planes share ImageState's normal_length pointer.
The high bit of the per-tile maximum signals the original backward scan.
"""
from pathlib import Path
import sys
from graph_patch import once


def patch(root):
    root = Path(root).resolve(strict=True)
    if not (root / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    cu = root / 'cuda_rasterizer'
    impl = cu / 'rasterizer_impl.cu'
    fw = cu / 'render_forward.cu'
    bw = cu / 'render_backward.cu'
    layout = once(impl.read_text(), 'obtain(chunk, img.normal_length, N, 128);',
                  'obtain(chunk, img.normal_length, 2 * N, 128);')
    # P * tiles is guarded against INT_MAX in graph_patch. Each Gaussian
    # appears at most once in each tile, so the top bit is free.
    if 'Potential 32-bit Gaussian tile-count overflow' not in layout:
        raise ValueError('Apply graph_patch first')
    forward = once(fw.read_text(), '    int event_count=0;',
                   '    int event_count=0;\n    bool rescan_slope=false;')
    forward = once(forward, '        const bool overflow = __syncthreads_or(in_range && event_count>CAP);',
                   '''        const bool overflow = __syncthreads_or(in_range && event_count>CAP);
        rescan_slope=overflow;''')
    forward = once(forward, '            out_mdepth[pix_id] = mDepth * rln;',
                   '''            const float z_camera = mDepth * rln;
            out_mdepth[pix_id] = z_camera;
            if (!rescan_slope) {
                // Preserve the original z -> metric depth rounding in backward.
                const float metric_depth = z_camera * norm3df(pixnf.x, pixnf.y, 1.f);
                float dT_dtm = 0.f;
                if (metric_depth != 0.f) {
                    // Only in-range rays have nonzero depth. A tile with even
                    // one such ray beyond CAP uses the original scan instead.
                    for (int k = 0; k < event_count; ++k) {
                        const float3 ev = events[k][block.thread_rank()];
                        const float t_delta = (metric_depth - ev.x) * ev.y;
                        const float Gt = ev.z * expf(-0.5f * t_delta * t_delta);
                        dT_dtm += -0.25f * Gt / (1.f - Gt) * fabsf(t_delta) * ev.y;
                    }
                }
                normal_length[H * W + pix_id] = dT_dtm;
            }''')
    forward = once(forward, 'max_contributors[block_id] = block_max;',
                   'max_contributors[block_id] = block_max | (rescan_slope ? 0x80000000u : 0u);')

    backward = once(bw.read_text(), '    const uint32_t max_contributor = max_contributors[block_id];',
                    '''    const uint32_t tile_word = max_contributors[block_id];
    const bool rescan_slope = (tile_word & 0x80000000u) != 0;
    const uint32_t max_contributor = tile_word & 0x7fffffffu;''')
    # Keep the original loop including both block.sync barriers under a
    # block-uniform condition. Helper lanes never read an invalid pixel.
    i = backward.index('        int toDo        = max_contributor;', backward.index('        float dT_dtm    = 0.f;'))
    j = backward.index('        dL_dmt_dT_dtm = dL_dpixel_mt / fmaxf(-dT_dtm, 1e-7f);', i)
    scan = backward[i:j]
    if scan.count('block.sync();') != 2 or 'dT_dtm +=' not in scan:
        raise ValueError('Unexpected derivative scan')
    indented = ''.join(('    ' if line.strip() else '') + line for line in scan.splitlines(keepends=True))
    backward = backward[:i] + '''        if (rescan_slope) {
''' + indented + '''        } else if (inside) {
            dT_dtm = normal_length[H * W + pix_id];
        }
''' + backward[j:]
    impl.write_text(layout)
    fw.write_text(forward)
    bw.write_text(backward)


if __name__ == '__main__':
    patch(sys.argv[1])
