"""Patch a scratch copy of GGGS for strided ray sampling on the original tile grid.

Use GG_STRIDE=1 (default), 2 or 4. For sparse calls bg must be a contiguous
CUDA float vector [red,green,blue,phase], phase = offset_y*stride + offset_x.
The same bg must be used through backward. The original output buffers are
zero-filled; only selected full-resolution rays receive outputs and gradients.
Set GG_STRIDE before graph capture. The phase itself may vary on every replay.
"""
from pathlib import Path
import re
import sys


def once(source, pattern, replacement):
    if source.count(pattern) != 1:
        raise ValueError(f'Expected exactly one occurrence of {pattern!r}')
    return source.replace(pattern, replacement)


def patched(src, forward):
    src = once(src, '#include "auxiliary.h"', '#include <cstdlib>\n#include "auxiliary.h"')
    start = src.rindex('template <', 0, src.index('    renderCUDA('))
    end = src.index('\n}', src.index('    renderCUDA(')) + 2
    kernel = src[start:end]
    kernel = once(kernel, '>\n__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)',
                  ', int GG_STEP = 1>\n__global__ void __launch_bounds__(BLOCK_X* BLOCK_Y)')
    # A stripe of helper threads keeps backward reductions on complete warps.
    # Never shrink the tile grid or change the projection and camera intrinsics.
    kernel = kernel.replace('BLOCK_SIZE', 'GG_BATCH')
    kernel = once(kernel, '{pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y}',
                  '{pix_min.x + GG_STEP * block.thread_index().x + phase % GG_STEP,\n'
                  '                                       pix_min.y + GG_STEP * block.thread_index().y + phase / GG_STEP}')
    kernel = once(kernel, ' = pix.x < W && pix.y < H;',
                  ' = block.thread_index().y < BLOCK_Y / GG_STEP && pix.x < W && pix.y < H;')
    kernel = once(kernel, '    auto block ', '''    constexpr int GG_X = BLOCK_X / GG_STEP;
    constexpr int GG_Y = (BLOCK_SIZE / (GG_STEP * GG_STEP) < 32) ? 32 / GG_X : BLOCK_Y / GG_STEP;
    constexpr int GG_BATCH = GG_X * GG_Y;
    static_assert(GG_BATCH % 32 == 0 && BLOCK_X % GG_STEP == 0 && BLOCK_Y % GG_STEP == 0,
                  "strided rendering requires complete warps and integral subtiles");
    const unsigned phase = GG_STEP == 1 ? 0u : (unsigned(bg_color[3]) & (GG_STEP * GG_STEP - 1));
    auto block ''')
    if forward:
        kernel = once(kernel, '                                         BLOCK_X,', '                                         GG_X,')
        kernel = once(kernel, '                                         BLOCK_Y, 1>;', '                                         GG_Y, 1>;')
    else:
        kernel = once(kernel, 'float mDepth;', 'float mDepth = 0.f;')
        kernel = once(kernel, 'float dL_dpixel_mt;', 'float dL_dpixel_mt = 0.f;')
    src = src[:start] + kernel + src[end:]
    src = once(src, '#define RENDER_CUDA_CALL(template_depth)', '''    const char* option = std::getenv("GG_STRIDE");
    const int stride = option ? std::atoi(option) : 1;
    if (stride == 2) block = dim3(BLOCK_X / 2, BLOCK_Y / 2);
    if (stride == 4) block = dim3(BLOCK_X / 4, 32 / (BLOCK_X / 4));
#define RENDER_CUDA_CALL(template_depth, template_stride)''')
    src, n = re.subn(r'(renderCUDA<NUM_CHANNELS, template_depth[^>]*?)>(?=\s*<<<)',
                     r'\1, template_stride>', src)
    if n != 1:
        raise ValueError('Unexpected kernel launch')
    src = once(src, '''    if (require_depth)
        RENDER_CUDA_CALL(true);
    else
        RENDER_CUDA_CALL(false);''', '''    if (require_depth) {
        if (stride == 2) RENDER_CUDA_CALL(true, 2);
        else if (stride == 4) RENDER_CUDA_CALL(true, 4);
        else RENDER_CUDA_CALL(true, 1);
    } else {
        if (stride == 2) RENDER_CUDA_CALL(false, 2);
        else if (stride == 4) RENDER_CUDA_CALL(false, 4);
        else RENDER_CUDA_CALL(false, 1);
    }''')
    return src.replace('const dim3 grid, const dim3 block,', 'const dim3 grid, dim3 block,')


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    if not (root / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    files = {}
    for name in ['forward', 'backward']:
        path = root / f'cuda_rasterizer/render_{name}.cu'
        files[path] = patched(path.read_text(), name == 'forward')
    for path, text in files.items():
        path.write_text(text)
