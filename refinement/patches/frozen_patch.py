"""Elide appearance-gradient buffers and stores during fixed-appearance GGGS.

Apply to a private build_dense stage with 'frozen' last. GG_FROZEN=1 is
checked on the host at capture time. Trainable SH or SG always uses the
original path. The four frozen outputs are read-only broadcast zeros.
"""
from pathlib import Path
import re
import sys

from graph_patch import once


def binding(src):
    src = once(src, '#include <cstdio>', '#include <cstdio>\n#include <cstdlib>')
    begin = src.index('    torch::Tensor dL_dsh ')
    end = src.index('    torch::Tensor dL_dscales ', begin)
    variables = ('dL_dsh', 'dL_dsg_axis', 'dL_dsg_sharpness', 'dL_dsg_color')
    inputs = ('sh', 'sg_axis', 'sg_sharpness', 'sg_color')
    setup = """    // Keep the tuple ABI. Never pass a broadcast view as a writable pointer.
    const char* mode = std::getenv("GG_FROZEN");
    const bool frozen = mode && mode[0]=='1' && !mode[1] &&
        !sh.requires_grad() && !sg_axis.requires_grad() &&
        !sg_sharpness.requires_grad() && !sg_color.requires_grad();
    torch::Tensor zero;
    if (frozen) zero = torch::zeros({1}, means3D.options());
"""
    alloc = src[begin:end]
    for out, arg in zip(variables, inputs):
        # Keep the original dimensions even for a missing SH/SG input.
        shape = '{P, SHM, 3}' if arg == 'sh' else ('{P, SGM}' if arg == 'sg_sharpness' else '{P, SGM, 3}')
        old = re.search(r'    torch::Tensor ' + out + r' += (.*);', alloc)
        if not old or old[1] != 'torch::zeros(' + shape + ', means3D.options())':
            raise ValueError('Unexpected gradient allocation for ' + out)
        alloc = once(alloc, old[0], f'    torch::Tensor {out} = frozen ? zero.expand({shape}) : {old[1]};')
    src = src[:begin] + setup + alloc + src[end:]
    for out in variables:
        ptr = out + '.contiguous().data_ptr<float>()'
        src = once(src, ptr, 'frozen ? nullptr : ' + ptr)
    return src


def backward(src):
    fn = '__device__ __forceinline__ void computeColorFromSHSG('
    src = once(src, fn, 'template<bool Frozen>\n' + fn)
    src = once(src, 'template <int C>\n__global__ void preprocessCUDA(',
               'template <int C, bool Frozen>\n__global__ void preprocessCUDA(')
    src = once(src, 'computeColorFromSHSG(idx,', 'computeColorFromSHSG<Frozen>(idx,')
    # Do not even form per-Gaussian offsets from null pointers.
    for var, stride in [('dL_dsh', 'SHM'), ('dL_dsg_axis_p', 'SGM'),
                        ('dL_dsg_sharpness_p', 'SGM'), ('dL_dsg_color_p', 'SGM')]:
        pattern = rf'({var} += )([^;\n]+ \+ idx \* {stride});'
        src, count = re.subn(pattern, r'\1Frozen ? nullptr : \2;', src)
        if count != 1:
            raise ValueError('Unexpected gradient pointer for ' + var)
    # Only guard coefficient writes. Leave all dRGB/dDir and SG dL/dDir
    # expressions, normalization and their final contribution to xyz intact.
    for pattern, expected in [(r'dL_dsh\[\d+\]', 16), (r'dL_dsg_\w+_p\[g\]', 3)]:
        src, count = re.subn(r'(?m)^([ ]+)(' + pattern + r' += )', r'\1if constexpr (!Frozen) \2', src)
        if count != expected:
            raise ValueError('Unexpected appearance gradient writes')
    begin = src.index('    preprocessCUDA<NUM_CHANNELS><<<')
    end = src.index(');', begin) + 2
    call = src[begin:end]
    dispatch = '''    if (!dL_dsh && !dL_dsg_axis && !dL_dsg_sharpness && !dL_dsg_color) {
''' + call.replace('<NUM_CHANNELS>', '<NUM_CHANNELS, true>') + '''
    } else {
''' + call.replace('<NUM_CHANNELS>', '<NUM_CHANNELS, false>') + '''
    }'''
    return src[:begin] + dispatch + src[end:]


if __name__ == '__main__':
    stage = Path(sys.argv[1])
    host = stage/'rasterize_points.cu'
    kernel = stage/'cuda_rasterizer'/'render_backward.cu'
    host_src = binding(host.read_text())
    kernel_src = backward(kernel.read_text())
    host.write_text(host_src)
    kernel.write_text(kernel_src)
