"""Generate the indexed NCC kernel from a clean GGGS source tree."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Unexpected source around '+old)
    return s.replace(old, new)


def generate():
    src = Path(sys.argv[2])/'submodules/warp-patch-ncc/cuda_warp_patch_ncc/warp_patch_ncc_impl.cu'
    code, sep, _ = src.read_text().partition('\nvoid forward_mode_differentiation(')
    if not sep or not code.rstrip().endswith('valid[idx]        = valid_patch;\n}'):
        raise ValueError('Unexpected NCC kernel boundary')
    code = once(code, 'forward_mode_differentiation_CUDA(', 'indexed_ncc_v7(')
    code = once(code, 'const float3* __restrict__ normals,', 'const float* __restrict__ normals,')
    code = once(code, '''    const float* __restrict__ image_r,
    const float* __restrict__ image_n,''', '''    const float* __restrict__ gray,
    const long long* __restrict__ pair,
    const long long* __restrict__ bank,
    const float* __restrict__ confidence,''')
    code = once(code, '''    if (idx >= P)
        return;''', '''    if (idx >= P)
        return;
    // Rejecting these pixels affects only NCC. joint_output still accumulates
    // their RGB loss and normals runs over the full image as usual.
    valid[idx]=false;
    if (!(depths[idx]>.2f) || (confidence && confidence[idx]==0.f)) return;
    const float* image_r=gray+pair[0]*image_width_r*image_height_r;
    const float* image_n=gray+pair[1]*image_width_n*image_height_n;''')
    code = once(code, 'uv_center_r = uvs[idx];', 'uv_center_r = uvs[(*bank)*P+idx];')
    code = once(code, 'normal    = normals[idx];',
                'normal    = make_float3(normals[idx],normals[P+idx],normals[2*P+idx]);')
    # Preserve the projection, confidence, cache addressing and full cache
    # writes. Only the input UV pointer changes. Use the pre-crop N here.
    hot = (ROOT/'hot.cu').read_text()
    begin = hot.index('__global__ void consistency(')
    gate = hot[begin:hot.index('extern "C" void gate(', begin)]
    gate = once(gate,'__global__ void consistency(', '__global__ void indexed_gate_v7(')
    gate = once(gate,'float z=d[i];','uv+=(*bank)*N;\n float z=d[i];')
    return code+'\n'+gate


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x') as f:
        f.write(generate())
