"""Make a *copy* of the GGGS render extension CUDA-graph safe.

Run python graph_patch.py <extension-copy>. Set GG_CAP before capture.
The radii tensor has P+1 entries. Accumulate its last element on device across
replays. If that maximum exceeds GG_CAP, discard the run, enlarge and recapture.
Only differentiable image render is supported. The other upstream APIs still
contain CPU count reads. Use debug=False and a contiguous fixed-size model.
"""
from pathlib import Path
import sys

CUDA = '#include <c10/cuda/CUDAStream.h>\n'
STREAM = 'c10::cuda::getCurrentCUDAStream().stream()'


def once(s, before, after):
    if s.count(before) != 1:
        raise ValueError(f"Unexpected GGGS source for {before!r}: {s.count(before)} matches")
    return s.replace(before, after)


def launches(s, count):
    if s.count('<<<') != count:
        raise ValueError("Unexpected kernel launch count")
    return s.replace('>>>(', ', 0, ' + STREAM + '>>>(')


def patch(root):
    root = Path(root).resolve(strict=True)
    if not (root / ".sprint-work").is_file():
        raise ValueError("Expected a private build tree created by generate.py")
    cu = root / 'cuda_rasterizer'
    impl = cu / 'rasterizer_impl.cu'
    binding = root / 'rasterize_points.cu'
    before, sep, other = impl.read_text().partition('int CudaRasterizer::Rasterizer::evaluateTransmittance(')
    if not sep:
        raise ValueError("Cannot find GGGS render path")
    # Keep wrapper defaults for uncaptured non-render calls.
    before = once(before,
        'int* radii,\n    dim3 grid) {',
        'int* radii,\n    dim3 grid, uint32_t capacity = 0) {')
    before = once(before, '    // Generate no key/value pair for invisible Gaussians',
        '''    // P+1 is allocated by the patched torch binding. Store the actual
    // count, even on overflow, so callers can reject truncated runs.
    if (capacity && idx == 0) radii[P] = static_cast<int>(offsets[P - 1]);
    // Generate no key/value pair for invisible Gaussians''')
    before = once(before, '                uint64_t key = y * grid.x + x;',
        '''                if (capacity && off >= capacity) return;
                uint64_t key = y * grid.x + x;''')
    before = once(before,
        'identifyTileRanges(int L, const uint64_t* point_list_keys, uint2* ranges) {',
        '''identifyTileRanges(int L, const uint64_t* point_list_keys, uint2* ranges,
                                   const uint32_t* active = nullptr) {
    // All-ones sentinel keys sort after valid tile IDs. Never visit them.
    if (active && *active < static_cast<uint32_t>(L)) L = static_cast<int>(*active);''')
    before = once(before, '    obtain(chunk, geom.internal_radii, P, 128);',
        '    obtain(chunk, geom.internal_radii, P + 1, 128);')
    before = before.replace('geom.tiles_touched, geom.tiles_touched, P);',
                            'geom.tiles_touched, geom.tiles_touched, P, ' + STREAM + ');')
    before = once(before, 'tiles.tile_rounds, tiles.tile_rounds, N);',
                  'tiles.tile_rounds, tiles.tile_rounds, N, ' + STREAM + ');')
    before = once(before, 'binning.point_list_unsorted, binning.point_list, P);',
                  'binning.point_list_unsorted, binning.point_list, P, 0, 64, ' + STREAM + ');')
    before = once(before, '    const int tiles = tile_grid.x * tile_grid.y;',
        '''    const int tiles = tile_grid.x * tile_grid.y;
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const char *raw_cap = std::getenv("GG_CAP");
    char *end = nullptr;
    const long cap = raw_cap ? std::strtol(raw_cap, &end, 10) : 0;
    if (cap <= 0 || cap > INT_MAX - 255 || !end || *end)
        throw std::runtime_error("GG_CAP must be a positive int, at most INT_MAX-255");
    if (tiles <= 0 || static_cast<int64_t>(P) * tiles > INT_MAX)
        throw std::runtime_error("Potential 32-bit Gaussian tile-count overflow");
    if (debug) throw std::runtime_error("Captured GGGS render requires debug=False");''')
    before = once(before, 'geomState.tiles_touched, geomState.point_offsets, P), debug)',
                  'geomState.tiles_touched, geomState.point_offsets, P, stream), debug)')
    begin = before.index('    // Retrieve total number')
    end = before.index('    size_t binning_chunk_size', begin)
    before = before[:begin] + '    const int num_rendered = static_cast<int>(cap);\n' + before[end:]
    before = once(before, '    // For each instance to be rendered, produce adequate [ tile | depth ] key',
        '''    cudaMemsetAsync(binningState.point_list_keys_unsorted, 0xff,
                    sizeof(uint64_t) * num_rendered, stream);
    cudaMemsetAsync(binningState.point_list_unsorted, 0,
                    sizeof(uint32_t) * num_rendered, stream);
    // For each instance to be rendered, produce adequate [ tile | depth ] key''')
    before = once(before, '        radii,\n        tile_grid);',
                  '        radii,\n        tile_grid, num_rendered);')
    before = once(before, 'num_rendered, 0, 32 + bit),', 'num_rendered, 0, 32 + bit, stream),')
    before = once(before, 'cudaMemset(tileState.gaussian_ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2))',
                  'cudaMemsetAsync(tileState.gaussian_ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2), stream)')
    before = once(before, '            tileState.gaussian_ranges);',
                  '            tileState.gaussian_ranges, geomState.point_offsets + P - 1);')
    before = launches(before, 3)
    assert 'cudaMemcpy(' not in before and 'cudaMemset(' not in before
    assert before.count('<<<') == before.count(STREAM + '>>>(')
    files = {impl: CUDA + '#include <cstdlib>\n#include <climits>\n' + before + sep + other}
    for name, expected in [('render_forward.cu',2), ('render_backward.cu',3)]:
        f = cu / name
        new = CUDA + launches(f.read_text(), expected)
        assert new.count(STREAM + '>>>(') == expected
        files[f] = new
    prefix, sep, tail = binding.read_text().partition('RasterizeGaussiansBackwardCUDA(')
    if not sep:
        raise ValueError("Missing backward binding")
    files[binding] = once(prefix, 'torch::Tensor radii      = torch::full({P},',
                          'torch::Tensor radii      = torch::full({P + 1},') + sep + tail
    for f, s in files.items():
        f.write_text(s)


if __name__ == '__main__':
    patch(sys.argv[1])
