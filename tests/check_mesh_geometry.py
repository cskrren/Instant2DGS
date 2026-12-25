"""Exercise the production geometry accumulator with a C++17 host compiler.

Half intrinsics use float substitutes. With --model, also test the CUDA graph,
camera ordering, output reuse and RGB agreement against the native RGB path.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_disk_projection import PRELUDE, part

HOST = r"""
namespace FORWARD { constexpr int kGeometryChannels = 6; }
using __half = float;
float __float2half_rn(float x) { return x; }
float __half2half2(float x) { return x; }
float __low2float(float x) { return x; }
float h2exp2Approx(float x) { return exp2f(x); }
bool __hlt(float x, float y) { return x < y; }
float __saturatef(float x) { return clamp(x, 0.f, 1.f); }
"""

TEST = r"""
int main() {
    const float bg[] = {0.2f, 0.4f, 0.6f};
    const float4 M = {2.f, 0.f, 0.f, 2.f};
    const float3 red = {1.f, 0.f, 0.f}, green = {0.f, 1.f, 0.f}, blue = {0.f, 0.f, 1.f};
    constexpr size_t plane = 5;
    float out[6 * plane] = {};
    auto check = [&](const GeometryPixel& p, array<float,6> expected) {
        p.store(out + 2, plane, bg);
        for (int i=0; i<6*plane; ++i) {
            float target = i%plane==2 ? expected[i/plane] : 0.f;
            if (!(fabs(out[i]-target) < 1.e-5f)) {
                printf("output %d got %g expected %g\n", i, out[i], target);
                exit(1);
            }
        }
    };
    GeometryPixel p;
    p.blend({}, {0.f,0.f,-9.f,4.f}, M, {0.f,0.f,3.f}, red);
    p.blend({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,kNearPlane}, red);
    check(p, {bg[0],bg[1],bg[2],0.f,0.f,0.f});
    // Alpha weights 1/4, 3/8, 3/16. The second sample crosses 0.5.
    p.blend({}, {0.f,0.f,-2.f,4.f}, M, {0.f,0.f,2.f}, red);
    p.blend({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,4.f}, green);
    p.blend({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,8.f}, blue);
    check(p, {.2875f,.45f,.3f,56.f/13.f,.8125f,4.f});
    GeometryPixel mesh;
    mesh.blendMedian({}, {0.f,0.f,-2.f,4.f}, M, {0.f,0.f,2.f}, red);
    mesh.blendMedian({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,4.f}, green);
    mesh.blendMedian({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,8.f}, blue);
    check(mesh, {.2875f,.45f,.3f,0.f,.8125f,4.f});
    // Perspective depth uses the intersection and the singular low-pass uses the centre.
    GeometryPixel tilted, singular;
    tilted.blend({1.f,0.f}, {0.f,0.f,-1.f,4.f}, M, {.5f,0.f,3.f}, red);
    singular.blend({}, {0.f,0.f,-1.f,0.f}, {}, {.5f,0.f,3.f}, green);
    const float a = .5f*expf(-2.f/9.f);
    check(tilted, {a+(1-a)*.2f,(1-a)*.4f,(1-a)*.6f,4.f,a,4.f});
    check(singular, {.1f,.7f,.3f,3.f,.5f,3.f});
    singular.blend({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,6.f}, {5.f,0.f,0.f});
    check(singular, {1.f,.6f,.15f,4.f,.75f,3.f});
    // Direct median rendering skips expected depth and uses the same depth gates.
    GeometryPixel rejected, meshTilt, meshSingular;
    rejected.blendMedian({}, {0.f,0.f,-9.f,4.f}, M, {0.f,0.f,3.f}, red);
    rejected.blendMedian({}, {0.f,0.f,-1.f,4.f}, M, {0.f,0.f,kNearPlane}, red);
    check(rejected, {bg[0],bg[1],bg[2],0.f,0.f,0.f});
    meshTilt.blendMedian({1.f,0.f}, {0.f,0.f,-1.f,4.f}, M, {.5f,0.f,3.f}, red);
    meshSingular.blendMedian({}, {0.f,0.f,-1.f,0.f}, {}, {.5f,0.f,3.f}, green);
    check(meshTilt, {a+(1-a)*.2f,(1-a)*.4f,(1-a)*.6f,0.f,a,4.f});
    check(meshSingular, {.1f,.7f,.3f,0.f,.5f,3.f});
    GeometryPixel edge;
    const float edgePower = kMinAlphaLog2 - 1.f/256.f;
    edge.blendMedian({}, {0.f,0.f,nextafterf(edgePower,-INFINITY),4.f}, M, {0.f,0.f,4.f}, red);
    if (edge.median != 0.f) return 1;
    edge.blendMedian({}, {0.f,0.f,edgePower,4.f}, M, {0.f,0.f,4.f}, red);
    if (edge.median != 4.f) return 1;
    // Check the actual median path on every pixel of every culled subtile.
    // Sample oblique and singular disks, offscreen centres and near-plane hits.
    mt19937 rng(223);
    auto random = [&](float a, float b){ return uniform_real_distribution<float>(a,b)(rng); };
    int rejectedPixels = 0;
    for (int k=0; k<8192; ++k) {
        Mean2DConicOpacity g{};
        g.xy = {random(-8.f,24.f), random(-8.f,16.f)};
        g.M = {random(-6.f,6.f), random(-6.f,6.f), random(-6.f,6.f), random(-6.f,6.f)};
        if (k % 17 == 0) g.M = {1.f,1.f,0.f,0.f};
        g.w = {random(-.5f,.5f), random(-.5f,.5f)};
        g.z = random(0.f,5.f);
        const float power = random(-8.f,0.f);
        const unsigned mask = diskSubtiles(g, power, {1.5f,1.5f});
        for (int y=0; y<8; ++y) for (int x=0; x<16; ++x) {
            if (mask & (1u << ((y/4)*4+x/4))) continue;
            ++rejectedPixels;
            GeometryPixel sample;
            sample.blendMedian({float(x),float(y)}, {g.xy.x,g.xy.y,power,diskDet(g.M)},
                               g.M, {g.w.x,g.w.y,g.z}, red);
            if (sample.T != 1.f || sample.median != 0.f) {
                printf("Subtile rejected a contributing disk at (%d,%d), sample %d\n", x, y, k);
                return 1;
            }
        }
    }
    if (!rejectedPixels) return 1;
    printf("Geometry accumulator and %d rejected pixel/disk pairs passed\n", rejectedPixels);
}
"""


def check_host():
    code = "\n".join([
        PRELUDE, HOST,
        part("rasterizer/projection.cuh", "constexpr float kNearPlane", "__forceinline__"),
        part("rasterizer/projection.cuh", "constexpr int kMinAlphaExponent", "constexpr int kInverseMinAlpha"),
        part("rasterizer/disk_sample.cuh", "struct DiskSample"),
        part("rasterizer/geometry.cu", "__device__ __forceinline__ float diskDistance2", "// One block"),
        TEST,
    ])
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "geometry"
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                       input=code, text=True, check=True)
        subprocess.run([str(exe)], check=True)


def check_cuda(model_path, iteration):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from mesh_views import native_views

    render, cameras = native_views(model_path, iteration, [1, 0])
    for i in [0, 1, 0, 1]:
        camera, meta = render.views[i], cameras[i]
        assert camera.uid == 1 - i
        np.testing.assert_allclose(camera.world_view_transform.T.cpu().numpy(), meta["world_to_camera"], atol=1.e-6)
        image = render(i)
        assert image.is_cuda and image.is_contiguous() and image.dtype == torch.float32
        assert image.shape == (6, meta["H"], meta["W"])
        assert torch.isfinite(image).all()
        depth, alpha, median = image[3:]
        mask = alpha > 0
        assert mask.any() and (alpha >= 0).all() and (alpha <= 1).all()
        assert (depth[mask] > 0).all() and (median[mask] > 0).all()
        assert (depth[~mask] == 0).all() and (median[~mask] == 0).all()
        out = torch.empty_like(image)
        assert render(i, out=out).data_ptr() == out.data_ptr()
        torch.testing.assert_close(image, out)
        rgb = render.state.render(camera).float() / 255.
        error = (image[:3] - rgb).abs().mean().item()
        assert error < 0.005, error
        print(meta["name"], "native RGB mean absolute error", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path)
    parser.add_argument("--iteration", type=int, default=-1)
    args = parser.parse_args()
    check_host()
    if args.model is not None:
        check_cuda(args.model, args.iteration)
