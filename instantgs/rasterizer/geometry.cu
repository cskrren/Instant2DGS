#include <type_traits>
#include "rasterizer/kernels.h"
#include "rasterizer/disk_sample.cuh"

namespace
{
// Conservative disk bounds for each 4x4 group in a 16x8 tile.
__device__ __forceinline__ float diskDistance2(float4 m, float x, float y)
{
    const float u = fmaf(m.w, x, -m.y * y);
    const float v = fmaf(m.x, y, -m.z * x);
    return fmaf(u, u, v * v);
}

__device__ __forceinline__ unsigned diskSubtiles(const Mean2DConicOpacity& g,
    float exponent, float2 first_centre)
{
    const float4 m = g.M;
    const float xx = fmaf(m.x, m.x, m.y * m.y);
    const float yy = fmaf(m.z, m.z, m.w * m.w);
    const float xy = fmaf(m.x, m.z, m.y * m.w);
    const float det = diskDet(m);
    if (!(fabsf(det) > 1.e-5f * (xx + yy + 1.e-4f)))
        return 255u;
    // The distance is homogeneous. Unless the origin is in the box,
    // its minimum lies on a near edge. Minimize along each edge by
    // clamping the unconstrained minimizer of the 1D quadratic.
    const float slope_y = xy * rcpApprox(xx);
    const float slope_x = xy * rcpApprox(yy);
    const float r2 = fmaxf(0.f, (exponent - kMinAlphaLog2 + 1.f / 128.f) / -kConicLog2Scale) * 1.002f;
    const float ax = fmaf(g.w.y, m.z, -g.w.x * m.w);
    const float ay = fmaf(g.w.x, m.y, -g.w.y * m.x);
    // Keep a rounding margin for cancellation in the two adjugate products.
    const float guard = 1.e-8f * (xx + yy);
    constexpr int X = 4, Y = 4;
    constexpr float dx=0.5f*(X-1), dy=0.5f*(Y-1);
    const float pad = dx * fabsf(ax) + dy * fabsf(ay);
    unsigned mask = 0u;
    #pragma unroll 2
    for (int p = 0; p < 8; ++p)
    {
        const float x = first_centre.x + (p % (16/X)) * float(X) - g.xy.x;
        const float y = first_centre.y + (p / (16/X)) * float(Y) - g.xy.y;
        const float x0 = fminf(fmaxf(0.f, x - dx), x + dx);
        const float y0 = fminf(fmaxf(0.f, y - dy), y + dy);
        const float xd = fminf(fmaxf(y0 * slope_x, x - dx), x + dx);
        const float yd = fminf(fmaxf(x0 * slope_y, y - dy), y + dy);
        const float best = fminf(diskDistance2(m, x0, yd), diskDistance2(m, xd, y0));
        // The largest absolute affine denominator occurs at a corner.
        const float den = fabsf(fmaf(ax, x, fmaf(ay, y, det))) + pad;
        const bool disk = best <= fmaf(r2 * den, den, guard * (x*x + y*y + 16.f));
        const bool floor = fmaf(x0, x0, y0 * y0) <= 0.5f * r2;
        mask |= (disk || floor) ? 1u << p : 0u;
    }
    return mask;
}

// Keep shared-memory loads aligned for every staged depth and colour.
struct alignas(16) Padded {
    float x,y,z,pad;
    __device__ __forceinline__ operator float3() const {return {x,y,z};}
};

struct GeometryPixel
{
    float3 rgb = {};
    float depth_sum = 0.f;
    float median = 0.f;
    float T = 1.f;

    // FP16 nearest-even rounds the exact halfway value to -8. Keep the
    // comparison inclusive, and defer rounding until the pixel contributes.
    __device__ __forceinline__ void blendMedian(const float2 pixel, const float4 centre, const float4 m,
        const float3 wz, const float3 color)
    {
        static_assert(kMinAlphaExponent==8);
        const float x = pixel.x-centre.x, y = pixel.y-centre.y;
        const float u = fmaf(m.w,x,-m.y*y), v = fmaf(m.x,y,-m.z*x);
        const float det = fmaf(-wz.y,v,fmaf(-wz.x,u,centre.w));
        // The low-pass path below wins unconditionally for a singular determinant.
        const float r = rcpApprox(det);
        const float a = u*r, b = v*r;
        const float rho = fmaf(a,a,b*b);
        const float floor = 2.f*fmaf(x,x,y*y);
        const bool lp = fabsf(det)<=1.e-12f || floor<rho;
        const float p = fmaf(kConicLog2Scale,lp ? floor : rho,centre.z);
        const float z = lp ? wz.z : wz.z*(centre.w*r);
        const bool use=p>=kMinAlphaLog2-1.f/256.f && z>kNearPlane && isfinite(z);
        const float alpha = use ? __low2float(h2exp2Approx(__half2half2(__float2half_rn(p)))) : 0.f;
        const float weight = T*alpha;
        if (T > 0.5f && use) median = z;
        rgb.x=fmaf(weight,color.x,rgb.x);
        rgb.y=fmaf(weight,color.y,rgb.y);
        rgb.z=fmaf(weight,color.z,rgb.z);
        T=fmaf(-T,alpha,T);
    }

    template<bool NeedExpected = true>
    __device__ __forceinline__ void blend(const float2 pixel, const float4 centre, const float4 matrix,
        const float3 wz, const float3 color)
    {
        const auto hit = diskSample(matrix, {wz.x, wz.y}, wz.z, centre.w,
            {pixel.x - centre.x, pixel.y - centre.y});
        if (!hit.valid)
            return;
        const __half power = __float2half_rn(fmaf(kConicLog2Scale, hit.rho, centre.z));
        if (__hlt(power, __float2half_rn(kMinAlphaLog2)))
            return;
        const float alpha = __low2float(h2exp2Approx(__half2half2(power)));
        const float weight = T * alpha;
        const float depth = hit.lowpass ? wz.z : wz.z * hit.relative_depth;
        // As in 2DGS, take the last contributing sample whose incoming T exceeds 0.5.
        if (T > 0.5f)
            median = depth;
        if constexpr (NeedExpected)
            depth_sum = fmaf(weight, depth, depth_sum);
        rgb.x = fmaf(weight, color.x, rgb.x);
        rgb.y = fmaf(weight, color.y, rgb.y);
        rgb.z = fmaf(weight, color.z, rgb.z);
        T = fmaf(-T, alpha, T);
    }

    __device__ __forceinline__ float3 color(const float* background) const
    {
        return {__saturatef(fmaf(T, background[0], rgb.x)), __saturatef(fmaf(T, background[1], rgb.y)),
            __saturatef(fmaf(T, background[2], rgb.z))};
    }

    __device__ __forceinline__ void store(float* out, const size_t plane, const float* background) const
    {
        static_assert(FORWARD::kGeometryChannels == 6);
        const float alpha = 1.f - T;
        const float3 c = color(background);
        out[0] = c.x;
        out[plane] = c.y;
        out[2 * plane] = c.z;
        out[3 * plane] = alpha > 0.f ? depth_sum / alpha : 0.f;
        out[4 * plane] = alpha;
        out[5 * plane] = median;
    }
};

// One block traverses a complete sorted tile. This keeps the T=0.5 crossing
// exact without a separate transmittance pass or any per-hit scratch buffers.
template<bool Mesh, bool Cull = false>
__global__ void __launch_bounds__(BLOCK_SIZE,(Cull ? 10 : 1)) renderGeometryCUDA(int W, int H, TileGrid tiles,
    const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
    const uint32_t* __restrict__ tile_order, const Mean2DConicOpacity* __restrict__ geometry,
    const RGBOpacity* __restrict__ appearance, const float* __restrict__ background, float* __restrict__ out,
    FORWARD::MeshOutput mesh)
{
    const uint32_t id = tile_order ? tile_order[blockIdx.x] : blockIdx.x;
    const auto tile = tileCamera<false>(id, tiles);
    const uint32_t rank = threadIdx.y * BLOCK_X + threadIdx.x;
    static_assert(BLOCK_X == 16 && BLOCK_Y == 8);
    constexpr int QX = 4, QY = 4;
    constexpr int Q = QX * QY, N = BLOCK_SIZE / Q;
    const uint32_t x = tile.tile_x * BLOCK_X + (Cull ? rank%QX + (rank/Q)%(16/QX)*QX : threadIdx.x);
    const uint32_t y = tile.tile_y * BLOCK_Y + (Cull ? (rank/QX)%QY + rank/(16*QY)*QY : threadIdx.y);
    const bool inside = x < W && y < H;
    const float2 pixel = {(float)x, (float)y};

    const uint2 range = ranges ? ranges[id] : uint2{};
    __shared__ float4 centres[BLOCK_SIZE], matrices[BLOCK_SIZE];
    using Entry = typename std::conditional<Cull, Padded, float3>::type;
    __shared__ Entry depths[BLOCK_SIZE], colors[BLOCK_SIZE];
    GeometryPixel state;
    __shared__ unsigned bits[N][4];
    static_assert(!Cull || Mesh);
    const float2 origin={float(tile.tile_x*16)+(QX-1)*.5f, float(tile.tile_y*8)+(QY-1)*.5f};
    bool done = !inside;
    for (uint32_t begin = range.x; begin < range.y; begin += BLOCK_SIZE)
    {
        // Only later batches must wait for consumers before reusing shared memory.
        if (begin != range.x && __syncthreads_and(done))
            break;
        const uint32_t count = min((uint32_t)BLOCK_SIZE, range.y - begin);
        unsigned q = 0;
        if (rank < count)
        {
            const uint32_t index = point_list[begin + rank];
            const auto g = geometry[index];
            const auto c = appearance[index];
            centres[rank] = {g.xy.x, g.xy.y, __high2float(c.bo), diskDet(g.M)};
            matrices[rank] = g.M;
            if constexpr (Cull) q = diskSubtiles(g, __high2float(c.bo), origin);
            depths[rank] = {g.w.x, g.w.y, g.z};
            colors[rank] = {__low2float(c.rg), __high2float(c.rg), __low2float(c.bo)};
        }
        // Inactive tail lanes submit zero. Each producer warp publishes one
        // 32-bit list for each 4x4 region. Each
        // half warp consumes one list, in the original depth order.
        if constexpr (Cull) {
            #pragma unroll
            for(unsigned p=0;p<N;++p) {
                const unsigned mask=__ballot_sync(0xffffffffu,q&(1u<<p));
                if(!(rank&31)) bits[p][rank>>5]=mask;
            }
        }
        __syncthreads();
        if constexpr (Cull) {
            for(unsigned i=0; !done && i<(count+31)/32; ++i) {
                // Consume low bits first to preserve the original depth ordering.
                for(unsigned mask=bits[rank/Q][i]; !done && mask;mask&=mask-1) {
                    unsigned j=i*32+__ffs(mask)-1;
                    state.blendMedian(pixel, centres[j], matrices[j], depths[j], colors[j]);
                    done = state.T < kStopTransmittance * kHalfColorInvScale;
                }
            }
        } else {
            #pragma unroll 4
            for (uint32_t j = 0; !done && j < count; ++j) {
                state.blend<!Mesh>(pixel, centres[j], matrices[j], depths[j], colors[j]);
                done = state.T < kStopTransmittance * kHalfColorInvScale;
            }
        }
    }
    if (!inside)
        return;
    const size_t p = (size_t)y * W + x;
    if constexpr (Mesh)
    {
        // Match pack_maps exactly: inclusive alpha, exclusive far plane,
        // and ties-to-even RGB, even on pixels with rejected depth.
        const float d = state.median;
        out[p] = 1.f - state.T >= mesh.alpha_min && d > 0.f && d < mesh.max_depth ? d : 0.f;
        const float3 c = state.color(background);
        reinterpret_cast<uchar3*>(mesh.colors)[p] = make_uchar3(__float2uint_rn(c.x * 255.f),
            __float2uint_rn(c.y * 255.f), __float2uint_rn(c.z * 255.f));
    }
    else
        state.store(out + p, (size_t)W * H, background);
}
}

void FORWARD::renderGeometry(int W, int H, const uint2* ranges, const uint32_t* point_list,
    const uint32_t* tile_order, const Mean2DConicOpacity* geometry, const RGBOpacity* appearance,
    const float* background, float* out, MeshOutput mesh, cudaStream_t stream, launch_graph::List* record, bool cull)
{
    const auto tiles = tileGrid(W, H);
    const auto kernel = cull ? renderGeometryCUDA<true, true>
        : mesh.colors ? renderGeometryCUDA<true> : renderGeometryCUDA<false>;
    launch_graph::launchOrRecord(stream, record, kernel, dim3(tiles.tiles_per_image.d),
        dim3(BLOCK_X, BLOCK_Y), 0u, W, H, tiles, ranges, point_list, tile_order, geometry, appearance,
        background, out, mesh);
}
