// Modified for Instant2DGS. See NOTICE for upstream attribution.
#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/disk_sample.cuh"
#include "training/adam.cuh"

#include <algorithm>
#include <cstddef>

namespace cg = cooperative_groups;
REGISTER_PAIR_OVERFLOW_TU

static __device__ uint32_t g_render_background_words[NUM_CHANNELS];

namespace
{
struct BucketSlot
{
	Mean2DConicOpacity geometry;
};

// Every lane owns one pixel in each 8x4 quadrant. For h = adj(M)*d,
// a valid disk sample satisfies |h|^2 <= r^2 (det(M) - w.h)^2. Bound
// both sides over the entire quadrant once while staging the bucket.
static_assert(BLOCK_X == 16 && BLOCK_Y == 8);
__device__ __forceinline__ float diskDistance2(float4 m, float x, float y)
{
	const float u = fmaf(m.w, x, -m.y * y);
	const float v = fmaf(m.x, y, -m.z * x);
	return fmaf(u, u, v * v);
}

__device__ __forceinline__ unsigned diskQuadrants(const Mean2DConicOpacity& g,
	float exponent, float2 first_centre)
{
	const float4 m = g.M;
	const float xx = fmaf(m.x, m.x, m.y * m.y);
	const float yy = fmaf(m.z, m.z, m.w * m.w);
	const float xy = fmaf(m.x, m.z, m.y * m.w);
	const float det = diskDet(m);
	if (!(fabsf(det) > 1.e-5f * (xx + yy + 1.e-4f)))
		return 15u;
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
	const float pad = 3.5f * fabsf(ax) + 1.5f * fabsf(ay);
	unsigned mask = 0u;
	#pragma unroll
	for (int p = 0; p < 4; ++p)
	{
		const float x = first_centre.x + (p & 1) * 8.f - g.xy.x;
		const float y = first_centre.y + (p >> 1) * 4.f - g.xy.y;
		const float x0 = fminf(fmaxf(0.f, x - 3.5f), x + 3.5f);
		const float y0 = fminf(fmaxf(0.f, y - 1.5f), y + 1.5f);
		const float xd = fminf(fmaxf(y0 * slope_x, x - 3.5f), x + 3.5f);
		const float yd = fminf(fmaxf(x0 * slope_y, y - 1.5f), y + 1.5f);
		const float best = fminf(diskDistance2(m, x0, yd), diskDistance2(m, xd, y0));
		// The largest absolute affine denominator occurs at a corner.
		const float den = fabsf(fmaf(ax, x, fmaf(ay, y, det))) + pad;
		const bool disk = best <= fmaf(r2 * den, den, guard * (x*x + y*y + 16.f));
		const bool floor = fmaf(x0, x0, y0 * y0) <= 0.5f * r2;
		mask |= (disk || floor) ? 1u << p : 0u;
	}
	return mask;
}

// The reverse pass starts at the end of a bucket. Each pixel holds the
// transmittance there and the dot product of suffix colour with dL/dpixel.
struct PixelState
{
	uint32_t last;
	float T, suffix;
	float3 gradient;
};

__device__ __forceinline__ float halfAt(const uint32_t word, const uint32_t row)
{
	return __half2float(__ushort_as_half((unsigned short)(word >> (row * 16u))));
}

template<bool BACKGROUND>
__device__ __forceinline__ PixelState loadPixelState(
	uint32_t x, uint32_t y, uint32_t cam, uint32_t W, uint32_t H, uint32_t local,
	uint32_t bucket, uint32_t begin, uint32_t span, const uint32_t* __restrict__ n_contrib,
	const uint2* __restrict__ sampled_T_ar, const __half2* __restrict__ out_color,
	const uint32_t* __restrict__ dL_dpixels_px2)
{
	PixelState px{};
	if (x >= W || y >= H)
		return px;
	const uint32_t pairs = W * pixel2Rows(H);
	const uint32_t row = y & 1u;
	const uint32_t pair = (y >> 1) * W + x;
	const uint32_t word = n_contrib[2u * (cam * pairs + pair) + row];
	px.last = word & kContributorMask;
	if (px.last <= begin)
		return px;
	const bool behind = px.last > begin + span;
	__half T;
	__half prefix[NUM_CHANNELS];
	if (behind)
		unpackBucketState(sampled_T_ar[bucketStateIndex(bucket * BLOCK_SIZE + local)], T, prefix);
	else
		T = __ushort_as_half((unsigned short)(word >> kContributorBits));
	px.T = __half2float(T);
	const float inv_T = rcpApprox(fmaxf(px.T, 1.e-12f));
	float d[NUM_CHANNELS];
	#pragma unroll
	for (uint32_t ch = 0; ch < NUM_CHANNELS; ++ch)
	{
		const uint32_t addr = (cam * NUM_CHANNELS + ch) * pairs + pair;
		d[ch] = halfAt(dL_dpixels_px2[addr], row);
		float color = 0.0f;
		if (behind)
		{
			const __half2 image = out_color[addr];
			const float final_color = row ? __high2float(image) : __low2float(image);
			color = (final_color * kHalfColorScale - __half2float(prefix[ch])) * inv_T;
		}
		else if constexpr (BACKGROUND)
			color = halfAt(g_render_background_words[ch], 0);
		px.suffix = fmaf(color, d[ch], px.suffix);
	}
	px.gradient = {d[0], d[1], d[2]};
	return px;
}

// Split the live channel list in half at each exchange. This takes
// 6+3+2+1+1 shuffles for 12 channels and 7+4+2+1+1 for 14 channels.
// Odd splits leave one unused lane per group of four or eight outputs.
template<int Bit, int Count>
__device__ __forceinline__ float reduceChannels(float (&v)[16], unsigned int lane)
{
	constexpr int next = (Count + 1) / 2;
	const bool high = (lane & Bit) != 0;
	#pragma unroll
	for (int i = 0; i < next; ++i)
	{
		const float keep = high && i + next < Count ? v[i + next] : v[i];
		const float send = high || i + next >= Count ? v[i] : v[i + next];
		v[i] = keep + __shfl_xor_sync(kFullMask, send, Bit);
	}
	if constexpr (Bit > 1)
		return reduceChannels<Bit / 2, next>(v, lane);
	else
		return v[0] + __shfl_xor_sync(kFullMask, v[0], 16);
}

template<bool ABS_GRAD>
__device__ __forceinline__ uint32_t outputChannel(uint32_t lane)
{
	constexpr uint32_t group = ABS_GRAD ? 8u : 4u;
	return lane % group == group - 1u ? 16u : lane - lane / group;
}

enum Channel
{
	MeanX, MeanY, M00, M01, M10, M11, W0, W1, Red, Green, Blue, Opacity, AbsX, AbsY, MaxT, Hit
};

// Solve A q = d with A = M - d w^T, d = pixel - centre.  For log alpha
// the cotangent of q is -q. With t = A^-T q the VJP is
//   g_M = t q^T,   g_w = -(t.d) q,   g_centre = (1 + w.q) t.
// The low-pass branch depends only on the projected centre.
template<bool ABS_GRAD>
__device__ __forceinline__ void diskVjp(const Mean2DConicOpacity& g, const DiskSample& s,
	float dlog_alpha, float (&sum)[16])
{
	// Zero tangent coordinates on the low-pass branch. This also handles
	// arbitrarily large off-disk UV without multiplying infinity by zero.
	const float u = s.lowpass ? 0.f : s.uv.x;
	const float v = s.lowpass ? 0.f : s.uv.y;
	// The rank-one correction to adj(M)^T q is perpendicular to d.
	// Also t.d = q^T A^-1 d = rho, already available from the sample.
	const float cross = fmaf(g.w.x, v, -g.w.y * u);
	const float common = s.inv_det * dlog_alpha;
	const float tx = fmaf(s.d.y, cross, fmaf(g.M.w, u, -g.M.z * v)) * common;
	const float ty = fmaf(-s.d.x, cross, fmaf(g.M.x, v, -g.M.y * u)) * common;
	const float tw = -s.rho * dlog_alpha;
	sum[M00] += tx * u;
	sum[M01] += tx * v;
	sum[M10] += ty * u;
	sum[M11] += ty * v;
	sum[W0] += tw * u;
	sum[W1] += tw * v;
	const float gx = s.lowpass ? (2.f * dlog_alpha) * s.d.x : tx * s.relative_depth;
	const float gy = s.lowpass ? (2.f * dlog_alpha) * s.d.y : ty * s.relative_depth;
	sum[MeanX] += gx;
	sum[MeanY] += gy;
	if constexpr (ABS_GRAD)
	{
		sum[AbsX] += fabsf(gx);
		sum[AbsY] += fabsf(gy);
	}
}

template<bool ABS_GRAD, bool STATISTICS>
__device__ __forceinline__ void blendDisk(PixelState& px, const uint32_t ordinal,
	const BucketSlot& slot, const float2 pixel, const float3 color, float exponent,
	float transmittance_gate, float (&sum)[16])
{
	if (px.last <= ordinal)
		return;
	const Mean2DConicOpacity& g = slot.geometry;
	const auto sample = diskSample(g, make_float2(pixel.x - g.xy.x, pixel.y - g.xy.y));
	// The FP16 midpoint between -8 and the next lower value rounds to
	// -8 (ties to even). Compare before packing, then use the forward exp2.
	static_assert(kMinAlphaLog2 == -8.f);
	const float power = fmaf(kConicLog2Scale, sample.rho, exponent);
	if (!(sample.valid && power >= kMinAlphaLog2 - 1.f / 256.f))
		return;
	const float alpha = __low2float(h2exp2Approx(__half2half2(__float2half_rn(power))));
	// Forward clamps opacity to 255/256, so the reciprocal is always finite.
	px.T = fminf(kHalfColorScale, px.T * rcpApprox(1.f - alpha));
	const float weight = alpha * px.T;
	const float delta = fmaf(color.x, px.gradient.x,
		fmaf(color.y, px.gradient.y, fmaf(color.z, px.gradient.z, -px.suffix)));
	px.suffix = fmaf(alpha, delta, px.suffix);
	const float dlog_alpha = weight * delta;
	sum[Red] += weight * px.gradient.x;
	sum[Green] += weight * px.gradient.y;
	sum[Blue] += weight * px.gradient.z;
	sum[Opacity] += dlog_alpha;
	if constexpr (STATISTICS)
		sum[MaxT] += px.T > transmittance_gate;
	sum[Hit] = 1.f;
	diskVjp<ABS_GRAD>(g, sample, dlog_alpha, sum);
}
}

template <RenderVariant VARIANT, bool CAMERA_BATCH>
__global__ void __launch_bounds__(32 * kBucketWarpsPerBlock)
renderCUDA(const BACKWARD::BucketQueue queue, const uint2* __restrict__ ranges, const uint32_t* __restrict__ point_list,
	int W, int H, const TileGrid tiles, const uint32_t* __restrict__ per_tile_bucket_offset,
	const uint32_t* __restrict__ bucket_to_tile, const uint2* __restrict__ sampled_T_ar,
	const Mean2DConicOpacity* __restrict__ means2D_conic_opacity, const RGBOpacity* __restrict__ rgb_opacity,
	const uint32_t* __restrict__ n_contrib, const uint32_t* __restrict__ max_contrib,
	const __half2* __restrict__ out_color, const uint32_t* __restrict__ dL_dpixels_px2,
	Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, float2* __restrict__ dL_dmean2D_abs,
	float* __restrict__ dL_dopacity, float* __restrict__ cov2D_depth, const int gaussians_per_camera,
	const uint32_t maxT_gate, const float pair_inv_scale)
{
	constexpr RenderVariant BASE = withoutBackground(VARIANT);
	constexpr bool ABS_GRAD = BASE != RenderVariant::kPlain, STATISTICS = BASE == RenderVariant::kStatistics;
	constexpr bool BACKGROUND = BASE != VARIANT;
	constexpr uint32_t PIXELS = BLOCK_SIZE / 32;
	static_assert(PIXELS * 32 == BLOCK_SIZE, "one warp per bucket");
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t bucket_shift = queue.image_plan->y;
	const uint32_t span = 1u << bucket_shift;
	const uint32_t total = min(*queue.total, queue.cap);
	const uint32_t order_base = *queue.order_base;
	const float gate = halfAt(maxT_gate, 0);
	// Preselect the target so all active channels share one atomic instruction.
	using Grad = Mean2DConicColorGrad;
	constexpr uint32_t channels = ABS_GRAD ? 14u : 12u;
	const uint32_t channel = outputChannel<ABS_GRAD>(lane);
	const uint32_t offset = channel <= MeanY ? offsetof(Grad, dL_dmean2D) + (channel - MeanX) * sizeof(float)
		: channel <= M11 ? offsetof(Grad, dM) + (channel - M00) * sizeof(float)
		: channel <= W1 ? offsetof(Grad, dw) + (channel - W0) * sizeof(float)
		: channel <= Blue ? offsetof(Grad, dL_dcolors) + (channel - Red) * sizeof(float) : 0u;
	char* base = reinterpret_cast<char*>(dL_dmean2D_conic_color) + offset;
	uint32_t stride = sizeof(Grad);
	if (channel == Opacity)
	{
		base = reinterpret_cast<char*>(dL_dopacity);
		stride = sizeof(float);
	}
	if constexpr (ABS_GRAD)
	{
		if (channel == AbsX || channel == AbsY)
		{
			base = reinterpret_cast<char*>(dL_dmean2D_abs) + (channel - AbsX) * sizeof(float);
			stride = sizeof(float2);
		}
	}
	const float units = channel == MeanX || channel == AbsX ? 0.5f * W
		: channel == MeanY || channel == AbsY ? 0.5f * H : 1.0f;
	const float grad_scale = pair_inv_scale * kHalfColorInvScale * units;
	// Store four contiguous vector planes to avoid the bank conflicts of
	// scattering 64-byte records. Every read in the inner loop is a broadcast.
	extern __shared__ __align__(16) unsigned char bucket_smem[];
	auto* const info = reinterpret_cast<float4*>(bucket_smem) + (threadIdx.x >> 5) * 4 * span;
	auto* const matrix = info + span;
	auto* const depth = matrix + span;
	auto* const appearance = depth + span;

	// Keep the native bucket queue and split-tile checkpoints. A warp now
	// processes a whole bucket because every intersection has its own Jacobian.
	for (;;)
	{
		__syncwarp();
		const uint32_t claimed = lane == 0 ? atomicAdd(queue.work_counter, 1u) : 0u;
		const uint32_t work = __shfl_sync(kFullMask, claimed, 0);
		if (work >= total)
			return;
		const uint32_t bucket = work < order_base ? work : queue.order[work - order_base];
		const uint32_t tile_id = bucket_to_tile[bucket];
		if (tile_id == kDeadBucket)
			continue;
		const TileCamera tile = tileCamera<CAMERA_BATCH>(tile_id, tiles);
		const uint2 range = ranges[tile_id];
		const uint32_t begin = (bucket - firstBucket(per_tile_bucket_offset, tile_id)) * span;
		const uint32_t end = min(begin + span, min(range.y - range.x, max_contrib[tile_id]));
		if (begin >= end)
			continue;
		const uint32_t tile_x = tile.tile_x * BLOCK_X, tile_y = tile.tile_y * BLOCK_Y;
		const float2 first_centre = make_float2(tile_x + 3.5f, tile_y + 1.5f);
		for (uint32_t k = lane; k < end - begin; k += 32u)
		{
			const uint32_t gid = point_list[range.x + end - 1u - k];
			const Mean2DConicOpacity g = means2D_conic_opacity[gid];
			const RGBOpacity rgb = rgb_opacity[gid];
			const float exponent = __high2float(rgb.bo);
			const unsigned mask = diskQuadrants(g, exponent, first_centre);
			info[k] = {g.xy.x, g.xy.y, __uint_as_float(gid), __uint_as_float(mask)};
			matrix[k] = g.M;
			depth[k] = {g.w.x, g.w.y, g.z, exp2Approx(-exponent)};
			appearance[k] = {__low2float(rgb.rg), __high2float(rgb.rg), __low2float(rgb.bo), exponent};
		}

		// Consecutive lanes own vertical pixel pairs, matching the packed images.
		const uint32_t lx = (lane >> 1) & 7u, ly = (lane & 1u) + 2u * (lane >> 4);
		const uint32_t x = tile_x + lx, y = tile_y + ly;
		PixelState states[PIXELS];
		#pragma unroll
		for (uint32_t p = 0; p < PIXELS; ++p)
		{
			const uint32_t dx = (p & 1u) * 8u, dy = (p >> 1) * 4u;
			const uint32_t local = (ly + dy) * BLOCK_X + lx + dx;
			states[p] = loadPixelState<BACKGROUND>(x + dx, y + dy, tile.cam, W, H,
				local, bucket, begin, span, n_contrib, sampled_T_ar, out_color, dL_dpixels_px2);
		}
		const uint32_t camera_offset = channel == Opacity ? tile.cam * gaussians_per_camera : 0u;
		__syncwarp();
		for (uint32_t k = 0; k < end - begin; ++k)
		{
			const float4 meta = info[k];
			const uint32_t mask = __float_as_uint(meta.w);
			if (mask == 0u)
				continue;
			const float4 wz = depth[k], rgb = appearance[k];
			BucketSlot slot{};
			slot.geometry.xy = {meta.x, meta.y};
			slot.geometry.M = matrix[k];
			slot.geometry.w = {wz.x, wz.y};
			slot.geometry.z = wz.z;
			const float3 color = {rgb.x, rgb.y, rgb.z};
			float sum[16] = {};
			#pragma unroll
			for (uint32_t p = 0; p < PIXELS; ++p)
			{
				if ((mask & (1u << p)) == 0u)
					continue;
				const float2 pixel = make_float2((float)(x + (p & 1u) * 8u), (float)(y + (p >> 1) * 4u));
				blendDisk<ABS_GRAD, STATISTICS>(states[p], end - 1u - k, slot, pixel, color, rgb.w, gate, sum);
			}
			if (!__any_sync(kFullMask, sum[Hit] != 0.f))
				continue;

			const uint32_t gid = __float_as_uint(meta.z);
			const float value = reduceChannels<8, channels>(sum, lane);
			if constexpr (STATISTICS)
			{
				const bool visible = __any_sync(kFullMask, sum[MaxT] != 0.f);
				if (visible && lane == 15u)
					atomicExch(cov2D_depth + (size_t)gid * kCov2DDepthFloats + kCov2DMaxTHit, 1.f);
			}
			if (channel < channels && value != 0.f)
			{
				const float grad = value * grad_scale * (channel == Opacity ? wz.w : 1.f);
				auto* const address = base + (size_t)(gid - camera_offset) * stride;
				atomicAdd(reinterpret_cast<float*>(address), grad);
			}
		}
	}
}

__device__ __forceinline__ void resetEntropyCounts(int* __restrict__ entropy_reset, const bool first_thread)
{
	if (entropy_reset != nullptr && first_thread)
	{
		#pragma unroll
		for (int k = 0; k < kMaxBatchViews; ++k)
			entropy_reset[k] = 0;
	}
}

__device__ __forceinline__ void zeroProjectedGradView(
	const unsigned long long splat, float* __restrict__ projected_grads, float2* __restrict__ dL_dmean2D_abs)
{
	const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
	float4* const record = reinterpret_cast<float4*>(projected_grads) + projected_grads::kRecordVectors * splat;
	#pragma unroll
	for (int i = 0; i < projected_grads::kRecordVectors; ++i)
		record[i] = zero4;
	if (dL_dmean2D_abs != nullptr)
		dL_dmean2D_abs[splat] = make_float2(0.f, 0.f);
}

constexpr int kProjectedGradZeroThreads = 32;
static_assert(kProjectedGradZeroThreads == 32, "projected gradient clearing uses one warp per block");
template<int B>
__global__ void __launch_bounds__(kProjectedGradZeroThreads) zeroVisibleProjectedGradsCUDA(
	int P, const unsigned int* __restrict__ visibility_filter_bits, float* __restrict__ projected_grads,
	float2* __restrict__ dL_dmean2D_abs, int* __restrict__ entropy_counts, int* __restrict__ entropy_reset)
{
	if (pair_overflow::overflowed())
		return;
	const int idx = (int)cg::this_grid().thread_rank();
	resetEntropyCounts(entropy_reset, idx == 0);
	const int words = visibilityWords(P);
	static_assert(B <= kProjectedGradZeroThreads, "camera counts fit one warp");
	bool visible_any = false;
	#pragma unroll
	for (int cam = 0; cam < B; ++cam)
	{
		const unsigned int word = __ldg(visibility_filter_bits + cam * words + (idx >> 5));
		if (entropy_counts != nullptr && (int)threadIdx.x == cam && word != 0u)
			atomicAdd(entropy_counts + cam, __popc(word));
		if (((word >> (idx & 31)) & 1u) != 0u)
		{
			zeroProjectedGradView((unsigned long long)cam * P + idx, projected_grads, dL_dmean2D_abs);
			visible_any = true;
		}
	}
	if (visible_any)
		projected_grads[projected_grads::opacityOffset(B, P) + idx] = 0.f;
}

__global__ void __launch_bounds__(kMaxBatchViews) computeEntropyReciprocalsCUDA(
	const int* __restrict__ counts, float* __restrict__ reciprocals)
{
	if (pair_overflow::overflowed())
		return;
	const int view = (int)threadIdx.x;
	const int count = counts[view];
	reciprocals[view] = count > 0 ? rcpApprox(float(count)) : 0.0f;
}

cudaError_t BACKWARD::uploadRenderBackground(const uint32_t (&words)[NUM_CHANNELS])
{
	return cudaMemcpyToSymbol(g_render_background_words, words, sizeof(words));
}

void CudaRasterizer::clearProjectedGrads(int B, int P, const unsigned int* visibility_filter_bits, float* projected_grads,
	float2* dL_dmean2D_abs, int* entropy_counts, int* entropy_reset, float* entropy_reciprocals,
	cudaStream_t stream, launch_graph::List* record)
{
	dispatchBatch<1>(B, [&](auto b) {
		constexpr int NB = decltype(b)::value;
		launch_graph::launchOrRecord(stream, record, zeroVisibleProjectedGradsCUDA<NB>, dim3(visibilityWords(P)),
			dim3(kProjectedGradZeroThreads), 0u,
			P, visibility_filter_bits, projected_grads, dL_dmean2D_abs, entropy_counts, entropy_reset);
	});
	if (entropy_counts != nullptr)
		launch_graph::launchOrRecord(stream, record, computeEntropyReciprocalsCUDA, dim3(1), dim3(B), 0u,
			entropy_counts, entropy_reciprocals);
}

static size_t bucketSmemBytes(int shift)
{
	return (size_t)kBucketWarpsPerBlock * ((4 * sizeof(float4)) << shift);
}
template <bool CAMERA_BATCH>
static decltype(&renderCUDA<RenderVariant::kPlain, CAMERA_BATCH>) renderKernel(const RenderVariant variant)
{
	switch (variant)
	{
	case RenderVariant::kStatistics: return renderCUDA<RenderVariant::kStatistics, CAMERA_BATCH>;
	case RenderVariant::kAbsMean: return renderCUDA<RenderVariant::kAbsMean, CAMERA_BATCH>;
	case RenderVariant::kPlainBackground: return renderCUDA<RenderVariant::kPlainBackground, CAMERA_BATCH>;
	case RenderVariant::kAbsMeanBackground: return renderCUDA<RenderVariant::kAbsMeanBackground, CAMERA_BATCH>;
	case RenderVariant::kStatisticsBackground: return renderCUDA<RenderVariant::kStatisticsBackground, CAMERA_BATCH>;
	case RenderVariant::kPlain: break;
	}
	return renderCUDA<RenderVariant::kPlain, CAMERA_BATCH>;
}
cudaError_t BACKWARD::queryBucketOccupancy(int B, RenderVariant variant, int shift, int& per_sm)
{
	const auto kernel = B > 1 ? renderKernel<true>(variant) : renderKernel<false>(variant);
	return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 32 * kBucketWarpsPerBlock, bucketSmemBytes(shift));
}

void BACKWARD::render(int B, const uint2* ranges, const uint32_t* point_list,
	int W, int H, const BucketQueue& buckets, int max_shift, int gaussians_per_camera,
	const uint32_t* per_tile_bucket_offset, const uint32_t* bucket_to_tile, const uint2* sampled_T_ar,
	const Mean2DConicOpacity* means2D_conic_opacity, const RGBOpacity* rgb_opacity, const uint32_t* n_contrib,
	const uint32_t* max_contrib, const __half2* out_color, const uint32_t* dL_dpixels_px2,
	Mean2DConicColorGrad* dL_dmean2D_conic_color, float2* dL_dmean2D_abs, float* dL_dopacity, float* cov2D_depth,
	const RenderVariant variant, int resident_blocks, uint32_t freq_transmittance_gate,
	cudaStream_t stream, launch_graph::List* record)
{
	const unsigned int cap_blocks = blocksFor(buckets.cap, kBucketWarpsPerBlock);
	const size_t slot_bytes = bucketSmemBytes(max_shift);

	const auto kernel = B > 1 ? renderKernel<true>(variant) : renderKernel<false>(variant);
	launch_graph::launchOrRecord(stream, record, kernel, dim3(std::min(cap_blocks, (unsigned int)resident_blocks)),
		dim3(32 * kBucketWarpsPerBlock), (unsigned int)slot_bytes,
		buckets, ranges, point_list, W, H, tileGrid(W, H), per_tile_bucket_offset, bucket_to_tile, sampled_T_ar,
		means2D_conic_opacity, rgb_opacity, n_contrib, max_contrib, out_color, dL_dpixels_px2,
		dL_dmean2D_conic_color, dL_dmean2D_abs, dL_dopacity, cov2D_depth, gaussians_per_camera,
		freq_transmittance_gate, 1.0f / pixelGradientScale(H * W));
}

void BACKWARD::loadTrainingKernels(int B, RenderVariant launched_variant)
{
	constexpr const char* kLoad = "backward kernel load";
	loadKernels(kLoad, B > 1 ? renderKernel<true>(launched_variant) : renderKernel<false>(launched_variant));
	dispatchBatch<1>(B, [](auto b) {
		constexpr int batch = decltype(b)::value;
		loadKernels(kLoad, zeroVisibleProjectedGradsCUDA<batch>);
	});
	loadStepKernels(B);
}

void CudaRasterizer::prewarmEntropy()
{
	loadKernels("entropy kernel load", computeEntropyReciprocalsCUDA);
}
