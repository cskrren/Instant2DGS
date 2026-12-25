// Modified for Instant2DGS. See NOTICE for upstream attribution.
#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"
#include "rasterizer/disk_projection.cuh"
#include "training/adam.cuh"

#include <algorithm>
#include <cuda_pipeline.h>
namespace cg = cooperative_groups;
REGISTER_PAIR_OVERFLOW_TU

__device__ __forceinline__ float length2D(const float x, const float y)
{
	return sqrtApprox(x * x + y * y);
}

namespace
{

__device__ __forceinline__ unsigned long long descendingBlockThreadRank()
{
	return (unsigned long long)(gridDim.x - 1u - blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ vec3 colorGradient(
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const uint32_t* clamped_bits, const int clamp_plane,
		const int idx)
{
	const float4 tail = reinterpret_cast<const float4*>(dL_dmean2D_conic_color + idx)[1];
	vec3 dL_dRGB(tail.y, tail.z, tail.w);
	const uint32_t* const clamp_word = clamped_bits + (idx >> 5);
	const uint32_t bit = 1u << (idx & 31);
	dL_dRGB.x *= (clamp_word[0] & bit) ? 0 : 1;
	dL_dRGB.y *= (clamp_word[clamp_plane] & bit) ? 0 : 1;
	dL_dRGB.z *= (clamp_word[2 * clamp_plane] & bit) ? 0 : 1;
	return dL_dRGB;
}

__device__ void computeColorFromSHPositionGradient(int idx, int deg, const vec3 pos,
	vec3 campos, const signed char* sh_rest, const vec3 dL_dRGB, vec3& direction_out,
	vec3& dL_dmean_accum)
{
	float inv_dir_len;
	const vec3 dir = viewDirection(pos - campos, inv_dir_len);

	ShRestReader sh(sh_rest, idx);

	direction_out = dir;

	vec3 dL_ddir(0.0f);
	const ShDirection d(dir);

	const auto add = [&](int k)
	{
		const vec3 derivative = shRestBasis<true>(k, d);
		const vec3 coefficient = sh[k];
		dL_ddir += derivative * dot(coefficient, dL_dRGB);
	};
	forEachRestCoefficient(deg, add);

	dL_dmean_accum += dnormvdv(dir, dL_ddir, inv_dir_len);
}

// Backpropagate the normalized disk homography. The pixel kernel supplies
// dL/d(xy) in NDC units and direct derivatives of M, w and camera depth.
__device__ __forceinline__ float3 computeDiskBackward(const float3 mean, const vec3 scale, const mat3& R,
	const ViewIntrinsics& intrinsics, const float* view, const Mean2DConicColorGrad& grad,
	const float2 grad2d, mat3& grad_scaled_rotation)
{
	const float3 centre = transformPoint4x3(mean, view);
	const float inv_z = rcpApprox(centre.z);
	const float2 ratios = perspectiveRatios(centre, inv_z);
	const float fx = intrinsics.focal_x, fy = intrinsics.focal_y;
	const DiskProjection disk = projectDisk(centre, inv_z, intrinsics, scale, R, view);
	const float4 d = grad.dM;
	const float2 dw = grad.dw;

	// For each scaled world tangent A, M_x = fx * (A_view.x / z - (X/z) * w).
	// First differentiate w.r.t. the view-space tangents, then rotate back.
	const vec3 gx(fx * inv_z * d.x, fx * inv_z * d.y, 0.f);
	const vec3 gy(fy * inv_z * d.z, fy * inv_z * d.w, 0.f);
	const vec3 gz = inv_z * vec3(dw.x, dw.y, 0.f) - ratios.x * gx - ratios.y * gy;
	#pragma unroll
	for (int k = 0; k < 3; ++k)
		grad_scaled_rotation[k] += view[4*k] * gx + view[4*k+1] * gy + view[4*k+2] * gz;

	// The camera-centre ratios enter both the centre projection and M.
	const float dX = inv_z * (grad2d.x * intrinsics.inv_tan_fovx - fx * (d.x * disk.w.x + d.y * disk.w.y));
	const float dY = inv_z * (grad2d.y * intrinsics.inv_tan_fovy - fy * (d.z * disk.w.x + d.w * disk.w.y));
	const float radial = d.x * disk.M.x + d.y * disk.M.y + d.z * disk.M.z + d.w * disk.M.w
		+ dw.x * disk.w.x + dw.y * disk.w.y;
	const float dZ = grad.dz - inv_z * radial - ratios.x * dX - ratios.y * dY;
	return transformVec4x3Transpose({dX, dY, dZ}, view);
}

struct GaussianActivations
{
	vec3 scale;
	vec4 rotation;
	float rotation_inv_norm;
	bool rotation_clamped;
};

__device__ __forceinline__ GaussianActivations activateGaussian(const vec3 scale_raw, const vec4 rotation_raw)
{
	const float norm_squared = rotationNormSquared(rotation_raw);
	const float inv_norm = rotationInverseNorm(norm_squared);
	// The third storage slot is padding. It must not influence the optimizer.
	const vec3 scale(expApprox(scale_raw.x), expApprox(scale_raw.y), 0.f);
	return {scale, rotation_raw * inv_norm, inv_norm, norm_squared < kRotationNormSquaredFloor};
}

__device__ __forceinline__ vec4 quaternionNormalizationBackward(const vec4 rotation, const float inv_norm,
	const vec4 grad_normalized, const bool clamped)
{
	const float g_dot_q = clamped ? 0.0f : dot(grad_normalized, rotation);
	return (grad_normalized - rotation * g_dot_q) * inv_norm;
}

__device__ __forceinline__ void scaleRotationGrad(const GaussianActivations& act, const mat3& R,
	const mat3& grad_scaled_rotation, vec3& grad_scale, vec4& grad_rotation)
{
	const mat3 Rt = transpose(R);
	const mat3 dL_dMt = transpose(grad_scaled_rotation);
	const mat3 dL_dRt(dL_dMt[0] * act.scale.x, dL_dMt[1] * act.scale.y, dL_dMt[2] * act.scale.z);
	grad_scale = vec3(dot(Rt[0], dL_dRt[0]), dot(Rt[1], dL_dRt[1]), dot(Rt[2], dL_dRt[2]));
	grad_rotation = quatToRotationBackward(act.rotation, dL_dRt);
	grad_rotation = quaternionNormalizationBackward(act.rotation, act.rotation_inv_norm, grad_rotation, act.rotation_clamped);
}

__device__ __forceinline__ float2 meanGrad2D(const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const size_t f)
{
	return dL_dmean2D_conic_color[f].dL_dmean2D;
}
__device__ __forceinline__ float2 absGrad2D(const float2* __restrict__ dL_dmean2D_abs, const size_t f)
{
	return dL_dmean2D_abs != nullptr ? dL_dmean2D_abs[f] : make_float2(0.f, 0.f);
}

__device__ __forceinline__ void addDensificationStats(DensificationStats& stats, const float2 grad,
	const float2 abs_grad)
{
	stats.xyz_gradient_accum += length2D(grad.x, grad.y);
	stats.xyz_gradient_accum_abs += length2D(abs_grad.x, abs_grad.y);
	++stats.denom;
}

struct CovarianceBackwardResult
{
	float3 mean_gradient;
	unsigned int update_mask;
	OpacityEntropy opacity_only;
};

template<int B>
__device__ __forceinline__ bool renderGradientIsZero(
	const float* __restrict__ projected_grads, const int P, const int idx, const unsigned int visible_views)
{
	if (projected_grads[projected_grads::opacityOffset(B, P) + idx] != 0.f)
		return false;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(visible_views, v))
			continue;
		const float4* const record = reinterpret_cast<const float4*>(projected_grads)
			+ projected_grads::kRecordVectors * ((size_t)v * (size_t)P + (size_t)idx);
		uint32_t bits = 0;
		#pragma unroll
		for (int i = 0; i < projected_grads::kRecordVectors; ++i)
		{
			const float4 g = record[i];
			bits |= __float_as_uint(g.x) | __float_as_uint(g.y) | __float_as_uint(g.z) | __float_as_uint(g.w);
		}
		if ((bits & 0x7fffffffu) != 0u)
			return false;
	}
	return true;
}

template<int B>
struct BatchIntrinsics
{
	ViewIntrinsics view[B];
};
}

template<int B>
__device__ __forceinline__ CovarianceBackwardResult computeDiskAndStep(const int idx, const int P,
	const unsigned int visible_views, const float3* __restrict__ means, const vec3* __restrict__ scales,
	const vec4* __restrict__ rotations, const BatchIntrinsics<B>& intrinsics, const float* __restrict__ viewmatrix,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const CameraImageIndicesFor<B>& image_indices, const AdamStep& step, float3& mean)
{
	__shared__ float scale_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	__shared__ float rotation_gradient_warp[kShBatchThreads / 32][warpScratchFloats(4)];
	const int lane = (int)(threadIdx.x & 31);
	const int warp = (int)(threadIdx.x >> 5);
	const bool valid = idx < P;
	const bool visible_any = visible_views != 0u;
	CovarianceBackwardResult result{};
	if (__any_sync(kFullMask, valid && (step.sparse == 0 || visible_any)))
		covAdamPrefetchWarpGaussians(step, idx - lane);
	vec3 scale_raw(0.0f);
	vec4 rotation_raw(0.0f);
	if (visible_any)
	{
		scale_raw = scales[idx];
		rotation_raw = loadRotation(rotations, idx);
		mean = means[idx];
	}
	const bool skip_main_update = visible_any && step.sparse != 0
		&& renderGradientIsZero<B>(reinterpret_cast<const float*>(dL_dmean2D_conic_color), P, idx, visible_views);
	mat3 R;
	GaussianActivations activations{};
	if (visible_any && !skip_main_update)
	{
		activations = activateGaussian(scale_raw, rotation_raw);
		R = quatToRotation(activations.rotation);
	}
	const unsigned int cov_views = skip_main_update ? 0u : visible_views;
	if (skip_main_update && step.entropy_weight != 0.0f)
	{
		const float raw = step.opacity_param[idx];
		result.opacity_only = opacityEntropy<B>(step, sigmoidApprox(raw), raw, visible_views);
	}

	static_assert(kRegisterViews == 2, "the register views below");
	const float2 grad2d_views[kRegisterViews] = {
		viewVisible(visible_views, 0) ? meanGrad2D(dL_dmean2D_conic_color, idx) : make_float2(0.f, 0.f),
		viewVisible(visible_views, 1) ? meanGrad2D(dL_dmean2D_conic_color, (size_t)P + idx) : make_float2(0.f, 0.f)};
	const auto grad2d = [&](const int v)
	{
		return v < kRegisterViews ? grad2d_views[v] : meanGrad2D(dL_dmean2D_conic_color, (size_t)P * (size_t)v + idx);
	};
	mat3 grad_scaled_rotation(0.0f);
	float3 mean_grad = {0.0f, 0.0f, 0.0f};
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(cov_views, v))
			continue;
		const float3 mean_grad_v = computeDiskBackward(mean, activations.scale, R, intrinsics.view[v],
			viewmatrix + 16u * (unsigned)image_indices.index[v],
			dL_dmean2D_conic_color[(size_t)P * (size_t)v + idx], grad2d(v), grad_scaled_rotation);
		mean_grad.x = v == 0 ? mean_grad_v.x : mean_grad.x + mean_grad_v.x;
		mean_grad.y = v == 0 ? mean_grad_v.y : mean_grad.y + mean_grad_v.y;
		mean_grad.z = v == 0 ? mean_grad_v.z : mean_grad.z + mean_grad_v.z;
	}
	if (step.densification_stats != nullptr && visible_any)
	{
		DensificationStats stats = step.densification_stats[idx];
		#pragma unroll
		for (int v = 0; v < B; ++v)
			if (viewVisible(visible_views, v))
				addDensificationStats(stats, grad2d(v), absGrad2D(dL_dmean2D_abs, (size_t)P * (size_t)v + idx));
		stats.ever_visible = 1;
		step.densification_stats[idx] = stats;
	}
	if (visible_any && !skip_main_update)
		result.mean_gradient = mean_grad;

	const bool update = valid && (step.sparse == 0 || visible_any) && !skip_main_update;
	vec3 grad_scale(0.f);
	vec4 grad_rotation(0.f);
	if (update && visible_any)
		scaleRotationGrad(activations, R, grad_scaled_rotation, grad_scale, grad_rotation);
	float* scale_warp = scale_gradient_warp[warp];
	float* rotation_warp = rotation_gradient_warp[warp];
	stageWarpGradient<3>(scale_warp, lane, {grad_scale.x, grad_scale.y, grad_scale.z});
	stageWarpGradient<4>(rotation_warp, lane, {grad_rotation.x, grad_rotation.y, grad_rotation.z, grad_rotation.w});
	const unsigned int update_mask = __ballot_sync(kFullMask, update);
	__syncwarp();
	mainAdamStepWarpGaussians<3, true>(step, step.scale_param, step.scale_moments, step.scale_exponents,
		idx, P, ScratchGradient{scale_warp}, update_mask, step.scale_step, kAdamStreamScale, 0.0f,
		step.ema_scaling);
	mainAdamStepWarpGaussians<4>(step, step.rotation_param, step.rotation_moments, step.rotation_exponents,
		idx, P, ScratchGradient{rotation_warp}, update_mask, step.rotation_step, kAdamStreamRotation, 0.0f);
	result.update_mask = update_mask;
	return result;
}

template<int B>
__device__ __forceinline__ void computeColorFromSHAndStep(const int idx, const int P, const unsigned int visible_views,
	const float3 mean, const CovarianceBackwardResult& covariance, const int degree,
	const signed char* __restrict__ sh_rest, const uint32_t* __restrict__ clamped_bits,
	const vec3* __restrict__ campos, const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const float* __restrict__ dL_dopacity, const CameraImageIndicesFor<B>& image_indices,
	const ShAdamState& sh_adam, const AdamStep& step)
{
	extern __shared__ float sh_batch_view_stage[];
	const bool visible_any = visible_views != 0u;
	const bool update_self = viewVisible(covariance.update_mask, threadIdx.x & 31);
	const unsigned int color_views = update_self ? visible_views : 0u;
	const bool warp_update_color = __any_sync(kFullMask, update_self);
	const vec3 pos(mean.x, mean.y, mean.z);
	vec3 xyz_accum(0.f);
	if (visible_any)
		xyz_accum = vec3(covariance.mean_gradient.x, covariance.mean_gradient.y, covariance.mean_gradient.z);
	constexpr int EARLY = B < 4 ? B : 4;
	vec3 color_gradient[EARLY];
	#pragma unroll
	for (int v = 0; v < EARLY; ++v)
		if (viewVisible(color_views, v))
			color_gradient[v] = colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v,
				clamped_bits + v * visibilityWords(P), B * visibilityWords(P), idx);
	const bool warp_visible = __any_sync(kFullMask, color_views != 0u);
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpGaussians(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
	{
		const int lane = (int)(threadIdx.x & 31);
		const int warp_first_gaussian = idx - lane;
		const void* line = nullptr;
		if (lane == 0) line = step.opacity_param + warp_first_gaussian;
		else if (lane == 1) line = step.opacity_moments + warp_first_gaussian;
		if (line != nullptr)
			prefetchL2(line);
	}
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpValues(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
		mainAdamPrefetchWarpGaussians(step, idx - (int)(threadIdx.x & 31));

	vec3 direction[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	vec3 gradient[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(color_views, v))
			continue;
		vec3 direction_v(0.f);
		const vec3 gradient_v = v < EARLY ? color_gradient[v]
			: colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v, clamped_bits + v * visibilityWords(P),
				B * visibilityWords(P), idx);
		if (degree > 0)
			computeColorFromSHPositionGradient(idx, degree, pos, campos[image_indices.index[v]], sh_rest,
				gradient_v, direction_v, xyz_accum);
		if (v < kRegisterViews)
		{
			direction[v] = direction_v;
			gradient[v] = gradient_v;
		}
		else
			shStoreBatchStage(sh_batch_view_stage, v - kRegisterViews, direction_v, gradient_v);
	}

	vec3 dc_gradient(0.f);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(color_views, v))
			continue;
		vec3 gradient_v;
		if (v < kRegisterViews)
			gradient_v = gradient[v];
		else
			gradient_v = stagedGradient(shBatchStageBase(sh_batch_view_stage, v - kRegisterViews));
		dc_gradient = B == 1 ? SH_C0 * gradient_v : dc_gradient + SH_C0 * gradient_v;
	}
	__shared__ float xyz_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	float* xyz_scratch = xyz_gradient_warp[threadIdx.x >> 5];
	stageWarpGradient<3>(xyz_scratch, (int)(threadIdx.x & 31), {xyz_accum.x, xyz_accum.y, xyz_accum.z});
	const unsigned int update_mask = covariance.update_mask;
	__syncwarp();
	const float dc_gradients[3] = {dc_gradient.x, dc_gradient.y, dc_gradient.z};
	dcAdamStepGaussian(step, idx, P, dc_gradients, update_self, update_mask);
	mainAdamStepWarpGaussians<3>(step, step.xyz_param, step.xyz_moments, step.xyz_exponents,
		idx, P, ScratchGradient{xyz_scratch}, update_mask, step.xyz_step, kAdamStreamXyz, 0.0f);

	float opacity_gradient = 0.0f;
	float opacity_entropy = 0.0f;
	bool opacity_step = update_self;
	if (covariance.opacity_only.applies)
	{
		opacity_step = true;
		opacity_entropy = covariance.opacity_only.gradient;
	}
	if (update_self)
	{
		const float raw = step.opacity_param[idx];
		const float sig = sigmoidApprox(raw);
		const float accumulated = visible_any ? dL_dopacity[idx] : 0.0f;
		opacity_gradient = accumulated * (1.0f - sig) * sig;
		if (step.entropy_weight != 0.0f)
			opacity_entropy = opacityEntropy<B>(step, sig, raw, visible_views).gradient;
	}
	mainAdamStepWarpGaussians<1>(step, step.opacity_param, step.opacity_moments, step.opacity_exponents, idx, P,
		RegisterGradient{opacity_gradient}, __ballot_sync(kFullMask, opacity_step), step.opacity_step,
		kAdamStreamOpacity, opacity_entropy, step.ema_opacity);

	shAdamStepGaussian<B>(sh_adam, idx, degree, direction, gradient, color_views, sh_batch_view_stage,
		step.sh_step, step.inv_bias_correction2_sqrt, step.adam_step);
}

template<int B>
__global__ void __launch_bounds__(kShBatchThreads) preprocessAndStepCUDA(const int P, const int degree,
	const float3* __restrict__ means, const unsigned int* __restrict__ visibility_filter_bits,
	const vec3* __restrict__ scales, const vec4* __restrict__ rotations, const BatchIntrinsics<B> intrinsics,
	const float* __restrict__ viewmatrix, const signed char* __restrict__ sh_rest,
	const uint32_t* __restrict__ clamped_bits, const vec3* __restrict__ campos,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const float* __restrict__ dL_dopacity, const CameraImageIndicesFor<B> image_indices,
	const __grid_constant__ ShAdamState sh_adam, const __grid_constant__ AdamStep step)
{
	if (pair_overflow::overflowed())
		return;
	static_assert(B >= 1 && B <= kMaxBatchViews, "one to kMaxBatchViews views");
	const int idx = (int)descendingBlockThreadRank();
	unsigned int visible_views = 0u;
	if constexpr (B == 1)
		visible_views = idx < P && gaussianVisible(visibility_filter_bits, idx);
	else if (idx < P)
	{
		#pragma unroll
		for (int v = 0; v < B; ++v)
			visible_views |= (unsigned int)gaussianVisible(visibility_filter_bits + v * visibilityWords(P), idx) << v;
	}
	float3 mean = {0.0f, 0.0f, 0.0f};
	const auto covariance = computeDiskAndStep<B>(idx, P, visible_views, means, scales,
		rotations, intrinsics, viewmatrix, dL_dmean2D_conic_color, dL_dmean2D_abs, image_indices, step, mean);
	computeColorFromSHAndStep<B>(idx, P, visible_views, mean, covariance, degree, sh_rest, clamped_bits,
		campos, dL_dmean2D_conic_color, dL_dopacity, image_indices, sh_adam, step);
}

void BACKWARD::preprocessAndStep(int B, int P, int degree, const float3* means,
	const unsigned int* visibility_filter_bits, const vec3* scales, const vec4* rotations, int width, int height,
	const float* tan_fovx, const float* tan_fovy, const float* viewmatrix, const signed char* sh_rest,
	const uint32_t* clamped_bits, const vec3* campos, const Mean2DConicColorGrad* dL_dmean2D_conic_color,
	const float2* dL_dmean2D_abs, const float* dL_dopacity, const CameraImageIndices& image_indices,
	const ShAdamState& sh, const AdamStep& step, cudaStream_t stream, launch_graph::List* record)
{
	dispatchBatch<1>(B, [&](auto b) {
		constexpr int batch = decltype(b)::value;
		BatchIntrinsics<batch> intrinsics;
		for (int v = 0; v < batch; ++v)
			intrinsics.view[v] = viewIntrinsics(width, height, tan_fovx[v], tan_fovy[v]);
		launch_graph::launchOrRecord(stream, record, preprocessAndStepCUDA<batch>, dim3(blocksFor(P, kShBatchThreads)),
			dim3(kShBatchThreads), shBatchStageBytes(batch),
			P, degree, means, visibility_filter_bits, scales, rotations,
			intrinsics, viewmatrix, sh_rest, clamped_bits, campos, dL_dmean2D_conic_color, dL_dmean2D_abs,
			dL_dopacity, CameraImageIndicesFor<batch>(image_indices), sh, step);
	});
}

void BACKWARD::loadStepKernels(int B)
{
	dispatchBatch<1>(B, [](auto b) { loadKernels("backward kernel load", preprocessAndStepCUDA<decltype(b)::value>); });
}
