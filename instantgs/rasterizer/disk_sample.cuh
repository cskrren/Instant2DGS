#pragma once

#include "rasterizer/projection.cuh"

// The screen offset d = M*uv/(1+w^T*uv). Apply adj(M) to both sides.
// h = adj(M)*d, det(M-d*w^T) = det(M)-w^T*h and uv = h / det.
// The same intersection, screen-space floor and depth gates are used by the VJP.
struct DiskSample
{
	float2 uv, d;
	float rho, inv_det, relative_depth;
	bool lowpass, valid;
};

__device__ __forceinline__ float diskDet(const float4 m)
{
	return fmaf(m.x, m.w, -m.y * m.z);
}

__device__ __forceinline__ DiskSample diskSample(const float4 m, const float2 w,
	const float z, const float det_m, const float2 d)
{
	const float u = fmaf(m.w, d.x, -m.y * d.y);
	const float v = fmaf(m.x, d.y, -m.z * d.x);
	const float det = fmaf(-w.y, v, fmaf(-w.x, u, det_m));
	const float floor_rho = 2.f * fmaf(d.x, d.x, d.y * d.y);
	const bool singular = fabsf(det) <= 1.e-12f;
	const float inv_det = singular ? 0.f : rcpApprox(det);
	const float2 uv = {u * inv_det, v * inv_det};
	const float rho = fmaf(uv.x, uv.x, uv.y * uv.y);
	const float relative_depth = det_m * inv_det;
	const bool lowpass = singular || floor_rho < rho;
	const float depth = lowpass ? z : z * relative_depth;
	return {uv, d, lowpass ? floor_rho : rho, inv_det, relative_depth, lowpass,
		isfinite(depth) && depth > kNearPlane && (lowpass || isfinite(rho))};
}

__device__ __forceinline__ DiskSample diskSample(const Mean2DConicOpacity& g, float2 d)
{
	return diskSample(g.M, g.w, g.z, diskDet(g.M), d);
}
