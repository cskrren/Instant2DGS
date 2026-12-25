#pragma once

#include "rasterizer/projection.cuh"

// A local disk coordinate u maps to xy + M*u / (1 + dot(w,u)).
// R uses InstantGS's transposed quaternion convention. projectAxis returns
// the dot products with the two scaled tangent axes in its x/y components.
struct DiskProjection
{
	float4 M;  // row major
	float2 w;
};

__device__ __forceinline__ DiskProjection projectDisk(const float3 centre, const float inv_z,
	const ViewIntrinsics& intrinsics, const vec3 scale, const mat3& R, const float* view)
{
	const vec3 tangent_scale(scale.x, scale.y, 0.0f);
	const ProjectedCov jacobian = projectCov(centre, inv_z, intrinsics, tangent_scale, R, view);
	const vec3 dz = projectAxis(tangent_scale, R, vec3(view[2], view[6], view[10]));
	return {{jacobian.u0.x, jacobian.u0.y, jacobian.u1.x, jacobian.u1.y},
		{dz.x * inv_z, dz.y * inv_z}};
}

// Local covariance for the existing frequency/densification statistics. The
// rasterizer evaluates the disk homography at each pixel, not this covariance.
__device__ __forceinline__ float4 diskStatistics(const float4 M)
{
	return {M.x * M.x + M.y * M.y + 0.5f, M.x * M.z + M.y * M.w,
		M.z * M.z + M.w * M.w + 0.5f, 0.0f};
}

// Test the actual homogeneous disk against the four image half-spaces
// before constructing a symmetric tile ellipse. At the closest border b,
// x(u)-b has the sign of d + (M_x + d*w) dot u for any positive depth,
// where d = xy.x - b. If |d| > r|M_x + d*w| the entire disk is outside.
// This remains valid even when the support crosses the near or camera plane.
// Retain the independent low-pass footprint at the projected centre.
__device__ __forceinline__ bool diskOutsideFrame(const Mean2DConicOpacity& g, const float2 last_pixel)
{
	const float dx = g.xy.x - fminf(fmaxf(g.xy.x, 0.f), last_pixel.x);
	const float dy = g.xy.y - fminf(fmaxf(g.xy.y, 0.f), last_pixel.y);
	if (dx == 0.f && dy == 0.f)
		return false;
	const float opacity = __high2float(g.conic_c_opacity) * 1.01f;
	const float r2 = fmaxf(0.f, log2Approx(opacity * kInverseMinAlpha) / -kConicLog2Scale) * 1.005f;
	if (dx * dx + dy * dy <= 0.5f * r2)
		return false;
	const float ax = fmaf(dx, g.w.x, g.M.x), bx = fmaf(dx, g.w.y, g.M.y);
	const float ay = fmaf(dy, g.w.x, g.M.z), by = fmaf(dy, g.w.y, g.M.w);
	return dx * dx > r2 * (ax * ax + bx * bx) || dy * dy > r2 * (ay * ay + by * by);
}

// A visible point within radius r has 1 + dot(w,u) >= max(near/z, 1-r|w|).
// Inflate the tangent ellipse by this bound and add the screen filter variance.
// The union of both supports is then contained even at grazing angles. Evaluate
// in FP32 so thin anisotropic splats are not lost to FP16 conic rounding.
__device__ __forceinline__ float4 diskTileConic(const Mean2DConicOpacity& g)
{
	const float opacity = __high2float(g.conic_c_opacity) * 1.01f;
	const float radius2 = fmaxf(0.0f, log2Approx(opacity * kInverseMinAlpha) / -kConicLog2Scale);
	const float min_ratio = fmaxf(kNearPlane / g.z, 1.0f - sqrtApprox(radius2 * (g.w.x*g.w.x + g.w.y*g.w.y)));
	const float dilation = 1.002f / (min_ratio * min_ratio);
	const float4 M = g.M;
	const float xx = dilation * (M.x * M.x + M.y * M.y);
	const float xy = dilation * (M.x * M.z + M.y * M.w);
	const float yy = dilation * (M.z * M.z + M.w * M.w);
	// Bound the condition number in FP32 when the projected disk is nearly a line.
	const float filter = 0.501f + 1.0e-5f * (xx + yy);
	const float a = xx + filter, c = yy + filter;
	const float determinant = a * c - xy * xy;
	const float q = -kConicLog2Scale / determinant;
	return {q * c, -q * xy, q * a, opacity};
}
