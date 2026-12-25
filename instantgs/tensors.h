// Modified for Instant2DGS. See NOTICE for upstream attribution.
#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include "common/formats.h"

namespace CudaRasterizer { struct MeshSubmission; }

namespace instantgs {
struct GaussianParameters;
constexpr at::ScalarType renderImageDtype(FORWARD::Variant variant)
{
	if (variant == FORWARD::Variant::kRenderGeometry)
		return at::kFloat;
	return variant == FORWARD::Variant::kRenderFP16 ? at::kHalf : at::kByte;
}

struct Camera;
struct ForwardScratch;

using RenderForward = at::Tensor(const at::Tensor& background, const GaussianParameters& parameters,
	const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const at::Tensor& out, float depth_scale, FORWARD::MeshOutput mesh,
	CudaRasterizer::MeshSubmission* submission);

template <FORWARD::Variant VARIANT>
RenderForward renderForward;
}

void ReserveStateBufferCUDA(at::Tensor& buffer, const int64_t n, const char* field);
int64_t StateBufferBytesCUDA();
