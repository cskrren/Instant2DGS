// Modified for Instant2DGS. See NOTICE for upstream attribution.
#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include <ATen/MemoryOverlap.h>
#include <cmath>
#include "tensors.h"

#include "rasterizer/rasterizer.h"

namespace instantgs {

struct RenderState {
  using Variant = FORWARD::Variant;
  ForwardSettings settings;
  GaussianParameters parameters;
  ForwardScratch scratch;
  int sh_degree;
  float depth_scale;
  Variant rgb_output;

  RenderState(GaussianParameters parameters, at::Tensor background, float compact_box_mult, int sh_degree,
                  double extent, bool fp16_image)
      : settings{std::move(background), compact_box_mult},
        parameters(std::move(parameters)), scratch(settings.background.options()),
        sh_degree(sh_degree), depth_scale(static_cast<float>(extent)),
        rgb_output(fp16_image ? Variant::kRenderFP16 : Variant::kRender) {}

  void setGaussians(GaussianParameters parameters, int sh_degree)
  {
    this->parameters = std::move(parameters);
    this->sh_degree = sh_degree;
  }

  at::Tensor renderImage(const Camera& viewpoint_camera, Variant variant, std::optional<at::Tensor> out)
  {
    const int image_height = viewpoint_camera.image_height, image_width = viewpoint_camera.image_width;
    const auto dtype = renderImageDtype(variant);
    const bool geometry = variant == Variant::kRenderGeometry;
    const std::array<int64_t, 3> shape{geometry ? FORWARD::kGeometryChannels : NUM_CHANNELS, image_height, image_width};
    if (out) {
      if (out->device() != parameters.xyz.device())
        throw py::value_error(c10::str("out device must be ", parameters.xyz.device(), ", got ", out->device()));
      if (out->scalar_type() != dtype)
        throw py::value_error(c10::str("out dtype must be ", dtype, ", got ", out->scalar_type()));
      if (!out->sizes().equals(shape))
        throw py::value_error(c10::str("out shape must be ", at::IntArrayRef(shape), ", got ", out->sizes()));
      if (!out->is_contiguous())
        throw py::value_error(c10::str("out must be contiguous, got strides ", out->strides()));
    } else {
      out = at::empty(shape, settings.background.options().dtype(dtype));
    }
    const auto forward = geometry ? renderForward<Variant::kRenderGeometry>
               : variant == Variant::kRenderFP16 ? renderForward<Variant::kRenderFP16>
               : renderForward<Variant::kRender>;
    return forward(settings.background, parameters, viewpoint_camera, sh_degree, settings.compact_box_mult,
                   scratch, *out, depth_scale, {}, nullptr);
  }

  void renderMesh(const Camera& camera, const at::Tensor& depth, const at::Tensor& colors,
                  float alpha_min, float max_depth, CudaRasterizer::MeshSubmission* submission)
  {
    const int h = camera.image_height, w = camera.image_width;
    const auto device = parameters.xyz.device();
    if (!depth.is_cuda() || depth.device() != device || depth.scalar_type() != at::kFloat ||
        !depth.sizes().equals({h, w}) || !depth.is_contiguous())
      throw py::value_error("depth must be contiguous float32 [H,W] on the model's CUDA device");
    if (colors.device() != device || colors.scalar_type() != at::kByte ||
        !colors.sizes().equals({h, w, 3}) || !colors.is_contiguous())
      throw py::value_error("colors must be contiguous uint8 [H,W,3] on the model's CUDA device");
    if (!(alpha_min >= 0.f && alpha_min <= 1.f && max_depth > 0.f && std::isfinite(max_depth)))
      throw py::value_error("Expected alpha_min in [0,1] and a positive finite max_depth");
    at::assert_no_overlap(depth, colors);
    renderForward<Variant::kRenderGeometry>(settings.background, parameters, camera, sh_degree,
        settings.compact_box_mult, scratch, depth, depth_scale, {colors.data_ptr<uint8_t>(), alpha_min, max_depth}, submission);
  }

  at::Tensor render(const Camera& viewpoint_camera, std::optional<at::Tensor> out)
  {
    return renderImage(viewpoint_camera, rgb_output, std::move(out));
  }

  py::list render_byte_images(const py::sequence& views)
  {
    py::list images(views.size());
    size_t index = 0;
    for (auto view : views)
      images[index++] = py::cast(renderImage(view.cast<const Camera&>(), Variant::kRender, std::nullopt));
    return images;
  }
};

void bindRenderState(py::module_& raster)
{
  raster.def("mesh_overflowed", &CudaRasterizer::Rasterizer::renderOverflowed, py::arg("slot"),
             "Retire a queued mesh draw and check whether the camera needs a retry.");
  py::class_<RenderState>(raster, "RenderState")
    .def("submit_mesh", [](RenderState& state, int lane, const Camera& camera, const at::Tensor& depth,
                           const at::Tensor& colors, float max_depth) {
      if (lane < 1 || lane > CudaRasterizer::kMeshLanes)
        throw py::value_error("Expected mesh lane 1..4");
      CudaRasterizer::MeshSubmission submission{lane};
      state.renderMesh(camera, depth, colors, 0.f, max_depth, &submission);
      return submission.slot;
    }, py::arg("lane"), py::arg("camera"), py::arg("depth"), py::arg("colors"), py::arg("max_depth"),
       "Queue one median-depth mesh view. Use a dedicated RenderState and CUDA stream per lane.")
    .def(py::init<GaussianParameters, at::Tensor, float, int, double, bool>(), py::arg("parameters"),
         py::arg("background"), py::arg("compact_box_mult"), py::arg("sh_degree"), py::arg("extent"),
         py::kw_only(), py::arg("fp16_image") = false)
    .def_property_readonly("image_dtype", [](const RenderState& raster) {
      return renderImageDtype(raster.rgb_output);
    })
    .def("set_gaussians", [](RenderState& raster, const py::object& gaussians) {
      raster.setGaussians(gaussians.attr("gaussian_parameters").cast<GaussianParameters>(),
                          gaussians.attr("active_sh_degree").cast<int>());
    }, py::arg("gaussians"))
    .def("render", &RenderState::render, py::arg("camera"), py::kw_only(), py::arg("out") = std::nullopt)
    .def("render_geometry", [](RenderState& raster, const Camera& camera, std::optional<at::Tensor> out) {
      return raster.renderImage(camera, FORWARD::Variant::kRenderGeometry, std::move(out));
    }, py::arg("camera"), py::kw_only(), py::arg("out") = std::nullopt,
       "Render float32 CUDA planes [R, G, B, expected Z, alpha, median Z]. Uncovered depths are zero.")
    .def("render_mesh", [](RenderState& state, const Camera& camera, const at::Tensor& depth,
                           const at::Tensor& colors, float alpha_min, float max_depth) {
      state.renderMesh(camera, depth, colors, alpha_min, max_depth, nullptr);
    }, py::arg("camera"), py::arg("depth"), py::arg("colors"),
         py::arg("alpha_min"), py::arg("max_depth"),
         "Rasterize median camera Z and byte RGB directly into the two mesh fusion buffers.")
    .def("render_byte_images", &RenderState::render_byte_images);
}

}
