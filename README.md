# Instant2DGS

Train oriented 2D Gaussian disks from posed photographs. Render new views, export an editable surfel PLY, or reconstruct a colored triangle mesh on CUDA.

[Quick start](#quick-start) · [Results](#results) · [Evaluation protocol](benchmarks/README.md) · [Mesh settings](#mesh-settings) · [Tests](#tests)

Instant2DGS is an independent adaptation of [InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) using the disk representation from [2D Gaussian Splatting](https://surfsplatting.github.io/). Each scene is optimized separately. The fast training loop uses photometric supervision. The original 2DGS distortion and normal losses are absent from this loop, which matters for geometric accuracy.

## Results

### DTU geometry

**Scan24** · Original 2DGS + Open3D | Instant2DGS + Open3D | Instant2DGS + CUDA

[![Identical camera and lighting on Scan24. The fast reconstructions have holes on the roof and rougher walls.](assets/scan24.webp)](assets/scan24.webp)

The same RGB-D maps feed both Instant2DGS extractors. On Scan24, the roof loses detail with either extractor. The 30,000-step original retains much more of the roof surface.

| Scan | Original 2DGS · 30k | Instant2DGS · 1k · Open3D | Instant2DGS · 1k · CUDA |
|---|---:|---:|---:|
| 24 | 0.509 | 1.762 | 1.705 |
| 65 | 0.857 | 2.002 | 2.000 |

Measured Chamfer distance in millimeters, lower is better. These are per-scene reproductions. See [the protocol](benchmarks/README.md#dtu) for camera normalization, masking, voxel size, extraction and the external 2DGS evaluator.

## Quick start

Use Linux, an NVIDIA GPU with compute capability 8.0 or newer, and a driver compatible with CUDA 12.9. Keep this environment separate from InstantGS because the native module names overlap. Run scripts **from the repository root** with one visible GPU per process.

```bash
git clone https://github.com/cskrren/Instant2DGS.git
cd Instant2DGS
conda env create -f environment.yml
conda activate instant2dgs
export CUDA_VISIBLE_DEVICES=0
python setup.py build_ext --inplace
```

The default build is headless. It requires CUDA with nvcc, a compatible C++17 compiler, PyTorch, Ninja, NumPy, Pillow, libjpeg-turbo and libdeflate. Set `MAX_JOBS=4` on hosts with limited build memory. The mesh kernels compile into `~/.cache/instant2dgs` on first use. Set `INSTANTGS_MESH_CACHE` to relocate them.

### Train, render and extract

Use an undistorted COLMAP scene with `sparse/0/{cameras,images,points3D}.bin` and an image folder. The example uses [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) Bonsai.

```bash
python train.py -s data/mipnerf360/bonsai -i images_2 -m output/bonsai \
  --eval --iterations 1000 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/bonsai
python mesh_2d.py -m output/bonsai -o output/bonsai/mesh.ply --warmup 3 --repeat 12
```

- `--eval` holds out every eighth view. Omit it to fit all cameras for reconstruction. Use `-i images` for a regular COLMAP scene.
- `render.py` saves PNGs under `test/ours_1000/` and writes `results.json`. LPIPS needs network access for the first download or a populated PyTorch cache. Pass `--skip_metrics` for offline rendering.
- Add `--mesh` to training to extract directly from GPU memory. The standalone command needs the original image headers and camera metadata. Use a new output filename each time.
- The compact checkpoint stores two tangent scales and quantized spherical harmonics. Expand it for tools expecting a standard degree-3 2DGS float PLY with the command below.

```bash
python export_2dgs.py output/bonsai/point_cloud/iteration_1000/point_cloud.ply \
  output/bonsai/surfels.ply
```

### Mesh settings

| Preset | Grid | TSDF truncation in voxels |
|---|---:|---:|
| A | 384³ | 5 |
| **B · default** | **768³** | **8** |
| C | 1024³ | 5 |
| D | 1024³ | 40/3 |

Use `--preset`, `--resolution`, `--trunc-voxels` and `--depth median|expected` to override the defaults. Training uses `--mesh_preset`, `--mesh_resolution`, `--mesh_trunc_voxels` and `--mesh_depth`. Use `--center X Y Z --extent L --max-depth Z` for explicit scene bounds. `--views 0` keeps all training cameras. All selected cameras must have equal resolution.

The median path renders RGB and camera Z directly in the 4×4 subtile blending kernel. Three streams overlap independent views while preserving each pixel's depth order. For each pixel, the last contributing disk with incoming transmittance above 0.5 supplies depth. CUDA marks visible blocks, bounds work with per-view depth ranges, fuses TSDF and extracts a Surface Nets mesh. Grid storage still scales cubically. Surfaces can be open or disconnected, especially in weakly observed regions.

- Use `--lanes 0` for synchronous rendering or `--patch 16` / `--patch 32` to select the depth range tile size.
- Use `--backend dense` to check the accelerated block selection or `--backend open3d` for CPU fusion with Open3D installed.
- The JSON beside the mesh reports `medians.algorithm_s` for rendering through GPU triangle generation. Model loading, setup, packing, final host transfer and saving are separate. `elapsed_s` includes warmups and repeats.
- Optional [geometry refinement](geometry_2d.py) and `--renderer reference` require the [external surfel rasterizer](https://github.com/hbb1/diff-surfel-rasterization/tree/e0ed0207b3e0669960cfad70852200a4a5847f61). Neither is used for the fast training results.

## Tests

```bash
bash tests/run.sh                       # CPU geometry, derivatives, PLY and options
bash tests/run.sh output/bonsai         # also CUDA fusion, tile pairs and queued mesh output
```

The optional Vulkan viewer uses the same disk rasterizer. In a clean environment install GLFW, Vulkan headers and loader, and glslang, then run `INSTANT2DGS_VIEWER=1 python -m pip install --no-build-isolation .` and `instantgs-viewer -m output/bonsai`. A graphical session is required.

## Acknowledgments and license

Please cite [InstantGS](https://arxiv.org/abs/2612.29510) and [2D Gaussian Splatting for Geometrically Accurate Radiance Fields](https://arxiv.org/abs/2403.17888). See [CITATION.cff](CITATION.cff), [LICENSE](LICENSE) and [NOTICE](NOTICE). This repository contains no datasets or pretrained checkpoints. External evaluation tools, datasets and optional dependencies retain their own terms.
