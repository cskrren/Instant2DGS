# Instant2DGS

Train oriented 2D Gaussian disks from posed photographs. Render new views, export an editable surfel PLY, or reconstruct a colored triangle mesh on CUDA.

[Quick start](#quick-start) · [Results](#results) · [Evaluation protocol](benchmarks/README.md) · [Mesh settings](#mesh-settings) · [Tests](#tests)

Instant2DGS is an independent adaptation of [InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) using the disk representation from [2D Gaussian Splatting](https://surfsplatting.github.io/). Each scene is optimized separately. The fast training loop uses photometric supervision. The original 2DGS distortion and normal losses are absent from this loop, which matters for geometric accuracy.

## Results

[All matched views](benchmarks/results/README.md) · [Reproduction commands](benchmarks/README.md) · [Original 2DGS revision](https://github.com/hbb1/2d-gaussian-splatting/tree/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678)

**Default improves PSNR on eight of nine Mip-NeRF 360 scenes.** Quality improves PSNR on all nine, using more disks. Original 2DGS produces substantially more accurate surfaces on DTU.

These are measurements from our own runs. Each scene has equal weight. Training times cover the optimization loop on shared NVIDIA L20D GPUs. Load varied across runs, so the times are unsuitable for a fixed speedup claim. See [timing boundaries](benchmarks/README.md#timing). The main comparisons cover Mip-NeRF 360 and DTU. The supplementary Truck and Train results cover RGB only. We did not evaluate Tanks and Temples F1 or NeRF Synthetic.

### Mip-NeRF 360 · novel views

All nine scenes, 246 held-out images. Ground truth was pixel-identical across the three exports. We used the same PSNR (dB), SSIM and LPIPS-VGG scorer for each method.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Train (s) ↓ | Disks |
|---|---:|---:|---:|---:|---:|
| Original 2DGS · 30k | 26.83 | 0.7968 | 0.2520 | 2,853.10 | 2.01M |
| Instant2DGS Default · 1k | 27.22 | 0.8098 | 0.2286 | **2.89** | 1.37M |
| Instant2DGS Quality · 1.6k | **28.19** | **0.8280** | **0.1998** | 11.94 | 3.35M |

[Scene scores](benchmarks/results/mip360.csv) · [Every test view](benchmarks/results/per_view.csv) · [Training times and disk counts](benchmarks/results/mip360_training.csv)

<details>
<summary>PSNR by scene · click a scene to see the matched view</summary>

| Scene | Original 2DGS | Default | Quality |
|---|---:|---:|---:|
| [Bicycle](assets/bicycle.webp) | 24.73 | 24.86 | 25.70 |
| [Flowers](assets/flowers.webp) | 21.09 | 21.75 | 22.44 |
| [Garden](assets/garden.webp) | 26.68 | 26.96 | 27.95 |
| [Stump](assets/stump.webp) | 26.17 | 26.81 | 27.24 |
| [Treehill](assets/treehill.webp) | 22.37 | 23.25 | 23.49 |
| [Room](assets/room.webp) | 30.79 | 31.10 | 32.41 |
| [Counter](assets/counter.webp) | 28.08 | 28.49 | 29.63 |
| [Kitchen](assets/kitchen.webp) | 30.31 | 30.86 | 32.17 |
| [Bonsai](assets/bonsai.webp) | 31.27 | 30.89 | 32.70 |

</details>

**Bicycle** · Ground truth | Original 2DGS | Default | Quality

[![Bicycle, full frames above the matching center crops](assets/bicycle.webp)](assets/bicycle.webp)

**Bonsai** · Ground truth | Original 2DGS | Default | Quality

[![Bonsai, full frames above the matching center crops](assets/bonsai.webp)](assets/bonsai.webp)

Both sheets show the first held-out view above a 512 × 256 center crop at native resolution. Bonsai is the exception for Default, which trails the original by 0.38 dB. Click a sheet for the full-size comparison.

### CUDA mesh time

With the Default checkpoints and [preset B](#mesh-settings), rendering all training views, fusing the TSDF and generating triangles took **54.09 ms** on average when GPUs were idle at launch. The same computation averaged **124.35 ms** in the shared run. Each value is the mean of nine per-scene medians. We exclude data loading, setup, packing, final host transfer and writing. These timings use the general-purpose grid and measure speed only.

[Idle at launch · 24 repeats](benchmarks/results/mesh_idle.csv) · [Shared · 12 repeats](benchmarks/results/mesh.csv) · [All 324 runs](benchmarks/results/mesh_runs.csv)

### DTU · surface reconstruction

**All 15 DTU scans**. Distances are in millimeters. Lower is better. Accuracy measures mesh-to-scan distance and completeness measures scan-to-mesh distance. Chamfer averages both. We applied the original 2DGS mask culling and DTU evaluator to each reconstruction.

| Method | Accuracy ↓ | Completeness ↓ | Chamfer ↓ |
|---|---:|---:|---:|
| Original 2DGS · 30k + Open3D | 0.699 | 0.812 | 0.756 |
| Instant2DGS · 1k + Open3D | 2.017 | 1.712 | 1.865 |
| Instant2DGS · 1k + CUDA | 1.939 | 1.726 | 1.833 |

[Per-scan distances](benchmarks/results/dtu.csv) · [Training and mesh times](benchmarks/results/dtu_timings.csv) · [CUDA repeats](benchmarks/results/dtu_runs.csv) · [DTU settings](benchmarks/README.md#dtu)

The two Instant2DGS extractors use the **same median depth maps** and a voxel size of 0.004 in normalized coordinates. Switching from Open3D to CUDA lowered mean Chamfer by 0.032 mm. The CUDA result remains 1.077 mm above original 2DGS. The choice of extractor alone explains little of that gap. The training budget, supervision and renderer also differ.

The mean training loop took 1,322.72 s for original 2DGS and 1.14 s for Default. CUDA extraction averaged 22.28 ms across scan medians with the DTU-specific 512³ grid and masks.

<details>
<summary>Chamfer by scan · click a scan to see its mesh</summary>

| Scan | 2DGS + Open3D | Instant2DGS + Open3D | Instant2DGS + CUDA |
|---|---:|---:|---:|
| [24](assets/scan24.webp) | 0.509 | 1.762 | 1.705 |
| [37](assets/scan37.webp) | 0.800 | 2.388 | 2.361 |
| [40](assets/scan40.webp) | 0.363 | 1.904 | 1.881 |
| [55](assets/scan55.webp) | 0.434 | 1.572 | 1.535 |
| [63](assets/scan63.webp) | 0.917 | 2.489 | 2.433 |
| [65](assets/scan65.webp) | 0.857 | 2.002 | 2.000 |
| [69](assets/scan69.webp) | 0.820 | 1.620 | 1.592 |
| [83](assets/scan83.webp) | 1.276 | 1.619 | 1.561 |
| [97](assets/scan97.webp) | 1.203 | 2.005 | 1.966 |
| [105](assets/scan105.webp) | 0.648 | 1.542 | 1.529 |
| [106](assets/scan106.webp) | 0.669 | 1.524 | 1.475 |
| [110](assets/scan110.webp) | 1.268 | 2.899 | 2.891 |
| [114](assets/scan114.webp) | 0.432 | 1.763 | 1.755 |
| [118](assets/scan118.webp) | 0.661 | 1.481 | 1.443 |
| [122](assets/scan122.webp) | 0.479 | 1.404 | 1.362 |

</details>

**Scan 24** · Original 2DGS + Open3D | Instant2DGS + Open3D | Instant2DGS + CUDA

[![The two fast reconstructions lose parts of the roof on Scan 24](assets/scan24.webp)](assets/scan24.webp)

**Scan 105** · Original 2DGS + Open3D | Instant2DGS + Open3D | Instant2DGS + CUDA

[![Scan 105 shows rougher facial and body surfaces in both fast reconstructions](assets/scan105.webp)](assets/scan105.webp)

Each image shows the scored triangles from camera 23 with identical lighting and no smoothing. Both fast reconstructions lose roof surfaces on Scan 24 and show rougher facial detail on Scan 105.

### Tanks and Temples · supplementary RGB

PSNR (dB) on 70 held-out cameras from the Truck and Train subset distributed with 3DGS. This separate test uses the RGB split. The six-scene 2DGS geometry benchmark needs aligned scan data and trajectories that were unavailable here.

| Scene | Original 2DGS | Default | Quality |
|---|---:|---:|---:|
| [Truck](assets/truck.webp) | 25.11 | 25.05 | 26.12 |
| [Train](assets/train.webp) | 21.19 | 21.47 | 22.83 |

[PSNR, SSIM and LPIPS](benchmarks/results/tnt_rgb.csv) · [Every test view](benchmarks/results/tnt_per_view.csv) · [Training times](benchmarks/results/tnt_training.csv) · [RGB protocol](benchmarks/README.md#supplementary-truck-and-train)

**Truck** · Ground truth | Original 2DGS | Default | Quality

[![Truck, first held-out frame and the corresponding center crop](assets/truck.webp)](assets/truck.webp)

## Quick start

Use x86-64 Linux, an NVIDIA GPU with compute capability 8.0 or newer, and a driver compatible with CUDA 12.9. Keep this environment separate from InstantGS because the native module names overlap. Run scripts **from the repository root** with one visible GPU per process.

```bash
git clone https://github.com/cskrren/Instant2DGS.git
cd Instant2DGS
conda env create -f environment.yml
conda activate instant2dgs
export CUDA_VISIBLE_DEVICES=0
python setup.py build_ext --inplace
```

The default build is headless. It requires CUDA with nvcc, a compatible C++17 compiler, PyTorch, Ninja, NumPy, Pillow, libjpeg-turbo and libdeflate. Set `MAX_JOBS=4` on hosts with limited build memory. The mesh kernels compile into `~/.cache/instant2dgs` on first use. Set `INSTANTGS_MESH_CACHE` to relocate them.

The decoder uses `/dev/shm`. Allow at least `3 × width × height × image count` bytes per active scene at the decoded resolution. Increase the shared memory allocation when running inside a container.

### Train, render and extract

Use an undistorted COLMAP scene with `sparse/0/{cameras,images,points3D}.bin` and a flat image folder. Supported camera models are `PINHOLE` and `SIMPLE_PINHOLE`. The example uses [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) Bonsai.

```bash
python train.py -s data/mipnerf360/bonsai -i images_2 -m output/bonsai \
  --eval --iterations 1000 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/bonsai
python mesh_2d.py -m output/bonsai -o output/bonsai/mesh.ply --warmup 3 --repeat 12
```

- `--eval` holds out every eighth view. Omit it to fit all cameras for reconstruction, then use `python render.py -m output/bonsai --render_train --skip_test` to inspect training views. Use `-i images` for a regular COLMAP scene.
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
python tests/check_results.py           # verify released metrics and previews
bash tests/run.sh                       # CPU geometry, derivatives, PLY and options
bash tests/run.sh output/bonsai         # also CUDA fusion, tile pairs and queued mesh output
```

The optional Vulkan viewer uses the same disk rasterizer. In a clean environment install GLFW, Vulkan headers and loader, and glslang, then run `INSTANT2DGS_VIEWER=1 python -m pip install --no-build-isolation .` and `instantgs-viewer -m output/bonsai`. A graphical session is required.

## Acknowledgments and license

Please cite [InstantGS](https://arxiv.org/abs/2612.29510) and [2D Gaussian Splatting for Geometrically Accurate Radiance Fields](https://arxiv.org/abs/2403.17888). See [CITATION.cff](CITATION.cff), [LICENSE](LICENSE) and [NOTICE](NOTICE). This repository contains no datasets or pretrained checkpoints. External evaluation tools, datasets and optional dependencies retain their own terms.
