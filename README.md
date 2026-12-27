# Instant2DGS v1.0

<p align="center"><strong>Mean training time · DTU 15</strong><br>Original 2DGS: <strong>1,322.72 s</strong> &nbsp; vs &nbsp; Instant2DGS v1.0: <strong>1.103 s</strong></p>

**From calibrated images to a triangle mesh in 1.135 s** of mean algorithm time on 15 DTU scans, using one shared NVIDIA L20D per scene. Mean Chamfer distance: **0.5889 mm**, down **22.1%** from our original 2DGS reproduction.

[Watch the comparison · 33.5 s](assets/v1/Instant2DGS.mp4) · [Quick start](#quick-start) · [DTU results](#dtu-results) · [Seven matched views](benchmarks/results/v1/README.md) · [Reproduction](benchmarks/README.md) · [Licenses](#licenses-and-citation)

[![Original 2DGS on the left and Instant2DGS v1.0 on the right, shown along the same camera path](assets/v1/teaser.webp)](assets/v1/Instant2DGS.mp4)

*Matched camera orbits of the scored meshes. The video includes seven scans and synchronized detail crops. Top center: training time per scan, original 2DGS on the left and v1.0 on the right. Playback speed is for inspection.*

Instant2DGS initializes 2D Gaussian disks with [InstantGS](https://github.com/jonggul2/InstantGS), refines geometry with [GGGS](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids) and fuses continuous median depths into a CUDA TSDF. All three stages share GPU tensors.

**What's new.** The Sprint V7 four-optimization configuration (`v7f`) is now the default in `./sprint`. It queues large Gaussians separately, skips unused densification statistics, directly indexes image patches and rejects invalid NCC work early, and fuses Adam with the next activation. Earlier work belongs to the **[v0.x series](CHANGELOG.md)**: Sprint V4–V7 correspond to v0.4–v0.7. [Historical tables](benchmarks/results/README.md) retain the original experiment IDs.

## DTU results

We used the [original 2DGS evaluation scripts](https://github.com/hbb1/2d-gaussian-splatting/tree/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/eval_dtu) with [DTU reference scans](https://roboimagedata.compute.dtu.dk/?page_id=36). Each scan counts equally. Distances are in millimeters; lower is better.

| Method | Mesh → scan ↓ | Scan → mesh ↓ | Chamfer ↓ |
| --- | ---: | ---: | ---: |
| [Original 2DGS](benchmarks/results/dtu.csv) · 30,000 steps | 0.6992 | 0.8122 | 0.7557 |
| Instant2DGS v0.7 · previous default | 0.5828 | 0.6038 | 0.5933 |
| **Instant2DGS v1.0** | **0.5795** | **0.5983** | **0.5889** |

v1.0 reduced error on **14 of 15 scans** relative to original 2DGS. Scan 40 was the exception.

<details>
<summary>Chamfer by scan · Δ = v1.0 minus original 2DGS</summary>

| Scan | Original 2DGS | v1.0 | Δ (mm) |
| --- | ---: | ---: | ---: |
| [24](assets/v1/scan24.webp) | 0.5086 | 0.4328 | -0.0758 |
| 37 | 0.7996 | 0.6696 | -0.1300 |
| [40](assets/v1/scan40.webp) | 0.3634 | 0.4322 | +0.0688 |
| 55 | 0.4344 | 0.3524 | -0.0820 |
| 63 | 0.9171 | 0.7993 | -0.1179 |
| [65](assets/v1/scan65.webp) | 0.8568 | 0.5945 | -0.2623 |
| 69 | 0.8199 | 0.5066 | -0.3132 |
| [83](assets/v1/scan83.webp) | 1.2756 | 1.0954 | -0.1801 |
| [97](assets/v1/scan97.webp) | 1.2026 | 1.1184 | -0.0842 |
| [105](assets/v1/scan105.webp) | 0.6480 | 0.5566 | -0.0914 |
| 106 | 0.6693 | 0.4734 | -0.1959 |
| [110](assets/v1/scan110.webp) | 1.2679 | 0.6842 | -0.5837 |
| 114 | 0.4322 | 0.3142 | -0.1180 |
| 118 | 0.6610 | 0.3966 | -0.2644 |
| 122 | 0.4789 | 0.4070 | -0.0719 |

</details>

### Matched views

[![Scan 65: photograph, original 2DGS and Instant2DGS with a crop of the eye socket](assets/v1/scan65.webp)](assets/v1/scan65.webp)

**Scan 65** · The orbital rim is smoother in v1.0. The two reconstructions still differ from the photograph inside the eye socket.

[![Scan 40: photograph and two reconstructions of the lintel and doorway](assets/v1/scan40.webp)](assets/v1/scan40.webp)

**Scan 40** · Original 2DGS preserves a straighter edge at the opening and scores 0.3634 mm versus 0.4322 mm. [Inspect all seven scans](benchmarks/results/v1/README.md) with identical cameras, lighting and crops.

### Timing

| Stage | v0.7 | v1.0 |
| --- | ---: | ---: |
| 2D initialization · 640 schedule | 622.96 ms | 622.96 ms |
| GGGS · 800 updates | 554.90 ms | 480.47 ms |
| Geometry copy | 1.32 ms | 1.24 ms |
| Render, mask, fuse and extract | 30.65 ms | 30.55 ms |
| **Algorithm total** | **1.210 s** | **1.135 s** |

v1.0 was faster on all 15 scans, cutting refinement time by **13.41%** and total time by **6.15%**. The mean saving was 74.40 ms (95% paired bootstrap interval: 67.59–81.65 ms). The small Chamfer change versus v0.7 was inconclusive: −0.00440 mm, interval [−0.01412, +0.00431] mm. [Training times](benchmarks/results/v1/training.csv) exclude mesh extraction for both methods. The original 30,000-step runs and v1.0 runs had different shared GPU loads; the observed times do not establish a fixed speedup.

These are shared L20D measurements at 98–100% initial utilization. Each scan reused one initialization across variants on the same GPU. We excluded data loading, setup, graph capture, warmup, saving and evaluation. [Protocol, raw rounds and per-scan results](benchmarks/results/v1/README.md#measurement-protocol).

## Quick start

Use x86-64 Linux, one visible NVIDIA GPU (compute capability 8.0 or newer), a CUDA 12.9 toolchain and a compatible driver. The build reads a pinned external GGGS checkout, generates modified kernels in a scratch directory and tests them before installation. The GGGS stage has [non-commercial research and evaluation terms](refinement/LICENSE.md).

```bash
git clone https://github.com/cskrren/Instant2DGS.git
cd Instant2DGS
git checkout v1.0
git clone https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids.git refinement/official
git -C refinement/official checkout 23b418c2f0f19b30b251acad6fe13445dae968c7

conda env create -f environment.yml
conda activate instant2dgs
python -m pip install -r benchmarks/requirements.txt
export CUDA_VISIBLE_DEVICES=0
python setup.py build_ext --inplace
bash refinement/build.sh
```

Place the [preprocessed DTU data](https://huggingface.co/datasets/Y1ue/DTU/tree/b55d5bdb570f6780183afd33b89366c8faaeb500/DTU) under `data/DTU`, or export `DTU` to point at its parent directory containing `scan24/`, `scan37/`, etc. Use the original RGBA PNGs, COLMAP files, cameras and masks. See [input layout and scoring](benchmarks/README.md#data) for exact paths. For containers, allocate enough `/dev/shm` for decoded RGB images.

```bash
./sprint scan24 --check-data
./sprint scan24
```

The second command runs the full reconstruction and assigns a fresh tag. If both reference data and the 2DGS evaluator are present it also scores the result. Set `EVAL=1` to require scoring or `EVAL=0` to skip it. Specify your own unused tag with `./sprint scan24 demo`. For that example, outputs under `output/sprint/` include

| File | Contents |
| --- | --- |
| `meshes/scan24/demo800_half.ply` | Colored CUDA mesh before evaluation filtering |
| `fits/scan24/demo/point_cloud/iteration_800/point_cloud.ply` | Refined GGGS model |
| `fits/scan24/demo/disks/point_cloud/iteration_640/point_cloud.ply` | Refined geometry exported to two-scale disks |
| `fits/scan24/demo/live.json` | Stage timings, kernel settings and mesh counts |
| `scores/demo800_half/scan24/results.json` | Directional distances and Chamfer when scored |

Use `SPRINT_OUT` to relocate outputs. Each run uses fresh paths to prevent overwrites.

### Controls

```bash
# Run the v0.7 default without the four v1.0 optimizations
GG_LEGACY=1 ./sprint scan24

# Keep the faster sort and mesh path, use the earlier backward kernel
GG_FROZEN=0 GG_AUTO_SORT=1 ./sprint scan24

# Time the pipeline without writing weights or meshes
NO_SAVE=1 REPS=3 MESH_REPS=16 MESH_WARMUP=2 ./sprint scan65

# Bound the number of concurrent rendering streams
GG_LANES=3 ./sprint scan105

# Check the published results with the Python standard library
python tests/check_results.py
```

The v1.0 path requires fixed-count, direct, untied refinement with frozen appearance. Diagnostics, tracing and incompatible switches such as `GG_FROZEN=0` use the earlier kernels. The per-run `speed.jsonl` records `splits=zbothx2`, `indexed_ncc=true` and `fused_adam=true` for v1.0. See [benchmark commands](benchmarks/README.md).

## Licenses and citation

The InstantGS-derived core uses the [Apache 2.0 license](LICENSE). The GGGS integration under `refinement/` and the generated GGGS code use the [Gaussian-Splatting License](refinement/LICENSE.md), which limits use to non-commercial research and evaluation. See [NOTICE](NOTICE) for attribution. External datasets and evaluation tools retain their respective terms.

Please cite [InstantGS](https://github.com/jonggul2/InstantGS), [2D Gaussian Splatting](https://surfsplatting.github.io/) and [Grounding Gaussian Splatting Geometry with Stochastic Solids](https://baowenz.github.io/geometry_grounded_gaussian_splatting/). See [CITATION.cff](CITATION.cff).
