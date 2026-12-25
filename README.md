# Instant2DGS · Sprint

Reconstruct a triangle mesh from calibrated DTU images on one GPU. Sprint initializes 2D Gaussian disks with [InstantGS](https://github.com/jonggul2/InstantGS), refines their geometry with [GGGS](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids), then fuses continuous median depth maps into a CUDA TSDF. The three stages share GPU memory. No intermediate PLY is needed.

[Quick start](#quick-start) · [DTU scores](#dtu-results) · [Seven matched views](benchmarks/results/README.md#matched-views) · [Reproduction](benchmarks/README.md) · [V6 diagnostics](benchmarks/results/README.md#v6-diagnostics) · [Licenses](#licenses-and-citation)

**0.5955 mm mean Chamfer on 15 DTU scans** · **1.158 s mean algorithm time** · **29.31 ms for mesh extraction** on shared NVIDIA L20D GPUs. The timing excludes setup, loading, saving and evaluation. See [how we measured it](#timing).

[![Scan 65. The Sprint reconstructions retain the eye socket with fewer small ridges.](assets/scan65.webp)](assets/scan65.webp)

*Scan 65, camera 23.* From left to right, the input photograph, original 2DGS, Sprint baseline and Sprint optimized. The lower row shows the same crop at native resolution.

**Both Sprint versions include 800 GGGS updates.** The baseline (`v5old`) reproduces Sprint V4. The optimized version (`v5final`) uses a smaller sort buffer, a specialized backward kernel for frozen appearance and parallel rendering for mesh extraction. It is the V6 default. Both use the same 2D initialization schedule, depth estimator and TSDF resolution.

## DTU results

We used the [original 2DGS protocol](https://github.com/hbb1/2d-gaussian-splatting/tree/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/eval_dtu) and [DTU reference scans](https://roboimagedata.compute.dtu.dk/?page_id=36). Scores are measured on the same 15 scenes, weighted equally. All distances are in millimeters. Lower is better.

| Method | Mesh → scan ↓ | Scan → mesh ↓ | Chamfer ↓ |
| --- | ---: | ---: | ---: |
| Original 2DGS · 30,000 steps | 0.6992 | 0.8122 | 0.7557 |
| Sprint baseline · `v5old` | 0.5647 | 0.6072 | 0.5860 |
| **Sprint optimized · `v5final`** | **0.5859** | **0.6052** | **0.5955** |

Sprint optimized reduced mean Chamfer by **21.2%** relative to our reproduction of original 2DGS and improved 14 of 15 scans. Scan 40 is the exception. The 174 additional V6 mesh scores are [diagnostics](benchmarks/results/README.md#v6-diagnostics) and are excluded from this table.

<details>
<summary>Chamfer by scan · click a linked scan to inspect its reconstruction</summary>

| Scan | Original 2DGS | Sprint baseline | Sprint optimized |
| --- | ---: | ---: | ---: |
| [24](assets/scan24.webp) | 0.5086 | 0.4699 | 0.5015 |
| 37 | 0.7996 | 0.6688 | 0.6913 |
| [40](assets/scan40.webp) | 0.3634 | 0.3956 | 0.3964 |
| 55 | 0.4344 | 0.3347 | 0.3451 |
| 63 | 0.9171 | 0.7907 | 0.7794 |
| [65](assets/scan65.webp) | 0.8568 | 0.5719 | 0.5949 |
| 69 | 0.8199 | 0.5084 | 0.5134 |
| [83](assets/scan83.webp) | 1.2756 | 1.1160 | 1.0855 |
| [97](assets/scan97.webp) | 1.2026 | 1.1174 | 1.1310 |
| [105](assets/scan105.webp) | 0.6480 | 0.5616 | 0.5521 |
| 106 | 0.6693 | 0.5094 | 0.4933 |
| [110](assets/scan110.webp) | 1.2679 | 0.6333 | 0.7420 |
| 114 | 0.4322 | 0.3196 | 0.3182 |
| 118 | 0.6610 | 0.3949 | 0.4018 |
| 122 | 0.4789 | 0.3972 | 0.3873 |

</details>

[Per-scan distances](benchmarks/results/dtu.csv) · [Times and disk counts](benchmarks/results/dtu_timings.csv) · [Complete gallery](benchmarks/results/README.md)

### Where the difference is visible

[![Scan 110, camera 31. The Sprint meshes recover a continuous surface across the crossed legs.](assets/scan110.webp)](assets/scan110.webp)

**Scan 110** · The crossed legs are more complete in both Sprint runs. Fine detail on the reflective surface remains difficult. Sprint optimized scores 0.742 mm, compared with 1.268 mm for original 2DGS and 0.633 mm for the Sprint baseline.

[![Scan 40, camera 31. Original 2DGS preserves a sharper edge below the lintel.](assets/scan40.webp)](assets/scan40.webp)

**Scan 40** · Original 2DGS preserves a sharper edge under the lintel. Its Chamfer is 0.363 mm versus 0.396 mm for the optimized version. Other failure cases include the [metal lid in Scan 97](assets/scan97.webp) and [a hole at the nose in Scan 105](assets/scan105.webp). The previews use the scored meshes with identical cameras, flat normals and no smoothing.

### Timing

| Stage | [Sprint baseline](benchmarks/results/baseline_timings.csv) | [Sprint optimized](benchmarks/results/dtu_timings.csv) |
| --- | ---: | ---: |
| 2D initialization · 640 schedule | 598.52 ms | 590.75 ms |
| GGGS refinement · 800 updates | 593.49 ms | 536.88 ms |
| Copy refined geometry back to disks | 1.24 ms | 1.24 ms |
| Render, mask, fuse and extract triangles | 59.71 ms | 29.31 ms |
| **Algorithm total** | **1.253 s** | **1.158 s** |

These are independent runs on shared L20D GPUs, one GPU per scene. For the optimized run, 14 scenes started at 98–100% GPU utilization and one at 0%. Each total combines one initialization, the median of three reset refinements, the parameter copy and the median of warmed mesh runs (five for the baseline, 16 for the optimized version). It excludes SfM, data preparation, compilation, CUDA graph capture, warmup, mesh packing, final host transfer, file I/O, component filtering and scoring.

In [separate paired measurements](benchmarks/results/README.md#paired-timings), the 800-step refinement went from 595.48 to 555.43 ms. On identical refined models, mesh extraction went from 57.33 to 29.31 ms. We verified identical RGB bytes, depth bits, vertices, colors and oriented faces across 855 views, allowing face rows to be written in a different order.

### Accuracy and repeatability

In independent runs the optimized version had lower error on six scans and higher error on nine. Mean Chamfer increased by 0.0096 mm (1.6%) compared with the Sprint baseline. Scans 110 and 24 accounted for 97.7% of the net increase. Their historical initializations were unavailable for replay.

With initialization shared within each group, the [V6 ablation](benchmarks/results/v6/summary.csv) measured a change of −0.00123 mm, with a 95% paired bootstrap interval of [−0.00651, +0.00490] mm. The experiment did not establish a consistent accuracy change. With fixed accumulation order, adjusting sort capacity preserved geometry bit for bit on all 15 scans. The specialized backward kernel changed the final geometry on nine. Floating-point differences can accumulate over 800 updates.

## Quick start

Use x86-64 Linux, one visible NVIDIA GPU (compute capability 8.0 or newer), a CUDA 12.9 toolchain and a compatible driver. The build reads a pinned external GGGS checkout, generates modified kernels in a scratch directory and tests them before installation. The GGGS stage has [non-commercial research and evaluation terms](refinement/LICENSE.md).

```bash
git clone https://github.com/cskrren/Instant2DGS.git
cd Instant2DGS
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
# Keep the faster sort and mesh path, use the earlier backward kernel
GG_FROZEN=0 GG_AUTO_SORT=1 ./sprint scan24

# Time the pipeline without writing weights or meshes
NO_SAVE=1 REPS=3 MESH_REPS=16 MESH_WARMUP=2 ./sprint scan65

# Bound the number of concurrent rendering streams
GG_LANES=3 ./sprint scan105

# Check the published results with the Python standard library
python tests/check_results.py
```

The default freezes appearance and skips unused appearance gradient writes. `GG_FROZEN=0` keeps appearance frozen but uses the earlier gradient implementation. It adds about 29 ms in the paired test. GPU atomics can still vary between runs. See [benchmark and diagnostic commands](benchmarks/README.md) for full reproduction.

## Licenses and citation

The InstantGS-derived core uses the [Apache 2.0 license](LICENSE). The GGGS integration under `refinement/` and the generated GGGS code use the [Gaussian-Splatting License](refinement/LICENSE.md), which limits use to non-commercial research and evaluation. See [NOTICE](NOTICE) for attribution. External datasets and evaluation tools retain their respective terms.

Please cite [InstantGS](https://github.com/jonggul2/InstantGS), [2D Gaussian Splatting](https://surfsplatting.github.io/) and [Grounding Gaussian Splatting Geometry with Stochastic Solids](https://baowenz.github.io/geometry_grounded_gaussian_splatting/). See [CITATION.cff](CITATION.cff).
