# v0.x archive · DTU results and matched views

[Current v1.0 results and film](v1/README.md). V4, V5 and V6 below are historical experiment names.

[Project](../../README.md) · [Scan scores](dtu.csv) · [Sprint timing](dtu_timings.csv) · [Matched views](#matched-views) · [Paired timings](#paired-timings) · [V6 diagnostics](#v6-diagnostics)

## Independent training runs

**Sprint baseline** is the V4 implementation (`v5old`). **Sprint optimized** is the default in V6 (`v5final`). Both refine geometry with GGGS. The optimized version reduces sort capacity, skips unused gradient writes for frozen appearance and renders multiple views in parallel. Each row below averages the same 15 scans. All distances are in millimeters. Lower is better. Accuracy measures the distance from reconstructed points to the scan. Completeness measures the reverse distance. Chamfer is the mean of the two distances.

| Method | Run ID | Accuracy ↓ | Completeness ↓ | Chamfer ↓ |
| --- | --- | ---: | ---: | ---: |
| Original 2DGS, 30k | `ref` | 0.6992 | 0.8122 | 0.7557 |
| Sprint baseline | `v5old` | 0.5647 | 0.6072 | 0.5860 |
| Sprint optimized | `v5final` | 0.5859 | 0.6052 | 0.5955 |

The original 2DGS scores come from the earlier reference runs. Both Sprint versions used the nominal 640-step 2D initialization and 800 GGGS updates. They were trained independently. Sprint optimized produced lower Chamfer than original 2DGS on 14 scans. Scan 40 is the exception. Relative to the Sprint baseline, the mean increased by 0.00957 mm. Scans 110 and 24 account for 97.7% of the net increase. The original initialization tensors were unavailable for replay.

The [baseline timings](baseline_timings.csv) average 1.2530 s with five warmed mesh samples per scan. The [optimized timings](dtu_timings.csv) cover initialization training, refinement, parameter transfer back to the disk model and GPU mesh extraction. The reported **1.1582 s** is the mean of per-scan sums. Each sum uses one initialization, the median of three reset refinements, the transfer and the median of 16 warmed mesh runs. SfM, loading, graph capture, warmup, mask preparation, saving, connected-component filtering and evaluation are excluded. One NVIDIA L20D was used per scan. Utilization at launch was 98–100% for 14 scans and 0% for Scan 122.

## Matched views

Each sheet shows an **input photo**, **original 2DGS**, **Sprint baseline** and **Sprint optimized**, left to right. The meshes are the mask-culled triangles used for scoring. All three share one calibrated camera and two-sided lighting with flat triangle normals and no smoothing. The orange rectangle marks the native 518 × 292 crop below. Each caption reports the whole scan's Chamfer distance. Click a sheet to inspect it at full size.

[Camera parameters, crop coordinates and SHA-256 checksums](views.json) · [24](#scan-24) · [40](#scan-40) · [65](#scan-65) · [83](#scan-83) · [97](#scan-97) · [105](#scan-105) · [110](#scan-110)

### Scan 24

The window recesses are visible. Their edges remain rounded in both Sprint runs.

[![Scan 24, camera 0023, facade and window details](../../assets/scan24.webp)](../../assets/scan24.webp)

### Scan 40

The original reconstruction has a sharper edge under the lintel.

[![Scan 40, camera 0031, lintel above the opening](../../assets/scan40.webp)](../../assets/scan40.webp)

### Scan 65

Both Sprint meshes retain the eye socket and nasal cavity, with fewer small ridges inside the socket.

[![Scan 65, camera 0023, eye socket and nasal cavity](../../assets/scan65.webp)](../../assets/scan65.webp)

### Scan 83

There is a visible hole in the white beard in all three meshes.

[![Scan 83, camera 0023, gaps in the beard](../../assets/scan83.webp)](../../assets/scan83.webp)

### Scan 97

The metal lid has a spurious depression. The circular ridges seen in the photo are missing from the reconstruction.

[![Scan 97, camera 0023, incorrect surface on the tin lid](../../assets/scan97.webp)](../../assets/scan97.webp)

### Scan 105

The muzzle is recognizable, but the tip of the nose has a hole in all three reconstructions.

[![Scan 105, camera 0023, missing surface on the nose](../../assets/scan105.webp)](../../assets/scan105.webp)

### Scan 110

The crossed legs are continuous in the Sprint meshes. Several small details on the reflective surface are missing.

[![Scan 110, camera 0031, hands and crossed legs](../../assets/scan110.webp)](../../assets/scan110.webp)

## Paired timings

| Computation | Sprint baseline | Sprint optimized | Reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| GGGS refinement, 800 updates | 595.48 ms | 555.43 ms | 6.72% | 120/120 |
| RGB-D rendering and masking | 48.16 ms | 20.04 ms | 58.39% | Included below |
| Rendering, masking, TSDF fusion and surface extraction | 57.33 ms | 29.31 ms | 48.88% | 240/240 |

- [Refinement timings](refine_pairs.csv) come from a separate experiment. Each scan used one shared initialization and eight rounds in alternating order. The baseline, reduced sort capacity alone and reduced capacity with the specialized backward kernel took 595.48, 584.04 and 555.43 ms. The 536.88 ms refinement term in the independent run above comes from its own three samples.
- [Mesh timings](mesh_pairs.csv) compare two backends on the same refined model. Each scan used two warmup pairs and 16 measured pairs. We average the 15 scan medians. Stage medians may sum to a slightly different value than the median total.
- [Mesh checks](mesh_checks.csv) record the shared output digests after equality checks across all 855 training cameras. The RGB bytes, depth bits, vertex coordinates, vertex colors and oriented triangles matched. Face comparison ignores row order while preserving vertex indices and winding.

## V6 diagnostics

The 174 additional mesh scores comprise **144 production runs** and **30 ordered diagnostic runs**. These separate experiments test sensitivity to numerical changes. The independent comparison at the top uses its original scores.

| Configuration | Trial labels | Sort capacity | Skip frozen appearance gradient writes | Mean Chamfer ↓ |
| --- | --- | --- | --- | ---: |
| A | a, r | Original | No | 0.59222 |
| B | b | Reduced | No | 0.59426 |
| C | c | Original | Yes | 0.59049 |
| D | d, s | Reduced | Yes | 0.59099 |

Each [six-run group](v6/trials.csv) shares one initialization. All runs freeze appearance. We average the two A runs and the two D runs within each group. The table uses seed 42 for all 15 scans. The [grouped results](v6/blocks.csv) and [summary](v6/summary.csv) give a D–A change of −0.00123 mm. Its paired 95% bootstrap interval spans −0.00651 to +0.00490 mm across 10,000 resamples of the scans. These runs do not establish a consistent accuracy change.

- [Additional seeds](v6/focus.csv) include seeds 43, 44 and 45 for Scans 24, 110 and 118. They use a new initialization for each scan and seed. They are excluded from the 15-scan means. [Earlier paired runs](controlled.csv) are a separate check using shared initialization.
- [Fixed-order diagnostics](v6/ordered.csv) independently scored A and D on 15 scans. Changing only sort capacity preserved the four final geometry tensors bit for bit on all 15. Switching the backward kernel changed those tensors on nine scans. [Gradient records](v6/drift.csv) compare six checkpoints in three scans.
- [Distance distributions](v6/errors.csv) explain where the independent runs differed. On Scan 24, the fraction of accepted mesh-to-scan distances at least 5 mm rose from 0.87% to 1.67%. This accounts for 92.4% of the change in that direction. The diagnostic threshold leaves all evaluation scores unchanged.

Run `python tests/check_results.py` at the repository root to check these records and the seven sheets with the Python standard library.
