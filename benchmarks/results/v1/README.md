# Instant2DGS v1.0 · DTU

[Project](../../../README.md) · [Comparison film](../../../assets/v1/Instant2DGS.mp4) · [Original 2DGS scores](../dtu.csv) · [Per-scan data](scenes.csv) · [Timing rounds](rounds.csv) · [Paired differences](paired.csv)

## Measurement protocol

The [training-time overlay](training.csv) compares the [original 30,000-step training loop](https://github.com/cskrren/Instant2DGS/blob/v0.3/benchmarks/results/dtu_timings.csv) (`reference_train_s`) with the median of initialization plus refinement across four v1.0 rounds per scan. Neither includes the mesh stage, geometry copy or file writes. The final frame reports the equal-weight means over 15 scans, not just the seven shown. Both sets ran on shared NVIDIA L20D GPUs at different loads.

The release tables select two paths from a six-configuration experiment: the previous Sprint default (`v7`, here v0.7) and the four optimizations together (`v7f`, here v1.0). The v0.7 name describes the experimental configuration; the last published source before v1.0 was v0.6. The original 2DGS rows use `ref` in the [archived CSV](../dtu.csv). See [reference reproduction](../../README.md#original-2dgs).

Each of 15 scans ran on one shared L20D. We restored the same initialized tensors before each refinement, checked by SHA-256. Four rounds rotated and reversed the order of the variants. A round counts one 640-schedule initialization, median time over three reset 800-step refinements, a geometry copy, and median time over five extractions after two warmups. We report the median of four totals for each scan and the unweighted mean over scans. Stage medians need not sum to the median total. No training or view sort overflow occurred. Times exclude data loading, setup, graph capture, warmup, saving, filtering and scoring.

One mesh per scan and configuration was evaluated from the third refinement of round one. We used half-resolution continuous median depth, a 512³ CUDA TSDF, the original DTU masks and scoring seed 0. Chamfer is the mean of the two directed distances. The paired intervals resample 15 scans with replacement 10,000 times (seed 42); they do not measure variation over new initializations. v1.0 improved on v0.7 on eight scans and regressed on seven. Use `python tests/check_results.py` to verify the tables and stills offline.

## Matched views

Left to right: input photograph, original 2DGS, Instant2DGS v1.0. Each bottom row shows the marked region at native resolution. Both meshes are the mask-culled evaluation surfaces, rendered with flat triangle normals and identical camera-space lighting, without smoothing. The film uses a shared ±14° orbit around each recorded pivot and a static detail view. See [camera parameters, crops and mesh hashes](views.json).

### Scan 65 · camera 23

![scan65 matched reconstructions and detail crop](../../../assets/v1/scan65.webp)

### Scan 24 · camera 23

![scan24 matched reconstructions and detail crop](../../../assets/v1/scan24.webp)

### Scan 110 · camera 31

![scan110 matched reconstructions and detail crop](../../../assets/v1/scan110.webp)

### Scan 83 · camera 23

![scan83 matched reconstructions and detail crop](../../../assets/v1/scan83.webp)

### Scan 105 · camera 23

![scan105 matched reconstructions and detail crop](../../../assets/v1/scan105.webp)

### Scan 97 · camera 23

![scan97 matched reconstructions and detail crop](../../../assets/v1/scan97.webp)

### Scan 40 · camera 31

![scan40 matched reconstructions and detail crop](../../../assets/v1/scan40.webp)
