# Reproduce the DTU benchmark

[Build Sprint](../README.md#quick-start) · [Published results and gallery](results/v1/README.md) · [Scoring code](score_dtu.py) · [V6 diagnostics](#v6-diagnostics)

v1.0 enables the four V7 optimizations. The [v0.x archive](results/README.md) retains the older run labels. Each scan is trained separately. The tables distinguish independent retraining, timing on paired inputs and numerical diagnostics. We used Linux x86-64, Python 3.10, PyTorch 2.8.0+cu128, CUDA Toolkit 12.9 and the Open3D 0.19 CPU bindings. The [Conda spec](../environment.yml) targets Python 3.11 and CUDA 12.9. Install the [additional packages](requirements.txt) before building the refinement stage. Commands below use Bash from the repository root unless a different checkout is specified.

## Data

Use the [preprocessed DTU data](https://huggingface.co/datasets/Y1ue/DTU/tree/b55d5bdb570f6780183afd33b89366c8faaeb500/DTU) including the alpha channels. The independent [official reference data](https://roboimagedata.compute.dtu.dk/?page_id=36) is needed for scoring only. Example layout for one scan

```text
data/
├── DTU/scan24/
│   ├── cameras.npz
│   ├── images/0000.png …
│   ├── mask/000.png …
│   └── sparse/0/{cameras.bin,images.bin,points3D.bin}
└── DTU_Official/
    ├── Points/stl/stl024_total.ply
    ├── ObsMask/ObsMask24_10.mat
    └── ObsMask/Plane24.mat
```

Each run checks the selected inputs against [1,815 SHA-256 entries](dtu.sha256). Use `EVAL=0 ./sprint scan24 --check-data` for training inputs alone. Keep the original camera normalization and unmodified PNG files. The loader needs at least `3 × width × height × image count` bytes of free shared memory at the decoded resolution.

```bash
export I2="$PWD" DTU="$PWD/data/DTU" DTU_GT="$PWD/data/DTU_Official"
export REF="$PWD/external/2d-gaussian-splatting" SPRINT_OUT="$PWD/output/sprint"
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$PWD/external"
git clone https://github.com/hbb1/2d-gaussian-splatting.git "$REF"
git -C "$REF" checkout f3e3b9fa67bbd1c75e05167ff37391d8dab2a678
EVAL=1 ./sprint scan24 --check-data
```

Only the pinned evaluation scripts are needed for scoring. To train the original baseline, also follow the [reference installation instructions](https://github.com/hbb1/2d-gaussian-splatting#installation) in a separate environment. Avoid putting either upstream repository on the global Python import path because the projects share module names.

## Production comparison

The commands here perform fresh independent fits and validate mesh parity against the older renderer. They use 16 timed mesh pairs. The [published comparison](results/v1/README.md#measurement-protocol) instead measures four alternating rounds on shared initializations, with five timed extractions per round. For the previous default on a single scan use `GG_LEGACY=1 ./sprint scan24 previous`.

Run [full_eval.py](../full_eval.py) with a fresh label. It validates every score and saves a CSV under `SPRINT_OUT`. Use `--scans` to assign disjoint subsets to processes on separate GPUs.

```bash
# All 15 scans, one at a time on the selected GPU
python full_eval.py release10

# Rebuild the table from those saved runs
python full_eval.py release10 --summary-only

# Or run a subset with a new label
python full_eval.py subset --scans 24 40 65
```

Single-scan equivalent and two historical v0.x diagnostic checks

```bash
EVAL=1 GG_COMPARE=1 REPS=3 MESH_REPS=16 MESH_WARMUP=2 ./sprint scan24 paired
GG_REFINE_AB=1 REPS=8 ./sprint scan24 refineAB
EVAL=1 GG_QUALITY_AB=1 GG_SEED=42 ./sprint scan24 qualityAB
```

- **Initialization.** All cameras, half-resolution RGB. The 640 schedule performs 639 optimizer updates and passes the unquantized GPU tensors to GGGS. The labels on the exported disk and GGGS checkpoints identify their respective schedules. The saved disk model already contains the refined positions, rotations, opacity and two tangent scales.
- **Refinement.** The 800 updates optimize geometry with frozen appearance, visibility gating, patch correlation, RGB and normal terms. The [sort profiles](../refinement/train_caps.py) use empirical DTU capacities. A capacity overflow resets the optimizer and replays training at the higher limit. A second overflow aborts the run. Wasted replay time counts toward the refinement total.
- **Mesh.** The default renders continuous median camera depth at 389 × 291 with up to six GPU streams. It masks the background using the resized alpha channel and fuses a 512³ TSDF centered at the origin with extent 2.048, voxel size 0.004 and truncation 0.016. The continuous depth path has no separate 3.0 cutoff. `GG_MESH=native` selects the refined disks' native median, with a 3.0 cutoff. `GG_MESH=solid` selects higher-resolution GGGS rendering. Neither override enters the default table.
- **Timing.** The default quick start runs once. The benchmark resets refinement three times and uses the last refined model for the paired mesh check. It alternates old and new renderers for two warmup pairs and 16 timed pairs. Equality checks, PLY packing, transfer and writing are outside the mesh timer. The [separate 8-round refinement experiment](results/refine_pairs.csv) alternates three configurations and restores the same optimizer state before every run.
- **Resource controls.** Select one device per process via `CUDA_VISIBLE_DEVICES` or `GPU_START`. Set `GG_LANES=3` or `GG_VIEW_KERNEL=vsmallx1` to reduce memory pressure. `GG_PRIORITY=0` disables graph node priorities. Use `SCORE_JOBS` to adjust the scoring pool. These options can change performance.

## Original 2DGS

The original scores use the earlier 30,000-step reproductions. We reused same-configuration checkpoints for scans 24 and 65, and rescored them with the same evaluator. Train and render from the original environment with the same exported paths. Repeat for each scan.

```bash
cd "$REF"
n=24
s=scan$n
python "$I2/benchmarks/time_reference.py" train.py -s "$DTU/$s" -m "$SPRINT_OUT/ref/$s" \
  -r 2 --depth_ratio 1.0 --lambda_dist 1000 --quiet --test_iterations -1 --save_iterations 30000
python render.py -s "$DTU/$s" -m "$SPRINT_OUT/ref/$s" --iteration 30000 \
  --skip_train --depth_ratio 1.0 --num_cluster 1 --voxel_size .004 \
  --sdf_trunc .016 --depth_trunc 3.0 --quiet
```

Switch back to the Sprint environment for scoring.

```bash
cd "$I2"
python -m benchmarks.score_dtu --repo "$REF" --data "$DTU" --gt "$DTU_GT" --seed 0 \
  --scan "$n" --jobs 10 --out "$SPRINT_OUT/scores/ref/$s" \
  --mesh "$SPRINT_OUT/ref/$s/train/ours_30000/fuse_post.ply"
```

The baseline already includes connected-component filtering. Sprint invokes the same scorer with `--raw` to retain the largest triangle component before culling. The scorer runs the external 2DGS mask and distance scripts with a fixed sampling seed, explicit vertex remapping and OpenCV dilation using the original disk footprint. It records the evaluator's file hashes. The results use DTU millimeters after scale recovery.

## Archived v0.x previews

Reproduce the Sprint V4 baseline (`v5old`) with the following command. For the seven published sheets, repeat for scans 24, 40, 65, 83, 97, 105 and 110. Use the reference outputs above and generate the v0.6 configuration with `GG_LEGACY=1 EVAL=1 ./sprint scan24 v5final`.

```bash
EVAL=1 REPS=3 MESH_REPS=5 MESH_WARMUP=2 GG_AUTO_SORT=0 GG_FROZEN=0 GG_BACKEND=legacy \
  ./sprint scan24 v5old
python -m benchmarks.preview --scans 24 --old v5old --new v5final
```

[The renderer](preview.py) uses the calibrated camera and crop for each scene, with flat triangle normals and identical lighting. It checks silhouette overlap, then saves the full frames, crops, comparison sheets and camera metadata under `SPRINT_OUT/views`. Repeated training can produce different meshes.

## V6 diagnostics

These optional tests use fresh tags. The ordered kernels are intended for a single diagnostic stream with up to 131,072 primitives and 524,288 sort entries. Build once with `ORDERED=1` to include them. They are excluded from production timings.

```bash
ORDERED=1 bash refinement/build.sh
export EVAL=1
for n in 24 37 40 55 63 65 69 83 97 105 106 110 114 118 122; do
  GG_FACTORIAL=1 GG_SEED=42 ./sprint scan$n v6f42
  GG_DRIFT=1 GG_ORDERED_NORMAL=1 GG_ORDERED_RASTER=1 GG_PROBE_MESH=1 GG_SEED=42 \
    ./sprint scan$n v6pair
done
for n in 24 110 118; do
  for seed in 43 44 45; do
    GG_FACTORIAL=1 GG_SEED=$seed ./sprint scan$n v6f$seed
  done
  GG_DRIFT=1 ./sprint scan$n v6drift
  GG_DRIFT=1 GG_ORDERED_NORMAL=1 ./sprint scan$n v6norm
  GG_DRIFT=1 GG_ORDERED_NORMAL=1 GG_ORDERED_RASTER=1 ./sprint scan$n v6ordered
  python -m benchmarks.errors_v6 scan$n v5old original
  python -m benchmarks.errors_v6 scan$n v5final original
  python -m benchmarks.errors_v6 scan$n v5final permuted
done
python -m benchmarks.collect_v6
```

The [collector](collect_v6.py) expects the run names above, including scored `v5old` and `v5final` meshes for the three focus scenes. It validates the experimental controls and writes seven CSVs to `SPRINT_OUT/v6_results`. This protocol requires matched inputs and no capacity retries. To verify the published numbers and image digests without CUDA or training data, run `python tests/check_results.py` from the repository root.
