# Reproduce the DTU benchmark

[Quick start](../README.md#quick-start) · [768³ results](results/v1.1/README.md) · [Archived 512³ gallery](results/v1/README.md) · [Scoring code](score_dtu.py)

Run commands from the repository root. Use a separate environment for [original 2DGS](#original-2dgs).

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

## Instant2DGS

Run [full_eval.py](../full_eval.py) with a fresh label. It writes a CSV under `SPRINT_OUT`. Use `--scans 24 40 65` for a subset.

```bash
python full_eval.py baseline
python full_eval.py baseline --summary-only

# Optional higher-resolution fusion; use the same grid for summary
python full_eval.py fine --grid 1024
python full_eval.py fine --grid 1024 --summary-only

# Reproduce the unfiltered v1.0 path
python full_eval.py release10 --v1
python full_eval.py release10 --v1 --summary-only
```

The default run checks RGB, depth and rendered normals between the pipeline and reference renderer, applies the same dual-axis SelfFence mask rule to each, then checks mesh vertices, colors and oriented faces. The v1.0 path skips normals and filtering. Use the same mode for training and summary; the script rejects mismatched records.

The half-resolution pipeline accepts `GG_TSDF_GRID=512`, `768` (default) or `1024` via `./sprint`. The grid spans 2.048 scene units. Truncation is 4 voxels at 512 and 768, and 4.5 at 1024. RGB-D rendering and training are unchanged. The dense field, color and index arrays alone allocate about 1.5, 5.1 or 12 GiB respectively, in addition to model and rendering memory. Evaluation records the grid and filter in the CSV, and the grid and truncation in `live.json`.

Each run uses an independent fit per scan and 16 timed mesh pairs. The [published timing protocol](results/v1/README.md#measurement-protocol) uses four rounds with five mesh extractions each. Both versions use half-resolution RGB, 640 initialization steps, 800 geometry updates and a 768³ grid by default. Use `--v1 --grid 512` to reproduce the archived v1.0 configuration.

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

### Mesh export timing

For saved meshes, `half.export.through_write_s` in `live.json` measures a single export from rendering through PLY file close, including SelfFence, fusion, extraction, packing and transfer. `pack_s`, `transfer_s` (host wait) and `write_s` are recorded separately. The existing `mesh_s` excludes packing and I/O. Disk cache and system load affect write time; there is no forced fsync. With `GG_COMPARE=1`, the reference path uses the original full sort to check the CUDA median selection against the final mesh.
