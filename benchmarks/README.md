# Reproduce the comparisons

Use independent environments for Instant2DGS and [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting/tree/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678). Both expose modules named `scene`, `arguments` and `utils`. Run each command from the indicated checkout with one visible CUDA device. The original repository and its rasterizer have separate license terms.

The examples assume absolute paths in `I2` (this checkout), `REF` (the original checkout), `OUT` (a new output directory), `M360` (the nine scene directories), `DTU` (training data) and `DTU_GT` (ground truth). Keep the same values across environments.

```bash
git clone https://github.com/hbb1/2d-gaussian-splatting.git "$REF"
git -C "$REF" checkout f3e3b9fa67bbd1c75e05167ff37391d8dab2a678
git -C "$REF" submodule update --init --recursive
mkdir -p "$OUT"
```

Follow the [original installation instructions](https://github.com/hbb1/2d-gaussian-splatting#installation) for the reference environment. In the Instant2DGS environment, install the optional evaluation dependencies with `python -m pip install -r benchmarks/requirements.txt`. We used Linux, Python 3.10, PyTorch 2.8.0+cu128, CUDA Toolkit 12.9, NumPy 1.26.4, Pillow 12.3.0 and the standalone Open3D CPU 0.19 bindings. The scripts also support the standard Open3D package.

## Mip-NeRF 360

Get [the original data](https://jonbarron.info/mipnerf360/) including [the two extra scenes](https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip). The split holds out indices 0, 8, 16, … in sorted image order. The outdoor scenes use `images_4` and the indoor scenes use `images_2`, as in the [2DGS evaluation script](https://github.com/hbb1/2d-gaussian-splatting/blob/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/m360_eval.py).

In the reference environment, train and render the test RGB images. The lightweight exporter loads the original renderer and the original test cameras directly, skipping video, mesh and auxiliary map generation.

```bash
cd "$REF"
for s in bicycle flowers garden stump treehill room counter kitchen bonsai; do
  case "$s" in room|counter|kitchen|bonsai) scale=2 ;; *) scale=4 ;; esac
  python "$I2/benchmarks/time_reference.py" train.py -s "$M360/$s" -i images_$scale -m "$OUT/ref/$s" --quiet --eval \
    --test_iterations -1 --save_iterations 30000
  python "$I2/benchmarks/reference_rgb.py" "$REF" "$M360/$s" "$OUT/ref/$s" \
    "$OUT/views/$s" --images images_$scale
done
```

In the Instant2DGS environment, run both presets and evaluate. To split this across GPUs, partition the list and use a separate process per GPU with disjoint scene names.

```bash
cd "$I2"
scenes="bicycle flowers garden stump treehill room counter kitchen bonsai"
for preset in default quality; do
  python full_eval.py --preset "$preset" --mipnerf360 "$M360" \
    --output_path "$OUT/$preset" --scenes $scenes
done
for s in $scenes; do
  paths=("$OUT/views/$s" "$OUT/default/$s/test/ours_1000" "$OUT/quality/$s/test/ours_1600")
  python -m benchmarks.score_rgb "$OUT/rgb/$s.json" "${paths[@]}"
  python -m benchmarks.preview "$OUT/rgb/$s.webp" "${paths[@]}"
  python mesh_2d.py -m "$OUT/default/$s" -o "$OUT/mesh/$s.ply" --warmup 3 --repeat 12
done
```

[Scoring](score_rgb.py) requires matching file lists, dimensions and GT pixels within one 8-bit level. It uses the same reference GT, PSNR, SSIM with an 11-pixel Gaussian window, and LPIPS-VGG v0.1 on [0, 1] RGB across all methods. PNG quantization follows each renderer's native convention. Keep the paths in the exact order **reference, default, quality**. The scoring JSON and [table builder](summarize.py) use this positional order. We average over test views within each scene, then equally over scenes. Preview sheets show the first held-out frame, with the same unscaled 512×256 center crop below it. The WebP previews never enter scoring.

## DTU

We used [preprocessed images, COLMAP models, masks and cameras](https://huggingface.co/datasets/Y1ue/DTU/tree/b55d5bdb570f6780183afd33b89366c8faaeb500/DTU) and [DTU MVS reference data](https://roboimagedata.compute.dtu.dk/?page_id=36). For example, `$DTU/scan24` contains `images/`, `sparse/0/`, `mask/` and `cameras.npz`. The evaluation reads `$DTU_GT/Points/stl/stl024_total.ply`, `$DTU_GT/ObsMask/ObsMask24_10.mat` and `$DTU_GT/ObsMask/Plane24.mat`. The training images must be RGBA PNGs with an alpha mask. Keep both the alpha channel and the separate full-resolution mask directory. Keep the original camera normalization. The reference data is used only for scoring. To verify a local copy, place or symlink the two roots as `DTU/` and `DTU_Official/` under the same parent. From that parent run `sha256sum --check --quiet "$I2/benchmarks/dtu.sha256"`. The [manifest](dtu.sha256) covers the 1,815 input files and excludes generated PLY caches.

Use the [original DTU training and fusion settings](https://github.com/hbb1/2d-gaussian-splatting/blob/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/dtu_eval.py). In the reference environment run the following for each scan. The full set is `24 37 40 55 63 65 69 83 97 105 106 110 114 118 122`. Run all three scoring commands in a fresh output directory for each experiment.

```bash
cd "$REF"
n=24
s=scan$n
python "$I2/benchmarks/time_reference.py" train.py -s "$DTU/$s" -m "$OUT/ref/$s" -r 2 --depth_ratio 1.0 \
  --lambda_dist 1000 --quiet --test_iterations -1 --save_iterations 30000
python render.py -s "$DTU/$s" -m "$OUT/ref/$s" --iteration 30000 \
  --skip_train --depth_ratio 1.0 --num_cluster 1 --voxel_size .004 \
  --sdf_trunc .016 --depth_trunc 3.0 --quiet
```

In the Instant2DGS environment use the same scene, all cameras and half resolution. No test split or geometric fine-tuning is used.

```bash
cd "$I2"
n=24
s=scan$n
python train.py -s "$DTU/$s" -r 2 -m "$OUT/instant/$s" --iterations 1000
python -m benchmarks.dtu_mesh "$OUT/instant/$s" "$OUT/instant/$s"
common=(--repo "$REF" --data "$DTU" --gt "$DTU_GT" --scan "$n" --seed 0 --jobs 10)
python -m benchmarks.score_dtu "${common[@]}" --out "$OUT/scores/ref/$s" \
  --mesh "$OUT/ref/$s/train/ours_30000/fuse_post.ply"
for k in open3d cuda; do
  python -m benchmarks.score_dtu "${common[@]}" --raw \
    --mesh "$OUT/instant/$s/$k.ply" --out "$OUT/scores/$k/$s"
done
python -m benchmarks.preview "$OUT/$s.webp" "$OUT"/scores/{ref,open3d,cuda}/"$s" \
  --cameras "$DTU/$s/cameras.npz" --index 23
```

The [DTU exporter](dtu_mesh.py) uses the resized alpha channel only for fusion. It applies the same mask to a single set of median camera-Z maps for both extractors. Open3D uses a scalable TSDF volume. CUDA uses Surface Nets on a 512³ grid centered at the origin with side 2.048. Both use 0.004 per voxel, 0.016 truncation and maximum depth 3 in normalized coordinates. This specific evaluation overrides the general-purpose B grid. The CUDA timer covers rendering, masking, fusion and extraction with two warmups and nine measured runs. Mask preparation, PLY packing and output are excluded.

[Scoring](score_dtu.py) filters the largest connected triangle component of each raw mesh, then invokes the external 2DGS mask culling and evaluation scripts. It uses the original disk footprint with OpenCV binary dilation, explicit vertex reindexing for Trimesh compatibility, a fixed sampling seed and a bounded worker pool. The independent full-resolution masks and camera matrices are used to cull the mesh and recover millimeters. Chamfer is the arithmetic mean of prediction-to-scan and scan-to-prediction distances. The [preview](preview.py) raycasts the scored triangles with identical two-sided lighting, no texture or smoothing. Missing surfaces remain visible.

## Supplementary Truck and Train

These two held-out RGB comparisons use the Truck and Train directories from the [3DGS Tanks and Temples / Deep Blending subset](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). Use the directory containing `truck/` and `train/` as `TNT`. The setup follows the every-eighth-camera RGB split, using the supplied `images` at their original dimensions. The [six-scene 2DGS geometry evaluation](https://github.com/hbb1/2d-gaussian-splatting/blob/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/tnt_eval.py) requires different inputs, aligned trajectories and ground truth. Only RGB metrics are reported here.

In the original 2DGS environment run

```bash
cd "$REF"
for s in truck train; do
  python "$I2/benchmarks/time_reference.py" train.py -s "$TNT/$s" -i images \
    -m "$OUT/ref/$s" --quiet --eval --test_iterations -1 --save_iterations 30000
  python "$I2/benchmarks/reference_rgb.py" "$REF" "$TNT/$s" "$OUT/ref/$s" \
    "$OUT/views/$s" --images images
done
```

In the Instant2DGS environment run

```bash
cd "$I2"
for s in truck train; do
  for preset in default quality; do
    python full_eval.py --preset "$preset" --tanksandtemples "$TNT" \
      --output_path "$OUT/$preset" --scenes "$s"
  done
  paths=("$OUT/views/$s" "$OUT/default/$s/test/ours_1000" "$OUT/quality/$s/test/ours_1600")
  python -m benchmarks.score_rgb "$OUT/rgb/$s.json" "${paths[@]}"
  python -m benchmarks.preview "$OUT/rgb/$s.webp" "${paths[@]}"
done
python -m benchmarks.summarize "$OUT" --output "$OUT/tables" --dataset tnt
```


## Timing

Each fit uses one GPU. The shared machines reported NVIDIA L20D. Other workloads ran concurrently, and their load varied across experiments. The timings describe these runs only.

- **Original 2DGS** · The [timer](time_reference.py) inserts a CUDA synchronization and a host timestamp immediately before the external training loop. It synchronizes again when `Scene.save` is called at iteration 30,000 and records elapsed seconds and disk count in `algorithm.jsonl` before saving. The reference optimization and renderer use the pinned code. We disabled intermediate evaluation and saves. For DTU scans 24 and 65 we reused same-configuration 30k baseline checkpoints and loop times, and rescored both meshes. All other reference models were trained for this comparison.
- **Instant2DGS** · The [training timer](../train.py) starts after state and structure tensor preparation, and stops after GPU synchronization at training finalization. `train_time_sec` and `structure_tensor_time_sec` are separate fields in `results.json`. The CLI and checkpoint labels 1,000 and 1,600 correspond to 999 and 1,599 optimizer updates. Both implementations exclude SfM, data loading, compilation, final saving and scoring from the reported training loop.
- **Mip-NeRF 360 mesh** · Use the default 1k checkpoints, all training views and preset B. The shared run uses three warmups and twelve timed passes. For the second series we selected GPUs reporting at most 10 MiB used at launch, then used `--warmup 4 --repeat 24` and a fresh output path. Other processes can still arrive during a run. We take the median of each scene's total time, then the arithmetic mean across scenes. Summing independent stage medians can give a slightly different value. Model loading, camera setup, compilation, PLY packing, final GPU-to-host transfer and file writes are outside the mesh timer.

## Rebuild metric tables

Run from Instant2DGS after scoring. The script verifies finite samples, image counts, timing consistency and the two directional Chamfer components.

```bash
cd "$I2"
python -m benchmarks.summarize "$OUT" --output "$OUT/tables"
# For a single DTU scene
python -m benchmarks.summarize "$OUT" --output "$OUT/subset" --dataset dtu --scans 24
```

See the [measured results and comparison gallery](results/README.md).
