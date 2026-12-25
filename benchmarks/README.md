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
  python train.py -s "$M360/$s" -i images_$scale -m "$OUT/ref/$s" --quiet --eval \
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

[Scoring](score_rgb.py) requires matching file lists, dimensions and GT pixels within one 8-bit level. It uses the same reference GT, PSNR, SSIM with an 11-pixel Gaussian window, and LPIPS-VGG v0.1 on [0, 1] RGB across all methods. PNG quantization follows each renderer's native convention. The image order in the JSON is reference, default, quality. We average over test views within each scene, then equally over scenes. Preview sheets show the first held-out frame, with the same unscaled 512×256 center crop below it. The WebP previews never enter scoring.

## DTU

We used [preprocessed images, COLMAP models, masks and cameras](https://huggingface.co/datasets/Y1ue/DTU/tree/b55d5bdb570f6780183afd33b89366c8faaeb500/DTU) and [DTU MVS reference data](https://roboimagedata.compute.dtu.dk/?page_id=36). For example, `$DTU/scan24` contains `images/`, `sparse/0/`, `mask/` and `cameras.npz`. The evaluation reads `$DTU_GT/Points/stl/stl024_total.ply`, `$DTU_GT/ObsMask/ObsMask24_10.mat` and `$DTU_GT/ObsMask/Plane24.mat`. Keep the original camera normalization. The reference data is used only for scoring.

Use the [original DTU training and fusion settings](https://github.com/hbb1/2d-gaussian-splatting/blob/f3e3b9fa67bbd1c75e05167ff37391d8dab2a678/scripts/dtu_eval.py). In the reference environment run the following for each scan.

```bash
cd "$REF"
n=24
s=scan$n
python train.py -s "$DTU/$s" -m "$OUT/ref/$s" -r 2 --depth_ratio 1.0 \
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

## Timing

Each scene is fit independently. The reported training time covers the synchronized optimization loop. For the official baseline we synchronized CUDA immediately before the iteration loop and at the call to `Scene.save` on iteration 30,000. We disabled intermediate evaluation and checkpoint saves. For Instant2DGS the timer in [train.py](../train.py) covers the loop through training finalization. Schedules are labeled by the CLI budget and checkpoint number. Input reconstruction, dataset loading, process startup, compilation, checkpoint I/O and evaluation are outside both timers. The shared nodes can run other jobs concurrently. These measurements do not establish a hardware-independent speed ratio.
