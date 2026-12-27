# Instant2DGS: Fast Multi-View Surface Reconstruction via 2D Gaussian Splatting

**TL;DR:** On 15 DTU scans, Instant2DGS v1.0 reconstructs a mesh in **1.135 s** on average and reduces mean Chamfer distance by **22.1%** compared with original 2DGS.

[![Original 2DGS (left) and Instant2DGS v1.0 (right) with training times and Chamfer distances](assets/v1/teaser.webp)](https://github.com/cskrren/Instant2DGS/releases/download/v1.0/Instant2DGS.mp4)

[Full video · 33.5 s](assets/v1/Instant2DGS.mp4) · [Seven matched views](benchmarks/results/v1/README.md#matched-views) · [Quick start](#quick-start)

## DTU results (v1.0)

| Method | Mesh → scan (mm) ↓ | Scan → mesh (mm) ↓ | Chamfer (mm) ↓ | Training (s) ↓ | Mesh (ms) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 2DGS | 0.6992 | 0.8122 | 0.7557 | 1,322.72 | 1,359.83 |
| **Instant2DGS v1.0** | **0.5795** | **0.5983** | **0.5889** | **1.103** | **30.55** |

Means over 15 scans on NVIDIA L20D. Training used shared GPUs at different loads. Mesh extraction used an idle GPU for original 2DGS and a shared GPU for v1.0. The 1.135 s total includes training, geometry transfer and meshing, excluding setup, I/O and evaluation. [Per-scan results](benchmarks/results/v1/comparison.csv) · [Protocol](benchmarks/results/v1/README.md#measurement-protocol)

## Matched views

Left to right: input photo, original 2DGS, Instant2DGS v1.0. Both meshes use the same camera, lighting and crop.

[![Scan 65: detail around the eye socket](assets/v1/scan65.webp)](assets/v1/scan65.webp)

**Scan 65** · Chamfer fell from 0.8568 to 0.5945 mm. The orbital rim is smoother in v1.0.

[![Scan 40: detail of the doorway](assets/v1/scan40.webp)](assets/v1/scan40.webp)

**Scan 40** · The only scan where original 2DGS scored better (0.3634 vs. 0.4322 mm). It preserves a straighter edge above the opening.

## Quick start

Requires Linux x86-64, an NVIDIA GPU (compute capability 8.0+), CUDA 12.9 and Conda.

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

Place the [DTU inputs](benchmarks/README.md#data) under `data/DTU/`, then run:

```bash
./sprint scan24 --check-data
./sprint scan24
```

Find the mesh in `output/sprint/meshes/scan24/`. The default half-resolution pipeline now applies [SelfFence](https://arxiv.org/abs/2612.38340) before TSDF fusion. It rejects grazing views and inconsistent normals, which can leave gaps in sparsely observed regions. Use `GG_SELFFENCE=0 ./sprint scan24` for the unfiltered v1.0 behavior shown above. For finer geometry, run `GG_TSDF_GRID=768 ./sprint scan24`. This changes only TSDF fusion and requires more GPU memory. [Benchmark instructions](benchmarks/README.md)

## Citation

If you use Instant2DGS in your research, please cite this software:

```bibtex
@misc{ren2026instant2dgs,
  author  = {Ren, Kerui},
  title   = {{Instant2DGS}: Fast Multi-View Surface Reconstruction via {2D} Gaussian Splatting},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/cskrren/Instant2DGS}
}
```

## Contact

For questions or collaboration, contact Kerui Ren at [renkerui@sjtu.edu.cn](mailto:renkerui@sjtu.edu.cn).

## Credits and license

Instant2DGS combines [InstantGS](https://github.com/jonggul2/InstantGS) training, [2D Gaussian Splatting](https://surfsplatting.github.io/), [GGGS](https://baowenz.github.io/geometry_grounded_gaussian_splatting/) refinement and CUDA TSDF fusion.

The core uses [Apache 2.0](LICENSE). The [GGGS license](refinement/LICENSE.md) limits the refinement code and generated kernels to non-commercial research and evaluation. [Attribution](NOTICE) · [Citation metadata](CITATION.cff)
