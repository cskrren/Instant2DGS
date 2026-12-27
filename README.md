# Instant2DGS: Fast Multi-View Surface Reconstruction via 2D Gaussian Splatting

**TL;DR:** On 15 DTU scans, Instant2DGS v1.1 reduces mean Chamfer distance by **29.8%** compared with original 2DGS, averaging **2.003 s** for training and **44.40 ms** for meshing.

[![Original 2DGS (left) and Instant2DGS v1.0 (right) with training times and Chamfer distances](assets/v1/teaser.webp)](https://github.com/cskrren/Instant2DGS/releases/download/v1.0/Instant2DGS.mp4)

[v1.0 video · 512³ · 33.5 s](assets/v1/Instant2DGS.mp4) · [Matched views · 768³](#matched-views) · [Quick start](#quick-start)

## News

- **2026-12-27** · Added **v1.1** with dual-axis SelfFence filtering and CUDA median selection. Both versions now default to 768³ TSDF fusion.
- **2026-12-25** · Released the Instant2DGS code.

## DTU results

| Method | Mesh → scan (mm) ↓ | Scan → mesh (mm) ↓ | Chamfer (mm) ↓ | Training (s) ↓ | Mesh (ms) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 2DGS | 0.6992 | 0.8122 | 0.7557 | 1,322.72 | 1,359.83 |
| Instant2DGS v1.0 | 0.5498 | **0.6069** | 0.5784 | 2.003 | 34.55 |
| **Instant2DGS v1.1** | **0.4317** | 0.6295 | **0.5306** | 2.003 | 44.40 |

Means over 15 DTU scans. Both Instant2DGS versions share the same training run per scan and use 768³ fusion on a shared H20G. Original 2DGS timings are from an L20D. Mesh time excludes file I/O. [Per-scan results](benchmarks/results/v1.1/comparison.csv) · [Protocol](benchmarks/results/v1.1/README.md)

## Matched views

Left to right: input photo, original 2DGS, Instant2DGS v1.0 and v1.1. All meshes use the same camera, lighting and crop.

[![Scan 65: detail around the eye socket](assets/v1.1/scan65.webp)](assets/v1.1/scan65.webp)

**Scan 65** · v1.1 lowers Chamfer from 0.6186 to 0.6019 mm, but filtering leaves small gaps inside the eye socket.

[![Scan 40: detail of the doorway](assets/v1.1/scan40.webp)](assets/v1.1/scan40.webp)

**Scan 40** · v1.1 improves on v1.0 (0.4011 vs. 0.4402 mm). Original 2DGS preserves a straighter lintel and scores best at 0.3634 mm.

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

Find the mesh in `output/sprint/meshes/scan24/`. Both versions use 768³ TSDF fusion by default. v1.1 applies [SelfFence](https://arxiv.org/abs/2612.38340) to reject grazing views and inconsistent normals. Run `GG_SELFFENCE=0 ./sprint scan24` for v1.0 at the same resolution. [Benchmark instructions](benchmarks/README.md)

## Citation

If you use Instant2DGS in your research, please cite this software:

```bibtex
@misc{ren2026instant2dgs,
  author  = {Ren, Kerui},
  title   = {{Instant2DGS}: Fast Multi-View Surface Reconstruction via {2D} Gaussian Splatting},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/cskrren/Instant2DGS}
}
```

## Contact

For questions or collaboration, contact Kerui Ren at [renkerui@sjtu.edu.cn](mailto:renkerui@sjtu.edu.cn).

## Credits and license

Instant2DGS combines [InstantGS](https://github.com/jonggul2/InstantGS) training, [2D Gaussian Splatting](https://surfsplatting.github.io/), [GGGS](https://baowenz.github.io/geometry_grounded_gaussian_splatting/) refinement and CUDA TSDF fusion.

The core uses [Apache 2.0](LICENSE). The [GGGS license](refinement/LICENSE.md) limits the refinement code and generated kernels to non-commercial research and evaluation. [Attribution](NOTICE) · [Citation metadata](CITATION.cff)
