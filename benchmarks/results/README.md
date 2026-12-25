# Matched views

[Results](../../README.md#results) · [Evaluation protocol](../README.md) · Click a preview to open the full WebP sheet.

- Mip-NeRF 360 — [scene scores](mip360.csv) · [per-view scores](per_view.csv) · [training](mip360_training.csv)
- CUDA mesh extraction — [idle at launch](mesh_idle.csv) · [shared](mesh.csv) · [every run](mesh_runs.csv)
- DTU — [geometry](dtu.csv) · [timing](dtu_timings.csv) · [every CUDA run](dtu_runs.csv)

## Mip-NeRF 360

Each comparison uses the first sorted test camera. The top row shows the complete view. The bottom row shows the same 512 × 256 center crop in each column.

### Bicycle · _DSC8679

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Bicycle matched views](../../assets/bicycle.webp)](../../assets/bicycle.webp)

### Flowers · _DSC9040

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Flowers matched views](../../assets/flowers.webp)](../../assets/flowers.webp)

### Garden · DSC07956

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Garden matched views](../../assets/garden.webp)](../../assets/garden.webp)

### Stump · _DSC9213

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Stump matched views](../../assets/stump.webp)](../../assets/stump.webp)

### Treehill · _DSC8874

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Treehill matched views](../../assets/treehill.webp)](../../assets/treehill.webp)

### Room · DSCF4667

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Room matched views](../../assets/room.webp)](../../assets/room.webp)

### Counter · DSCF5857

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Counter matched views](../../assets/counter.webp)](../../assets/counter.webp)

### Kitchen · DSCF0656

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Kitchen matched views](../../assets/kitchen.webp)](../../assets/kitchen.webp)

### Bonsai · DSCF5565

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Bonsai matched views](../../assets/bonsai.webp)](../../assets/bonsai.webp)

## DTU

Camera 23, after mask culling. Left to right, original 2DGS with Open3D, Instant2DGS with Open3D, Instant2DGS with CUDA.

### Scan 24

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 24 matched triangles](../../assets/scan24.webp)](../../assets/scan24.webp)

### Scan 37

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 37 matched triangles](../../assets/scan37.webp)](../../assets/scan37.webp)

### Scan 40

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 40 matched triangles](../../assets/scan40.webp)](../../assets/scan40.webp)

### Scan 55

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 55 matched triangles](../../assets/scan55.webp)](../../assets/scan55.webp)

### Scan 63

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 63 matched triangles](../../assets/scan63.webp)](../../assets/scan63.webp)

### Scan 65

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 65 matched triangles](../../assets/scan65.webp)](../../assets/scan65.webp)

### Scan 69

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 69 matched triangles](../../assets/scan69.webp)](../../assets/scan69.webp)

### Scan 83

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 83 matched triangles](../../assets/scan83.webp)](../../assets/scan83.webp)

### Scan 97

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 97 matched triangles](../../assets/scan97.webp)](../../assets/scan97.webp)

### Scan 105

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 105 matched triangles](../../assets/scan105.webp)](../../assets/scan105.webp)

### Scan 106

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 106 matched triangles](../../assets/scan106.webp)](../../assets/scan106.webp)

### Scan 110

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 110 matched triangles](../../assets/scan110.webp)](../../assets/scan110.webp)

### Scan 114

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 114 matched triangles](../../assets/scan114.webp)](../../assets/scan114.webp)

### Scan 118

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 118 matched triangles](../../assets/scan118.webp)](../../assets/scan118.webp)

### Scan 122

2DGS | Instant2DGS with Open3D | Instant2DGS with CUDA

[![Scan 122 matched triangles](../../assets/scan122.webp)](../../assets/scan122.webp)

## Tanks and Temples · supplementary RGB

First held-out camera, with a native 512 × 256 center crop. This uses the 3DGS RGB subset.

[Scene metrics](tnt_rgb.csv) · [Per-view scores](tnt_per_view.csv) · [Training](tnt_training.csv)

### Truck · 000001

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Truck matched views](../../assets/truck.webp)](../../assets/truck.webp)

### Train · 00001

Ground truth | 2DGS | Instant2DGS Default | Instant2DGS Quality

[![Train matched views](../../assets/train.webp)](../../assets/train.webp)
