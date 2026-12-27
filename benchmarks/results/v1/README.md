# Instant2DGS v1.0 vs. original 2DGS

[Project](../../../README.md) · [Video](../../../assets/v1/Instant2DGS.mp4) · [Per-scan comparison](comparison.csv) · [Reproduction](../../README.md)

## Measurement protocol

We averaged the 15 DTU scans equally. Chamfer is the mean of mesh-to-scan and scan-to-mesh distances after the original 2DGS mask and distance evaluation (seed 0). Instant2DGS had lower Chamfer on 14 scans; original 2DGS had lower Chamfer on Scan 40.

- **Training:** The video compares the original 30,000-step loop with 2D initialization plus 800 GGGS updates. Both used shared NVIDIA L20D GPUs under different loads. The overlay shows per-scan times; the final frame averages all 15 scans.
- **Mesh:** Original 2DGS rendered RGB-D on an idle L20D and fused it with Open3D on CPU. Instant2DGS rendered continuous median depth and fused a 512³ TSDF on a shared L20D. These are separate measurements, not a controlled speedup test.
- **Instant2DGS total:** Each round counts initialization, the median of three reset refinements, geometry transfer and the median of five mesh extractions after two warmups. We took the median of four rounds per scan. Stage medians need not sum to the total. Setup, graph capture, warmup, file I/O, filtering and scoring are excluded.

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
