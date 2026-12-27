# DTU · Instant2DGS v1.0 and v1.1 at 768³

[Comparison by scan](comparison.csv) · [Timing samples and mesh hashes](timings.csv) · [Matched views](../../../README.md#matched-views) · [Run instructions](../../README.md)

Each of the 15 scans contributes equally. The [original 2DGS rows](../v1/comparison.csv) are unchanged. The [v1.0 video and gallery](../v1/README.md) document the original 512³ release; the v1.0 row here uses the unfiltered path at **768³**.

v1.1 lowered mean Chamfer by **8.3%** relative to v1.0 and improved 14 of 15 scans. Mesh-to-scan distance decreased, while scan-to-mesh distance increased. Scan 106 was the exception for Chamfer (0.4948 → 0.5139 mm).

## Measurement protocol

- **Paired meshes.** Each scan used a single 640-step initialization and 800 refinement updates (seed 42). Both versions used the same state, cameras, half-resolution RGB-D, 2.048-unit volume and four-voxel truncation. We checked RGB and depth for bitwise equality before masking. v1.1 used `zfullx1` and dual-axis SelfFence; v1.0 used `vmapx1` without filtering.
- **Geometry.** We retained the largest connected triangle component, culled against DTU masks dilated by 24 pixels and restored millimeters. A NumPy/SciPy CPU implementation sampled and thinned the surface at 0.2 mm (seed 0), applied the observation mask and ground plane, and averaged the two directed distances below 20 mm. Sampling order can differ from the [reference evaluator](../../score_dtu.py). An archived Scan 65 mesh scored 0.57265 mm here versus 0.57260 mm with the reference.
- **Timing.** Training is initialization plus refinement. Mesh time is the median of nine runs after three warmups, including rendering, masking, fusion and extraction. We measured v1.1 first. Setup, capture, geometry transfer, packing, file I/O and scoring are excluded. The separate `through_write_s` field is one export through PLY close, without fsync. Stage medians need not sum to the total.
- **Hardware.** Instant2DGS ran on a shared NVIDIA H20G with up to three concurrent scans, PyTorch 2.7.1+cu128, CUDA 12.9 and `GG_PRIORITY=0`. For NVRTC compatibility the evaluation copy expanded the upstream three-factor scale product into two multiplications. Original 2DGS used an L20D and CPU Open3D fusion. GPU load varied; these are not controlled cross-device speedups.

The images reuse the [recorded cameras and crops](../v1/views.json) and original 2DGS renders. The new meshes use flat triangle normals with the same camera-space lights, without smoothing.
