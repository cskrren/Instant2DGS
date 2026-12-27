# Instant2DGS releases

## v1.0

The four changes tested together as Sprint V7 fused (`v7f`) are the default for fixed-count direct refinement. Rebuild with `bash refinement/build.sh` when upgrading from v0.x. New builds include the two-queue rasterizer, the fixed-count backward pass, indexed NCC and fused Adam. Run `GG_LEGACY=1 ./sprint scan24` for the previous default. Start each path with fresh optimizer state: the packed moment layout differs.

[DTU scores, timing protocol and visual comparisons](benchmarks/results/v1/README.md)

## v0.x

Earlier source snapshots are tagged at their original commits. Sprint V-numbers in historical logs are experiment identifiers, not major release numbers.

| Tag | Source snapshot |
| --- | --- |
| v0.6 | Sprint V6, including the V5 production path and ordered diagnostics |
| v0.3 | Complete disk-model DTU comparison and Truck / Train renders |
| v0.2 | Nine Mip-NeRF 360 scenes, CUDA timings and interim DTU results |
| v0.1 | Initial disk training, mesh extraction and evaluation tools |

Sprint V4 (v0.4), V5 (v0.5) and the unaccelerated V7 control (v0.7) are experimental configurations without separate commits on main. Their original labels remain in the [archive](benchmarks/results/README.md) and the [paired measurements](benchmarks/results/v1/scenes.csv).
