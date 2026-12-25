"""Mesh settings shared by train.py --mesh and standalone checkpoint export."""
from argparse import SUPPRESS
import math


# Resolution along each axis and TSDF truncation distance in voxels.
MESH_PRESETS = {"A": (384, 5.), "B": (768, 8.), "C": (1024, 5.), "D": (1024, 40./3)}


def depth_patch_size(width, height, patch=None):
    """Choose finer patches for smaller images, or honor an explicit override."""
    if patch is not None:
        if patch not in (16, 32):
            raise ValueError("Expected depth patch size 16 or 32")
        return patch
    return 16 if width * height <= 1280 * 960 else 32


def add_mesh_arguments(parser, *, training=False):
    def flag(name):
        return "--mesh_" + name if training else "--" + name.replace("_", "-")

    group = parser.add_argument_group("Mesh export")
    group.add_argument(flag("preset"), type=str.upper, choices=tuple(MESH_PRESETS), default="B",
                       help="Resolution/truncation in voxels: A 384/5, B 768/8 (default), C 1024/5, D 1024/13.33")
    group.add_argument(flag("resolution"), type=int, default=SUPPRESS,
                       help="Override preset resolution (multiple of 8 in [8,1024])")
    group.add_argument(flag("trunc_voxels"), type=float, default=SUPPRESS,
                       help="Override preset TSDF truncation distance in voxels")
    group.add_argument(flag("depth"), choices=["median", "expected"], default="median",
                       help="Depth used for fusion (default: median)")
    group.add_argument(flag("renderer"), choices=["native", "reference"], default="native")
    group.add_argument(flag("lanes"), type=int, choices=range(5), default=3,
                       help="Native median renderer CUDA streams (default 3, 0 for synchronous)")
    group.add_argument(flag("patch"), type=int, choices=(16, 32),
                       help="TSDF depth patch width in pixels (default 16 up to 1280x960 pixels, else 32)")
    group.add_argument(flag("views"), type=int, default=0, help="Evenly spaced training views, 0 for all")


def resolve_mesh_arguments(parser, args, *, training=False):
    # Apply presets only after parsing so explicit settings win in any argument order.
    prefix = "mesh_" if training else ""
    values = vars(args)
    grid, band = MESH_PRESETS[values[prefix + "preset"]]
    resolution = values.setdefault(prefix + "resolution", grid)
    trunc = values.setdefault(prefix + "trunc_voxels", band)
    if resolution % 8 or not 8 <= resolution <= 1024:
        parser.error("Mesh resolution must be a multiple of 8 in [8,1024]")
    if not math.isfinite(trunc) or trunc <= 0:
        parser.error("Mesh truncation distance must be finite and positive")
    if values[prefix + "views"] < 0:
        parser.error("Mesh view count must be nonnegative")
