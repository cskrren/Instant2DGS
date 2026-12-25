"""CPU checks for shared mesh presets, overrides, bounds and multiple training jobs."""
from argparse import ArgumentParser
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arguments import add_scene_arguments, parse_scene_jobs
from mesh_options import add_mesh_arguments, depth_patch_size, resolve_mesh_arguments


def check(training):
    parser = ArgumentParser(allow_abbrev=False)
    if training:
        add_scene_arguments(parser, training=True)
    add_mesh_arguments(parser, training=training)

    def arguments(*flags):
        if training:
            flags = ["--mesh_" + s[2:].replace("-", "_") if s.startswith("--") else s for s in flags]
        args = parser.parse_args(flags)
        resolve_mesh_arguments(parser, args, training=training)
        return args

    def parse(*flags):
        args = arguments(*flags)
        return tuple(getattr(args, ("mesh_" if training else "") + name)
                     for name in ("preset", "resolution", "trunc_voxels", "depth", "renderer", "views"))

    prefix = "mesh_" if training else ""
    assert getattr(arguments(), prefix + "lanes") == 3
    assert getattr(arguments(), prefix + "patch") is None
    assert getattr(arguments("--lanes", "0"), prefix + "lanes") == 0
    assert getattr(arguments("--patch", "16"), prefix + "patch") == 16
    assert parse() == ("B", 768, 8., "median", "native", 0)
    for key, n, band in [("A", 384, 5.), ("B", 768, 8.), ("C", 1024, 5.), ("D", 1024, 40./3)]:
        assert parse("--preset", key) == (key, n, band, "median", "native", 0)
    assert parse("--resolution", "8", "--preset", "d") == ("D", 8, 40./3, "median", "native", 0)
    assert parse("--preset", "C", "--trunc-voxels", "6.5") == ("C", 1024, 6.5, "median", "native", 0)
    assert parse("--depth", "expected", "--resolution", "384", "--trunc-voxels", "5",
                 "--renderer", "reference", "--views", "12") == ("B", 384, 5., "expected", "reference", 12)
    for flag, value in [("--lanes", "5"), ("--lanes", "-1"), ("--patch", "24"),
                        ("--preset", "E"), ("--resolution", "0"), ("--resolution", "513"),
                        ("--resolution", "1032"), ("--trunc-voxels", "nan"), ("--trunc-voxels", "inf"),
                        ("--trunc-voxels", "0"), ("--trunc-voxels", "-0.1"), ("--views", "-1"), ("--depth", "foo")]:
        with redirect_stderr(StringIO()):
            try:
                parse(flag, value)
            except SystemExit as error:
                assert error.code == 2
            else:
                raise AssertionError((flag, value))

    if training:
        jobs = parse_scene_jobs(parser, ["--scene", "-r", "2", "--mesh_preset", "C", "--scene", "--mesh_depth", "expected"],
                                parse=ArgumentParser.parse_args, check=lambda jobs: None)
        for job in jobs:
            resolve_mesh_arguments(parser, job, training=True)
        assert [(j.resolution, j.mesh_resolution, j.mesh_depth) for j in jobs] == [(2, 1024, "median"), (-1, 768, "expected")]


if __name__ == "__main__":
    assert depth_patch_size(1237, 822) == 16
    assert depth_patch_size(1559, 1039) == 32
    assert depth_patch_size(1559, 1039, 16) == 16
    assert depth_patch_size(1237, 822, 32) == 32
    check(False)
    check(True)
    print("Standalone and training mesh options passed")
