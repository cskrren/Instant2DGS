"""CPU checks for compact PLY validation and 2DGS float export."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_2dgs import export_2dgs
from utils.disk_ply import SH_REST_EXPONENT, disk_attributes, read_disk_ply
from utils.ply_utils import write_ply


def check(directory):
    source = directory / "source.ply"
    groups = disk_attributes(45)
    rest = groups[2]
    dtype = np.dtype([(name, "|i1" if group is rest else "<f4") for group in groups for name in group])
    assert dtype.itemsize == 97
    rng = np.random.default_rng(42)
    # Also exercise the final partial block of a multi-batch conversion.
    for n in (1, 31, 32, 33, 32779):
        vertices = np.empty(n, dtype)
        exponents = np.empty((n + 31) // 32, [(name, "|i1") for name in rest])
        for name in vertices.dtype.names:
            if name in rest:
                vertices[name] = rng.integers(-127, 128, n)
                exponents[name] = rng.integers(-126, 1, len(exponents))
            else:
                vertices[name] = rng.normal(size=n)
        write_ply(source, [("vertex", vertices), (SH_REST_EXPONENT, exponents)])
        _, groups_bytes, _, offsets = read_disk_ply(source, 45)
        assert [i for group, _ in groups_bytes for i in group] == list(range(97))
        assert offsets == list(range(45))
        dest = directory / f"out_{n}.ply"
        assert export_2dgs(source, dest) == n
        result, _, exp, _ = read_disk_ply(dest, 45)
        assert exp is None and result.dtype.itemsize == 244
        for name in ("nx", "ny", "nz"):
            assert not result[name].any()
        for name in vertices.dtype.names:
            expected = vertices[name]
            if name in rest:
                expected = np.ldexp(expected.astype(np.float32), exponents[name][np.arange(n) // 32])
            np.testing.assert_array_equal(result[name], expected)

    three_axes = np.zeros(1, dtype.descr + [("scale_2", "<f4")])
    for invalid in ([("vertex", three_axes)], [("vertex", vertices)],
                    [("vertex", vertices), (SH_REST_EXPONENT, exponents[:-1])]):
        write_ply(source, invalid)
        try:
            read_disk_ply(source, 45)
        except ValueError:
            continue
        raise AssertionError("accepted malformed disk PLY")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
    print("Compact and float 2DGS PLY checks passed")
