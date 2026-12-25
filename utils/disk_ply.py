"""Shared schema for compact InstantGS disks and float 2DGS files."""

from utils.ply_utils import VERTEX_ELEMENT, read_ply


SH_REST_EXPONENT = "f_rest_exponent"
BLOCK_SIZE = 32


def disk_attributes(rest_values):
    xyz = ["x", "y", "z"]
    dc = [f"f_dc_{i}" for i in range(3)]
    rest = [f"f_rest_{i}" for i in range(rest_values)]
    scales = ["scale_0", "scale_1"]
    rotations = [f"rot_{i}" for i in range(4)]
    return xyz, dc, rest, ["opacity"], scales, rotations


def ply_columns(records, names, path, element, allowed):
    columns = []
    dtype = None
    for name in names:
        actual, offset = records.dtype.fields.get(name, (None, 0))
        if actual is None or actual.str not in allowed or (dtype is not None and actual != dtype):
            expected = " or ".join("all float32" if code == "<f4" else "all signed bytes" for code in allowed)
            raise ValueError(f"{path}: {element} {names[0]}..{names[-1]} must be {expected}, "
                             f"got {name} {actual or 'missing'}")
        dtype = actual
        columns.extend(range(offset, offset + dtype.itemsize))
    return columns, dtype.str


def read_disk_ply(path, rest_values):
    elements = read_ply(path)
    vertex = elements[VERTEX_ELEMENT]
    groups = disk_attributes(rest_values)
    rest, scales = groups[2], groups[4]
    actual = sorted(name for name in vertex.dtype.names if name.startswith("scale_"))
    if actual != scales:
        raise ValueError(f"{path}: 2DGS requires exactly scale_0 and scale_1, got {actual}")
    properties = [ply_columns(vertex, names, path, VERTEX_ELEMENT, ("<f4", "|i1") if names is rest else ("<f4",))
                  for names in groups]
    exponents = elements.get(SH_REST_EXPONENT)
    offsets = []
    if properties[2][1] == "|i1":
        expected = (len(vertex) + BLOCK_SIZE - 1) // BLOCK_SIZE
        if exponents is None or len(exponents) != expected:
            raise ValueError(f"{path}: {SH_REST_EXPONENT} must have {expected} rows for signed byte SH codes")
        offsets, _ = ply_columns(exponents, rest, path, SH_REST_EXPONENT, ("|i1",))
    elif exponents is not None:
        raise ValueError(f"{path}: float SH coefficients cannot have {SH_REST_EXPONENT}")
    return vertex, properties, exponents, offsets
