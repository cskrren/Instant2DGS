"""Expand an InstantGS disk PLY to the all-float, degree-3 2DGS layout."""

import argparse
from pathlib import Path

import numpy as np

from utils.disk_ply import BLOCK_SIZE, disk_attributes, read_disk_ply
from utils.ply_utils import VERTEX_ELEMENT, write_ply


SH_REST_VALUES = 45


def export_2dgs(source, destination):
    vertex, _, exponents, _ = read_disk_ply(source, SH_REST_VALUES)
    xyz, dc, rest, opacity, scales, rotations = disk_attributes(SH_REST_VALUES)
    # Standard 2DGS stores zero normal placeholders and derives normals from rotations.
    fields = xyz + ["nx", "ny", "nz"] + dc + rest + opacity + scales + rotations
    output = np.zeros(len(vertex), dtype=[(name, "<f4") for name in fields])
    # Work in whole exponent blocks to keep the input and output columns cache-local.
    batch = 1024 * BLOCK_SIZE
    for start in range(0, len(vertex), batch):
        src, dst = vertex[start:start + batch], output[start:start + batch]
        for name in xyz + dc + opacity + scales + rotations:
            dst[name] = src[name]
        if exponents is None:
            for name in rest:
                dst[name] = src[name]
            continue
        block = exponents[start // BLOCK_SIZE:(start + batch) // BLOCK_SIZE]
        for name in rest:
            if np.any(block[name] < -126):
                raise ValueError(f"{source}: {name} has an exponent below -126")
            exp = np.repeat(block[name], BLOCK_SIZE)[:len(src)]
            np.ldexp(src[name], exp, out=dst[name], dtype=np.float32)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_ply(destination, [(VERTEX_ELEMENT, output)], create_only=True)
    return len(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="new output PLY path")
    args = parser.parse_args()
    count = export_2dgs(args.source, args.destination)
    print(f"Exported {count} disks to {args.destination}")
