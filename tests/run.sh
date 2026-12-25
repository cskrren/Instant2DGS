#!/usr/bin/env bash
# CPU checks require a C++17 compiler, Python 3.10+ and NumPy.
set -euo pipefail
cd "$(dirname "$0")/.."
for test in disk_projection disk_sample disk_ply disk_probes mesh_options mesh_geometry; do
    python "tests/check_$test.py"
done
if [[ $# -gt 0 ]]; then
    python tests/check_mesh_fusion.py
    python tests/check_disk_pairs.py -m "$1"
    python tests/check_mesh_direct.py -m "$1"
fi
