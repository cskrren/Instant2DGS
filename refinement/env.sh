#!/usr/bin/env bash
# Resolve overrides before changing directory so callers can use relative paths.
export A="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export IG2_ROOT="$(dirname "$A")"
absolute_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}
export GGGS_ROOT="$(absolute_path "${GGGS_ROOT:-$A/official}")"
export DTU="$(absolute_path "${DTU:-$IG2_ROOT/data/DTU}")"
export DTU_GT="$(absolute_path "${DTU_GT:-$IG2_ROOT/data/DTU_Official}")"
export REF="$(absolute_path "${REF:-$IG2_ROOT/external/2d-gaussian-splatting}")"
export SPRINT_OUT="$(absolute_path "${SPRINT_OUT:-$IG2_ROOT/output/sprint}")"
if [[ -n ${GG_DISKS:-} ]]; then export GG_DISKS="$(absolute_path "$GG_DISKS")"; fi
unset -f absolute_path
export PYTHONPATH="$A/deps/knn${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
cd "$A"
