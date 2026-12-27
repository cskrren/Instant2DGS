#!/usr/bin/env bash
# Generate, compile and verify against one visible GPU before installing locally.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export MAX_JOBS=${MAX_JOBS:-4}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export JOINT=1
unset DENSE_VARIANTS GG_SCHEDULE GG_TIED GG_DIRECT DUMP_RAYS CHECK_RAYS CHECK_CROP
unset GG_FORWARD_MAPS GG_COMPACT_MAPS GG_FROZEN GG_STRIDE
mkdir -p log deps

work=$(mktemp -d "${TMPDIR:-/tmp}/sprint.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
sources="$work/src"
stage="$work/verify"
mkdir -p "$stage/deps/knn/simple_knn"
args=("$GGGS_ROOT" "$sources")
if [[ ${ORDERED:-0} == 1 ]]; then args+=(--ordered); fi
python patches/generate.py "${args[@]}"

# Support both a system toolkit and the conda-forge targets layout.
if [[ -z ${CUDA_HOME:-} ]]; then
    CUDA_HOME=$(python -c 'from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME or "")')
fi
export CUDA_HOME
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "Set CUDA_HOME to the CUDA toolkit directory with bin/nvcc." >&2
    exit 1
fi
arch=$(python -c 'import torch; print("sm_%d%d" % torch.cuda.get_device_capability())')
target="$CUDA_HOME/targets/x86_64-linux"
export CUDA_INC_PATH=${CUDA_INC_PATH:-$target/include}
export PATH="$CUDA_HOME/bin:$PATH"
ncc="$sources/submodules/warp-patch-ncc/cuda_warp_patch_ncc"
cuda=("$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --use_fast_math -arch="$arch" -Xcompiler=-fPIC
      -shared -I. "-I$ncc")
if [[ -n ${CXX:-} ]]; then cuda+=(-ccbin "$CXX"); fi
printf '#include "hot.cu"\n#include "joint.cuh"\n' > "$work/joint.cu"
"${cuda[@]}" "$work/joint.cu" -o "$stage/libjoint.so"
"${cuda[@]}" adam_v7.cu -o "$stage/libadam_v7.so"
python make_ncc_v7.py "$work/indexed_v7.cuh" "$sources"
printf '#include "ncc_v7.cuh"\n' > "$work/indexed.cu"
"${cuda[@]}" -I"$work" "$work/indexed.cu" -o "$stage/libncc_v7.so"
"${cuda[@]}" disk_step.cu -o "$stage/libdisk.so"
"${CXX:-g++}" -std=c++17 -fPIC -shared -O3 -I"$CUDA_HOME/include" -I"$target/include" \
    view_priority.cpp -L"$CUDA_HOME/lib64/stubs" -L"$CUDA_HOME/lib/stubs" \
    -L"$target/lib/stubs" -lcuda -o "$stage/libview_priority.so"
if [[ ${ORDERED:-0} == 1 ]]; then
    "${cuda[@]}" "$sources/ordered.cu" -o "$stage/libordered_normals_v6.so"
fi

compile_extension() {
    local path=$1 log_file="$A/log/build_$2.txt"
    echo "Building $2 (log $log_file)"
    (cd "$path" && python setup.py build_ext --inplace) > "$log_file" 2>&1 || {
        tail -40 "$log_file" >&2
        return 1
    }
}

compile_extension "$sources/submodules/simple-knn" knn
cp "$sources"/submodules/simple-knn/simple_knn/_C.*so "$stage/deps/knn/simple_knn/"
touch "$stage/deps/knn/simple_knn/__init__.py"
while read -r key; do
    compile_extension "$sources/$key" "$key"
    dst="$stage/capture$key/diff_gaussian_rasterization"
    mkdir -p "$dst"
    cp "$sources/$key"/diff_gaussian_rasterization/{__init__.py,_C.*so} "$dst/"
done < "$sources/variants.txt"

# Exercise the new binaries in isolation, including when updating an older build.
cp check_*.py ncc_v7.py refine.py joint.py direct_vjp.py pipeline_views.py "$stage/"
(
    cd "$stage"
    export PYTHONPATH="$stage/deps/knn:$PYTHONPATH"
    python check_joint.py
    python check_adam_v7.py
    python check_ncc_v7.py
    python check_disk.py "$stage/libdisk.so"
    while read -r key; do
        export SPLITS="$key" GG_FROZEN=0
        if [[ $key == *fixed* || $key == zbothx2 ]]; then export GG_FROZEN=1; fi
        if [[ $key == *x2 ]]; then
            CHECK_CROP=1 python check_fast.py
        else
            python check_fast.py
        fi
    done < "$sources/variants.txt"
    GG_FROZEN=0 SPLITS=zfastx2 python check_direct.py
    GG_FROZEN=1 SPLITS=zfixedx2 python check_direct.py
    GG_FROZEN=1 SPLITS=zbothx2 python check_direct.py
    python check_frozen.py
    if [[ ${ORDERED:-0} == 1 ]]; then
        python check_ordered.py "$stage/libordered_normals_v6.so"
        for pair in zfastx2:zordx2 zfixedx2:zordfixedx2; do
            if [[ $pair == *fixed* ]]; then export GG_FROZEN=1; else export GG_FROZEN=0; fi
            DUMP_RAYS="$work/reference.pt" SPLITS=${pair%:*} python check_fast.py
            CHECK_RAYS="$work/reference.pt" SPLITS=${pair#*:} python check_fast.py
        done
    fi
) | tee "$A/log/build_checks.txt"

# Use fresh directories so Python cannot pick up a stale extension for a different ABI.
install_dir() {
    local name=$1
    if [[ -e "$A/$name" ]]; then
        mv "$A/$name" "$work/previous-${name##*/}"
    fi
    mv "$stage/$name" "$A/$name"
}
install_dir deps/knn
while read -r key; do install_dir "capture$key"; done < "$sources/variants.txt"
mv "$stage"/*.so "$A/"
echo "Verified and installed Sprint extensions for $arch"
