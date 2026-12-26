#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash tests/check_exlr8_tiles.sh [--cpu-only | --gpu] [path/to/nvcc ...]
# Default: test the host core and compile CUDA objects without running them.
set -euo pipefail

mode=compile
case ${1:-} in
    --cpu-only|--gpu) mode=$1; shift ;;
esac
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/host" "$tmp/workspace" "$tmp/tiles.o" "$tmp/device"; rmdir -- "$tmp"' EXIT

verify_tiles() {
    local -a features=()
    if [[ $2 == 0 || -n ${TARNIK_EXLR8_CUDA_SM:-} ]]; then
        features=(--features native-projection)
    fi
    TARNIK_EXLR8_PROBE=$1 TARNIK_EXLR8_TEST_GPU=$2 \
        cargo test --locked --offline --manifest-path rust/exlr8/Cargo.toml "${features[@]}" \
            --test cuda_tiles --test projection -- --ignored --exact decode_tiles projection_parity --nocapture
}

cxx=${CXX:-c++}
"$cxx" -std=c++17 -O2 -pthread -Wall -Wextra -Werror tests/exlr8_workspace.cpp -o "$tmp/workspace"
"$tmp/workspace"
"$cxx" -x c++ -std=c++17 -O2 -Wall -Wextra -Werror tests/exlr8_tiles.cu -o "$tmp/host"
(unset TARNIK_EXLR8_CUDA_SM; verify_tiles "$tmp/host" 0)
if [[ $mode == --cpu-only ]]; then exit 0; fi

if (( !$# )); then set -- nvcc; fi
flags=(-std=c++17 -O3 --use_fast_math -ccbin "$cxx")
for sm in 80 86 89 90 100 120; do
    flags+=(-gencode "arch=compute_$sm,code=sm_$sm")
done
for compiler in "$@"; do
    "$compiler" --version
    "$compiler" "${flags[@]}" -c tests/exlr8_tiles.cu -o "$tmp/tiles.o"
    dump=$(dirname "$(command -v "$compiler")")/cuobjdump
    if [[ -x $dump ]]; then "$dump" --dump-resource-usage "$tmp/tiles.o"; fi
    if [[ $mode == --gpu ]]; then
        "$compiler" -ccbin "$cxx" "$tmp/tiles.o" -o "$tmp/device"
        NVCC=$compiler CXX=$cxx verify_tiles "$tmp/device" 1
    fi
done
