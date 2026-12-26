#!/usr/bin/env bash
# Build a Tarnik engine stamped with its build identity:
#   tarnik-<VERSION>-<short HEAD>[-dirty]
# e.g. tarnik-0.5.0-rc.1-754cbb6
# VERSION is the single version source (repo-root VERSION file).
#
#   tools/build_iq.sh                  # IQ engine   -> ./qwen4_fast_iq  (sm_86)
#   tools/build_iq.sh --blackwell      # Blackwell   -> ./qwen4_fast     (sm_120a)
#   tools/build_iq.sh /tmp/engine      # custom output path
#
# Overrides: QWEN4_FORK_OWNER (legacy stamp prefix), NVCC, CCBIN, ARCH.
# Binary names qwen4_fast_iq / qwen4_fast are kept as legacy compatibility
# entries; the product brand is Tarnik (see VERSION / README).
# A plain nvcc build without -DQWEN4_BUILD_VERSION reports "unknown", never a
# stale version, so the stamp cannot lie about what a binary was built from.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

NVCC="${NVCC:-/opt/cuda-12.8/bin/nvcc}"
CCBIN="${CCBIN:-/usr/bin/g++-13}"

engine=iq
out=""
for arg in "$@"; do
    case "$arg" in
        -b|--blackwell) engine=blackwell ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) out="$arg" ;;
    esac
done

if [ "$engine" = blackwell ]; then
    src=csrc/engine.cu
    lib=-lcublasLt
    arch="${ARCH:-sm_120a}"
    extra=(-Xcompiler -fopenmp)
    [ -n "$out" ] || out=qwen4_fast
else
    src=csrc/engine_iq.cu
    lib=-lcublas
    arch="${ARCH:-sm_86}"
    extra=()
    [ -n "$out" ] || out=qwen4_fast_iq
fi

version=$(bash tools/build_version.sh)

echo "[build] $src -> $out (arch=$arch)"
echo "[build] version=$version"
"$NVCC" -ccbin "$CCBIN" -O3 -std=c++17 --use_fast_math -Icsrc \
    -arch="$arch" -DQWEN4_BUILD_VERSION="\"$version\"" \
    "${extra[@]}" "$src" -o "$out" "$lib"
echo "[build] done: $out"
