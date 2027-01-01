#!/usr/bin/env bash
# Build a Tarnik engine stamped with its build identity:
#   tarnik-<VERSION>-<short HEAD>[-dirty]
# e.g. tarnik-0.5.0-rc.1-754cbb6
# VERSION is the single version source (repo-root VERSION file).
#
#   tools/build_iq.sh                  # IQ engine   -> ./qwen4_fast_iq  (sm_86)
#   tools/build_iq.sh --blackwell      # Blackwell   -> ./qwen4_fast     (sm_120a)
#   tools/build_iq.sh --rust-host      # opt-in Host -> rust/target/release/
#   tools/build_iq.sh /tmp/engine      # custom output path
# Tarnik modification: optional Linux Rust Host and explicit Blackwell targets.
# CUDA 13.5 with --blackwell: set NVCC=nvcc and ARCH=sm_120f or ARCH=sm_121a.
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
rust_host=0
out=""
for arg in "$@"; do
    case "$arg" in
        -b|--blackwell) engine=blackwell ;;
        --rust-host) rust_host=1 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) out="$arg" ;;
    esac
done

if [ "$engine" = blackwell ]; then
    src=csrc/engine.cu
    lib=-lcublasLt
    arch="${ARCH:-sm_120a}"
    extra=(-Xcompiler -fopenmp)
    name=qwen4_fast
else
    src=csrc/engine_iq.cu
    lib=-lcublas
    arch="${ARCH:-sm_86}"
    extra=()
    # Independent #44 experiments: shared gate=1, embedding=2, convolution=4, SwiGLU=8.
    if [[ -n ${TARNIK_IQ_FUSIONS:-} ]]; then
        [[ $TARNIK_IQ_FUSIONS =~ ^([0-9]|1[0-5])$ ]] || { echo "Expected fusion mask 0..15" >&2; exit 2; }
        extra+=("-DTARNIK_IQ_FUSIONS=$TARNIK_IQ_FUSIONS")
    fi
    name=qwen4_fast_iq
fi

# CUDA 13 adds generic PTX for -arch, which cannot encode block-scaled MMA.
# Request just the selected cubin. Older toolkits reject unknown targets.
codegen="-arch=$arch"
case "$engine:$arch" in
    *:sm_120a|blackwell:sm_120f|blackwell:sm_121a)
        codegen="-gencode=arch=compute_${arch#sm_},code=$arch" ;;
esac
version=$(bash tools/build_version.sh)
host_libs=()
if (( rust_host )); then
    target="${CARGO_TARGET_DIR:-rust/target}"
    cargo build --release --locked --manifest-path rust/Cargo.toml --target-dir "$target" -p tarnik-host
    extra+=(-DTARNIK_RUST_HOST)
    host_libs=("$target/release/libtarnik_host.a" -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc)
    name="$target/release/$name"
    if [[ -e .git && $version != *-dirty ]] && ! git diff --quiet HEAD -- rust/host rust/hostio rust/Cargo.{toml,lock}; then
        version+=-dirty
    fi
    version+=-rust-host
fi
[ -n "$out" ] || out="$name"

# Tarnik modification: report the full revision separately from the legacy banner.
if [[ $engine == iq ]]; then
    if [[ -e .git ]]; then
        revision=$(git rev-parse HEAD)
        dirty=false
        [[ $version != *-dirty* ]] || dirty=true
        extra+=("-DTARNIK_GIT_DIRTY=\"$dirty\"")
    else
        revision=${GITHUB_SHA:-}
    fi
    if [[ $revision =~ ^[a-f0-9]{40}$ && $version == *-"${revision:0:7}"* ]]; then
        extra+=("-DTARNIK_GIT_COMMIT=\"$revision\"")
    fi
fi

echo "[build] $src -> $out (arch=$arch)"
echo "[build] version=$version"
"$NVCC" -ccbin "$CCBIN" -O3 -std=c++17 --use_fast_math -Icsrc \
    "$codegen" -DQWEN4_BUILD_VERSION="\"$version\"" \
    "${extra[@]}" "$src" -o "$out" "$lib" "${host_libs[@]}"
echo "[build] done: $out"
