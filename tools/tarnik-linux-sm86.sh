#!/usr/bin/env bash
# Tarnik Community 0.6.1, Apache-2.0. Run from the matching source root.
set -euo pipefail
if [[ ! -f VERSION || ! -f rust/Cargo.lock || $(<VERSION) != 0.6.1 ]]; then
    echo 'Run this helper from the Tarnik 0.6.1 source root.' >&2
    exit 1
fi
bin=rust/target/release
case ${1:-} in
    build)
        export ARCH=sm_86 CARGO_TARGET_DIR="$PWD/rust/target"
        cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server -p tarnik-cli
        bash tools/build_iq.sh --rust-host "$bin/qwen4_fast_iq.new"
        "$bin/tarnik" --version
        "$bin/tarnik-server" --version
        "$bin/qwen4_fast_iq.new" --version
        LC_ALL=C grep -aqF -- 'GEN_S' "$bin/qwen4_fast_iq.new"
        mv -f "$bin/qwen4_fast_iq.new" "$bin/qwen4_fast_iq"
        cp VERSION "$bin/.tarnik-sm86.new"
        mv -f "$bin/.tarnik-sm86.new" "$bin/.tarnik-sm86"
        ;;
    preview|serve)
        action=$1
        shift
        exec "$bin/tarnik" "$action" --host 127.0.0.1 \
            --port "${QWEN4_PORT:-18080}" "$@"
        ;;
    *)
        echo "Usage: bash $0 build | preview [OPTIONS] | serve [OPTIONS]" >&2
        exit 2
        ;;
esac
