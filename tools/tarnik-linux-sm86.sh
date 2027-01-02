#!/usr/bin/env bash
# Tarnik AI Inference Engine 0.7.1, Apache-2.0. Run from the matching source root.
set -euo pipefail
if [[ ! -f VERSION || ! -f rust/Cargo.lock || $(<VERSION) != 0.7.1 ]]; then
    echo 'Run this helper from the Tarnik 0.7.1 source root.' >&2
    exit 1
fi
bin=rust/target/release
case ${1:-} in
    build)
        # Keep Cargo and nvcc away from the last working set until all checks pass.
        export ARCH=sm_86 CARGO_TARGET_DIR="$PWD/rust/target/sm86"
        stage="$CARGO_TARGET_DIR/release"
        mkdir -p "$bin"
        exec 9>"$bin/.sm86-build.lock"
        flock -n 9 || { echo 'An SM86 build is already running.' >&2; exit 1; }
        cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server -p tarnik-cli
        bash tools/build_iq.sh --rust-host "$stage/tarnik_iq"
        programs=(tarnik tarnik-server tarnik_iq)
        for program in "${programs[@]}"; do "$stage/$program" --version; done
        LC_ALL=C grep -aqF -- 'GEN_S' "$stage/tarnik_iq"
        (printf '%s\n' "$(<VERSION)"; cd "$stage"; sha256sum "${programs[@]}") > "$bin/.tarnik-sm86.new"
        for program in "${programs[@]}"; do cp -f "$stage/$program" "$bin/$program.new"; done
        for program in "${programs[@]}"; do mv -fT "$bin/$program.new" "$bin/$program"; done
        mv -fT "$bin/.tarnik-sm86.new" "$bin/.tarnik-sm86"
        ;;
    install)
        exec python3 tools/install_runtime.py
        ;;
    preview|serve)
        action=$1
        shift
        export _TARNIK_DEFAULT_PORT="${QWEN4_PORT:-18080}"
        exec "$bin/tarnik" "$action" "$@"
        ;;
    *)
        echo "Usage: bash $0 build | install | preview [OPTIONS] | serve [OPTIONS]" >&2
        exit 2
        ;;
esac
