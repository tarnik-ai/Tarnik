#!/usr/bin/env bash
# Linux CPU verification of the optional Host, native protocol and both HTTP frontends.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset TARNIK_TEST_SERVER
python3 -c 'import sys; sys.exit(0 if __debug__ else "Python assertions are required")'
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/rust/target}"
CARGO_TARGET_DIR=$(realpath -m "$CARGO_TARGET_DIR")
# A standalone Cargo build would invalidate an installed SM86 pair.
if [[ -f $CARGO_TARGET_DIR/release/.tarnik-sm86 ]]; then
    CARGO_TARGET_DIR="$CARGO_TARGET_DIR/check"
fi
if [[ -n ${TARNIK_TOKENIZER_DIR:-} ]]; then
    TARNIK_TOKENIZER_DIR=$(realpath -e "$TARNIK_TOKENIZER_DIR")
fi
fixture=$(mktemp -d)
trap 'rm -f -- "$fixture/sampler" "$fixture/tools"; rmdir -- "$fixture"' EXIT
export TARNIK_SAMPLE_WORKER="$fixture/sampler"
"${CXX:-c++}" -std=c++17 -pthread -Icsrc tests/sample_stream_fixture.cpp -o "$TARNIK_SAMPLE_WORKER"

(
    cd rust
    cargo fmt --all --check
    cargo clippy --locked --workspace --all-targets -- -D warnings
    cargo test --locked --workspace --all-targets
    RAYON_NUM_THREADS=4 cargo test --locked -p tarnik-exlr8 --features parallel --all-targets
    filters=()
    if [[ -z ${TARNIK_TOKENIZER_DIR:-} ]]; then
        echo 'SKIP real tokenizer and media checks (set TARNIK_TOKENIZER_DIR)'
        filters+=(--skip tokenizer::)
    fi
    cargo test --locked -p tarnik-server --lib -- --ignored --nocapture "${filters[@]}"
    cargo build --release --locked -p tarnik-server -p tarnik-cli
)
bash tests/check_exlr8_tiles.sh --cpu-only
python3 rust/host/tests/verify.py
python3 -m unittest tests.test_server_parity
export TARNIK_TEST_SERVER="$CARGO_TARGET_DIR/release/tarnik-server"
"$TARNIK_TEST_SERVER" --version
[[ $("$TARNIK_TEST_SERVER" --version) == "tarnik-server $(<VERSION)" ]]
python3 -m unittest tests.test_server_parity
python3 rust/tests/launch_parity.py "$TARNIK_TEST_SERVER" "$CARGO_TARGET_DIR/release/tarnik"
python3 rust/tests/worker_lifecycle.py
if [[ -n ${TARNIK_TOKENIZER_DIR:-} ]]; then
    python3 rust/tests/media_parity.py
    "${CXX:-c++}" -std=c++17 -O2 -Icsrc tests/tool_stream_fixture.cpp -o "$fixture/tools"
    python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" --agent-worker "$fixture/tools" \
        --server "$TARNIK_TEST_SERVER" --rounds 1 --warm 1 >/dev/null
fi
