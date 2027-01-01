#!/usr/bin/env bash
# Tarnik modification: use the Unsloth F16 projector filename.
set -euo pipefail

cd -- "$(dirname -- "$0")"
# Optional private paths and credentials for the BF16 launchers.
if [[ -f "$HOME/.qwen4_fast/bf16.env" ]]; then
    # shellcheck source=/dev/null
    source "$HOME/.qwen4_fast/bf16.env"
fi
# Tarnik modification: resolve shared and legacy model paths.
source ./tools/launch_paths.sh
host="${QWEN4_HOST:-127.0.0.1}"
port="${QWEN4_PORT:-8080}"
python="${QWEN4_PYTHON:-./.venv/bin/python}"

logdir="./logs"
mkdir -p "$logdir"
logfile="$logdir/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log"

exec "$python" -u "./tools/serve.py" \
    --host "$host" --port "$port" --models-dir "$models" --track iq3_xxs \
    --model-id swift-qwen4-35b-a3b \
    --mode hybrid \
    --reasoning-effort high \
    --max-tokens 65536 \
    --thinking-budget 16384 \
    --engine-cmd "
        './qwen4_fast_iq'
        --serve-stdin
        --allow-sampling
        --model '$swift_dir/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
        --ple-gguf '$ngram/Qwen4-35B-A3B-ngram-BF16.gguf'
        --ple-io direct
        --ple-direct-cache 524288
        --ple-prefetch
        --dflash '$dflash'
        --expert-profile './profiles/expert_profile_q4ep.bin'
        --max-seq 131072
        --kv int8
        --kv-resident 65536
        --vram-reserve-mb 192
        --pf-chunk 8192
        --prefix-cache-slots 4
        --mmproj '$mmproj'
        --vision-cpu
    " 2>&1 | tee "$logfile"
