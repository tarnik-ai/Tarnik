#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
# Tarnik modification: use the same GGUF root as the BF16 launchers.
source ./tools/launch_paths.sh
if [[ -z ${QWEN4_API_KEY:-} && -r $HOME/.qwen4_fast/launcher-key ]]; then
    QWEN4_API_KEY=$(<"$HOME/.qwen4_fast/launcher-key")
    export QWEN4_API_KEY
fi
host="${QWEN4_HOST:-127.0.0.1}"
if [[ -z ${QWEN4_HOST:-} && -n ${QWEN4_API_KEY:-} ]]; then host=0.0.0.0; fi
port="${QWEN4_PORT:-8080}"
python="${QWEN4_PYTHON:-./.venv/bin/python}"

logdir="./logs"
mkdir -p "$logdir"
logfile="$logdir/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log"

exec "$python" "./tools/serve.py" \
    --host "$host" --port "$port" --models-dir "$models" --track iq3_xxs \
    --model-id qwen4-35b-a3b \
    --mode hybrid \
    --thinking-budget 16384 \
    --engine-cmd "
        './qwen4_fast_iq'
        --serve-stdin
        --allow-sampling
        --model '$iq_model'
        --ple-gguf '$ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'
        --ple-io direct
        --dflash '$dflash'
        --expert-profile './profiles/expert_profile_q4ep.bin'
        --max-seq 262144
        --kv int8
        --vram-reserve-mb 192
        --pf-chunk 4096
        --kv-resident 65536
        --prefix-cache-slots 4
    " 2>&1 | tee "$logfile"
