#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
# Tarnik modification: resolve shared and legacy model paths.
source ./tools/launch_paths.sh
# Tarnik modification: a text-only installation needs no vision projector.
vision=""
if [[ -f "$mmproj" ]]; then
    vision="--mmproj '$mmproj' --vision-cpu"
fi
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
        --ple-gguf '$iq_ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
        --ple-io ram
        --dflash '$dflash'
        --expert-profile './profiles/expert_profile_q4ep.bin'
        --max-seq 131072
        --kv int8
        --vram-reserve-mb 192
        --pf-chunk 4096
        --prefix-cache-slots 4
        --kv-resident 65536
        $vision
    " 2>&1 | tee "$logfile"
