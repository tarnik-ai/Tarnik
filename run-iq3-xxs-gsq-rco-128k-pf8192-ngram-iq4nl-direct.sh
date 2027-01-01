#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
# Tarnik modification: resolve shared and legacy model paths.
source ./tools/launch_paths.sh
host="${QWEN4_HOST:-127.0.0.1}"
port="${QWEN4_PORT:-8080}"

logdir="./logs"
mkdir -p "$logdir"
logfile="$logdir/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log"

exec "${server[@]}" \
    --host "$host" --port "$port" --models-dir "$models" --track iq3_xxs \
    --model-id qwen4-35b-a3b \
    --mode hybrid \
    --thinking-budget 16384 \
    --engine-cmd "
        '$worker'
        --serve-stdin
        --allow-sampling
        --model '$iq_model'
        --ple-gguf '$iq_ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
        --ple-io direct
        --dflash '$dflash'
        --expert-profile './profiles/expert_profile_q4ep.bin'
        --max-seq 131072
        --kv int8
        --kv-resident 65536
        --vram-reserve-mb 192
        --pf-chunk 8192
        --prefix-cache-slots 4
    " 2>&1 | tee "$logfile"
