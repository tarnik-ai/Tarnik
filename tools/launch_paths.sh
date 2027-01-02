#!/usr/bin/env bash
# Tarnik modification: shared Qwen4 resources for the run-*.sh examples.
# shellcheck disable=SC2034  # Paths are consumed by the calling launchers.
# A completed Linux SM86 build selects the pair. QWEN4_PYTHON requests the original stack.
bin=./rust/target/release
if [[ -z ${QWEN4_PYTHON:-} && $OSTYPE == linux* && -s $bin/.tarnik-sm86 ]] &&
    [[ $(head -n 1 "$bin/.tarnik-sm86") == "$(<VERSION)" ]]; then
    server=("$bin/tarnik-server")
    worker="$bin/tarnik_iq"
    if [[ ! -e $worker && -f $bin/qwen4_fast_iq ]]; then worker="$bin/qwen4_fast_iq"; fi
    if [[ ! -x ${server[0]} || ! -x $worker || ! -x $bin/tarnik ]] ||
        ! (printf '%s\n' "$(<VERSION)"; cd "$bin" && sha256sum tarnik tarnik-server "${worker##*/}") | cmp -s - "$bin/.tarnik-sm86"; then
        echo 'Incomplete or mismatched SM86 build. Rebuild with bash tools/tarnik-linux-sm86.sh build or set QWEN4_PYTHON.' >&2
        exit 1
    fi
else
    server=("${QWEN4_PYTHON:-./.venv/bin/python}" -u ./tools/serve.py)
    worker=./tarnik_iq
    if [[ ! -e $worker ]]; then worker=./qwen4_fast_iq; fi
fi
models=${QWEN4_MODELS_DIR:-./models}
gguf=${QWEN4_GGUF_DIR:-$models}
iq="$models/iq3_xxs"
iq_model="$iq/qwen4_iq.q4iq"

# An explicit GGUF directory takes precedence over the local, data-only path file.
root=$gguf
if [[ -z ${QWEN4_GGUF_DIR:-} && -f $models/Qwen4-35B-A3B.root ]]; then
    root=$(<"$models/Qwen4-35B-A3B.root")
    [[ $root == /* ]] || { echo 'Expected an absolute path in Qwen4-35B-A3B.root' >&2; exit 1; }
elif [[ ! -d $root/ngram || ! -d $root/DFlash2 ]]; then
    root=
fi

# The worker command quotes each path with single quotes.
for dir in "$models" "$gguf" "$root"; do
    [[ $dir != *"'"* && $dir != *$'\n'* ]] || { echo 'Invalid model directory' >&2; exit 1; }
done

if [[ -n $root ]]; then
    if [[ ! -f $iq_model ]]; then
        iq_model="$root/GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    fi
    ngram="$root/ngram"
    iq_ngram=$ngram
    dflash="$root/DFlash2/dflash2_q4.q4iq"
    mmproj="$root/Visual/mmproj-F16-Unsloth.gguf"
    swift_dir="$root/Swift-GSQ-RCO-GGUF"
    ud_dir="$root/UD-IQ4_XS"
    uncensored_dir="$root/GSQ-RCO-Uncensored-GGUF"
else
    uncensored_dir="$gguf/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    ngram="$uncensored_dir/ngram"
    iq_ngram=$iq
    dflash="$iq/dflash2_q4.q4iq"
    mmproj="$iq/mmproj-F16-Unsloth.gguf"
    swift_dir="$gguf/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
    ud_dir="$gguf/Qwen4-35B-A3B-GGUF/UD-IQ4_XS"
fi
