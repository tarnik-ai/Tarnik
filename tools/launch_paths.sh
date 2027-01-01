#!/usr/bin/env bash
# Tarnik modification: shared Qwen4 resources for the run-*.sh examples.
# shellcheck disable=SC2034  # Paths are consumed by the calling launchers.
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
