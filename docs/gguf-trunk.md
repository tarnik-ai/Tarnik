# Reuse a Qwen4 GGUF trunk on CUDA IQ

If you already have a compatible Qwen4-35B-A3B GGUF v3 model, point the CUDA IQ engine at it directly. Rebuild `qwen4_fast_iq` first. No offline conversion or persistent packed copy of the trunk is needed. The existing Q4IQ commands and defaults still work.

## Start the server

The tested [GSQ-RCO IQ3_XXS file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) contains the whole 40-layer trunk despite its split filename. For models with trunk tensors across multiple shards, keep the matching numbered files together. Use the first shard as the entry point.

```sh
TRUNK=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
MODELS="$HOME/.qwen4_fast/models"
python3 tools/serve.py --models-dir "$MODELS" --track iq3_xxs --iq-model "$TRUNK"
```

The server still uses these assets under `$MODELS`.

- `tokenizer-compat/`
- `iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` for PLE
- `iq3_xxs/dflash2_q4.q4iq` for the draft model

An explicit `--iq-model` selects CUDA IQ. With `--track auto`, it uses the IQ3_XXS profile defaults. Specify `--track ud_iq4_xs` for that profile. To choose a different PLE path, pass it to the native engine directly.

```sh
./qwen4_fast_iq --model "$TRUNK" \
  --ple-gguf "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
  --dflash "$MODELS/iq3_xxs/dflash2_q4.q4iq" \
  --expert-profile profiles/expert_profile_q4ep.bin --serve-stdin
```

## Agent-Venus IQ4_XS on CUDA IQ

Use the [Bartowski IQ4_XS file and F16 projector](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) with the [Venus profile](../profiles/agent-venus-iq4-xs.toml). Rebuild both `qwen4_fast_iq` and the [Rust server](../rust/README.md#build-and-preview) from the updated source. The profile uses the existing `ud_iq4_xs` track, `models/tokenizer-compat`, `xhigh` reasoning and `nospec`. The launcher still passes a Qwen4 DFlash2 file to the worker.

Run this CPU-only header check from the repository root with the files at the paths in the profile. Set `--engine-dir` if the rebuilt worker is elsewhere. Each model path can also be overridden with `--iq-model`, `--ple`, `--draft` or `--mmproj`.

```sh
CUDA_VISIBLE_DEVICES=-1 rust/target/release/tarnik-server \
  --config profiles/agent-venus-iq4-xs.toml --dry-run --validate-models
```

The profile uses an external Qwen4 BF16 n-gram table in direct mode. For text only, add `--no-vision`. For vision, use the Venus **F16** projector. The embedded Q4_0 table and the BF16 projector are unsupported. A successful preview checks headers and tensor ranges. It does not test generation or verify the projector's runtime precision.

On an RTX 3080 Ti, greedy text runs with the Bartowski IQ4_XS trunk and an external **Q8_0** table produced the same token sequence for each prompt across `nospec`, `dflash2` and `hybrid`. This check used six prompts and a Qwen4 DFlash2 draft. It did not evaluate answer quality, vision or BF16 versus Q8_0 accuracy. The CUDA IQ worker skips the embedded MTP layer.

## Agent-Venus GSQ-RCO IQ3_XXS

Use `--track iq3_xxs` with the [lavendercomputing GGUF](https://huggingface.co/lavendercomputing/Agent-Venus-35BA3B-GSQ-RCO-GGUF). Two revisions share the filename. The tested file has SHA-256 `95078d5fe42f88c7f41122c6fcf90988e13979075f44fb1bc0c5b7ec5133341e` and contains no `Q1_0` tensors. It contains the full trunk and needs a separate [Qwen4 BF16 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/main/ngram).

From the source root, set the two directories to match your files. This example assumes the worker is beside the Rust server, as built by the Linux SM86 release helper. Change `--engine-dir` to `.` for a worker in the source root.

```sh
VENUS=./models/Agent-Venus-35B-A3B/GSQ-RCO-lavender
QWEN=./models/Qwen4-35B-A3B
CUDA_VISIBLE_DEVICES=-1 rust/target/release/tarnik-server \
  --engine-dir rust/target/release --model-id agent-venus-35ba3b-iq3-xxs \
  --tokenizer ./models/tokenizer-compat --track iq3_xxs \
  --iq-model "$VENUS/Agent-Venus-35BA3B-GSQ-RCO-IQ3_XXS.gguf" \
  --ple "$QWEN/ngram/Qwen4-35B-A3B-ngram-BF16.gguf" --ple-io direct \
  --draft "$QWEN/DFlash2/dflash2_q4.q4iq" --mode nospec --no-vision \
  --dry-run --validate-models
```

Both the native and Rust Host CPU readers loaded all 834 runtime entries. On Linux RTX 3080 Ti, this file passed limited text and image smoke tests with CUDA IQ 0.7.2, using the Qwen4 F16 projector, IQ4_NL PLE and DFlash2. This is not full model or quality validation. The loader accepts extra outer dimensions of size one, but each layer's expert gate and up projections must share a quantization type. This holds for all 40 trunk layers in the tested file. **Bartowski IQ3_XXS** violates this requirement in 11 layers.

### 中文使用说明

- **Bartowski IQ4_XS** 使用上方 TOML 配置和 `ud_iq4_xs`。配置默认使用外置 BF16 表，RTX 3080 Ti 文本测试使用外置 Q8_0 表。六道题在三种贪心解码模式下逐题输出一致，未评测回答质量和视觉效果。
- **lavendercomputing GSQ-RCO IQ3_XXS** 使用上面的 `iq3_xxs` 预检命令。请按 SHA-256 区分同名新旧文件。已验证版本的 40 层专家 Gate 和 Up 类型逐层一致，两套 CPU 读取器均读完 834 个运行时条目，已在 Linux RTX 3080 Ti 使用 CUDA IQ 0.7.2、Qwen4 F16 投影、IQ4_NL PLE 和 DFlash2 通过有限图文冒烟，尚未完成完整模型或质量验收。Bartowski IQ3_XXS 有 11 层不满足这一要求。
- 两种配置均需外置 n-gram 表。内置启动器即使使用 `nospec` 也会传入 Qwen4 DFlash2 文件。当前 CUDA IQ 推理进程跳过内嵌 MTP 层。纯文本用 `--no-vision`，需要视觉时选用 Bartowski 的 Venus F16 投影。BF16 投影可能通过文件头预检，但实际加载会失败。

## What changes at startup

The engine detects GGUF by magic, reads expert projections sequentially and places the slices into aligned per-expert records in the existing host layer buffer. Selected tensors are converted and indexer projections combined during loading. Packing and device placement then use the existing IQ path. This repeats on each launch, so cold startup may take longer. Windows uses the pinned embedding fallback for GGUF.

This loader targets the Qwen4 tensor names, shapes, PLE metadata and supported GGML types used by this engine. It skips optional MTP tensors. The dedicated NVFP4 engine, Metal, automatic downloads and the draft model format are unchanged.

## Check a model against an existing pack

```sh
g++ -std=c++17 -O3 -Icsrc tests/test_gguf_trunk.cpp -o test_gguf_trunk
./test_gguf_trunk
./test_gguf_trunk "$TRUNK" /path/to/matching.q4iq
```

The first command after compilation runs synthetic fixtures without a GPU. The second checks named entries against a Q4IQ packed from the same weights.
