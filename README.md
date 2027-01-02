# Tarnik AI Inference Engine

**English** · [简体中文](docs/lang/README.zh-CN.md) · [Models](#model-quantization-and-hardware-support) · [n-gram](#n-gram-downloads) · [GPUs](#gpu-architectures-and-graphics-cards)

Run Qwen4-35B-A3B locally with a command-line launcher, HTTP API and built-in chat. [Tarnik AI Studio](https://github.com/tarnik-ai/tarnik-studio) is the separate desktop application for managing and interacting with the engine. Tarnik AI Benchmark (Trident) is the testing platform and website.

Tarnik is an independently maintained open-source continuation of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), via [the FastCache fork](https://github.com/skygunner/qwen4_fast). The initial public baseline is commit `875dc0f0eb9e0c351fdc93c8fcda041d99e13869`. Full public Git history and contributor attribution are retained.

The Linux SM86 source build runs Qwen4-35B-A3B with the [Rust server](rust/README.md), [Rust Host](rust/host/README.md) and native CUDA kernels. Existing Python installations, executable names, `QWEN4_*` settings and model directories remain usable.

## Choose a version

| Source | What to use it for |
| --- | --- |
| [0.7.3](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.3) · latest | Check [decode coverage](docs/api-usage-timings.md#decode-coverage) before comparing speeds. Chat marks partial rates and startup logs show the resolved settings. |
| [0.7.2](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.2) · previous | CUDA IQ loads the vision encoder before placing experts. Use [CPU vision](rust/README.md#build-and-preview) to keep the encoder in system RAM. |
| [0.7.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.1) · previous | Unified `tarnik` CLI, `qwen4` compatibility and versioned Linux SM86 user installation. Build the CLI, server and worker together from source. |
| [0.6.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.1) · previous | Configurable [browser access](docs/SAFETY.md#browser-access-and-cors), images in Responses and Messages, [live telemetry](docs/api-telemetry.md#live-generation) and [optional CUDA IQ cache modes](docs/native-stdin.md). |
| [0.6.0](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.0) · previous | [Rust CLI and TOML profiles](rust/README.md#cli-and-profiles), shared Linux model directories and [Agent-Venus on CUDA IQ](docs/gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq). |
| [0.5.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.5.1) | Earlier source and Windows packages, including the optional [Rust server](rust/README.md). Keep the matching worker and server together for rollback. |
| [0.5.0-rc.2](docs/releases/0.5.0/RELEASE-READINESS.md) · [`f75adc0`](https://github.com/tarnik-ai/Tarnik/commit/f75adc0e7a988347a72f8913ba939868c396d8f5) | Separate Python and native engine trial. Use its matching source and binaries only after the release and checksums are available. |

[Version 0.7.3](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.3) ships a source archive, `SHA256SUMS.txt` and a [Linux SM86 build and launch helper](https://github.com/tarnik-ai/Tarnik/blob/v0.7.3/tools/tarnik-linux-sm86.sh). Build the worker and Rust components from the same tag. Reuse your model files. The binary updater cannot install this source release. Keep your previous executables and settings for rollback. See the [bilingual changelog](CHANGELOG.md) and [instance telemetry](docs/api-telemetry.md).

**Upgrading from 0.6.0** requires an API key for non-loopback listeners and cross-origin requests. Check your launch settings before restarting. See the [test results and limitations](upstream-assets-research-report.md#工作区实施与验收).

## Getting started

For Linux CUDA IQ, follow the [source installation guide](install.md) to prepare the tokenizer and weights. On SM86, run `bash tools/tarnik-linux-sm86.sh build` with Cargo, Rust 2024 and a compatible CUDA toolkit. On this branch a successful build selects the Rust pair for `tarnik` and the example scripts. The published v0.6.1 scripts retain their original commands and defaults.

## Model, quantization and hardware support

Select a model for its Hugging Face card or a quantization to download the main GGUF. For split models, start with the first shard and supply a separate n-gram file from the table below.

| Model and publisher | Quantization download | bpw | Validation |
|---|---|---:|---|
| [Qwen4-35B-A3B · ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 3.25 | [GPU generation comparison on RTX 3080 Ti](benchmarks/gguf-live-sm86/README.md). |
| [Qwen4-35B-A3B · ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 3.50 | Expert type supported. File unverified. |
| [Qwen4-35B-A3B · Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [Unsloth Dynamic 3.5 UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | ≈4.57 | Supported. [Launcher](run-UD-IQ4_XS-128k-pf8192-ngram-bf16-direct-live-gguf.sh) |
| [Swift Qwen4-35B-A3B · ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 3.25 | [RTX 3080 Ti text and image replay](benchmarks/iq-vision-prefix-sm86/README.md) |
| [Swift Qwen4-35B-A3B · ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_S](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 3.50 | File unverified. |
| [Agent-Venus-35BA3B · Bartowski](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) | [llama.cpp iMatrix IQ4_XS](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF/resolve/main/Agent-Venus-35BA3B-IQ4_XS.gguf) | 4.47 | [GPU text generation](docs/gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq) |
| [Agent-Venus-35BA3B · lavendercomputing](https://huggingface.co/lavendercomputing/Agent-Venus-35BA3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/lavendercomputing/Agent-Venus-35BA3B-GSQ-RCO-GGUF/resolve/e486aa4288c67f6004123e41109c1c0d4a444c5f/Agent-Venus-35BA3B-GSQ-RCO-IQ3_XXS.gguf) | 3.25 | [Tested revision](docs/gguf-trunk.md#agent-venus-gsq-rco-iq3_xxs) passed RTX 3080 Ti text and red/blue image smoke tests. |

**bpw** means bits per weight. GSQ-RCO values follow the model cards. Bartowski reports 4.47 for the body and 4.57 for the file. The Unsloth estimate uses tensor bytes and weight count in the local first GGUF shard. Publishers count different tensors, so bpw alone cannot predict VRAM use.

### n-gram downloads

CUDA IQ loads the n-gram table (PLE) separately. Select one matching table with `--ple PATH`. Use `--ple-io ram` to load it into memory or `--ple-io direct` to read on demand from fast storage when RAM is limited.

| n-gram download | bpw | File size | Usage |
|---|---:|---:|---|
| [IQ4_NL](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/resolve/main/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf) | 4.50 | 11.52 GB | Smallest option. Used in the 0.7.2 Venus vision tests. |
| [Q8_0](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | 8.50 | 21.76 GB | Used for Bartowski Venus IQ4_XS GPU text runs. |
| [BF16](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) | 16 | 40.96 GB | Used by the Swift and Unsloth examples with `direct`. |

Sizes are decimal GB for the table alone. Swift shard 2 contains BF16 and Unsloth UD-IQ4_XS shard 2 contains IQ4_NL. Reuse a matching table via its path. Venus needs an external table. The embedded Bartowski Q4_0 table is incompatible.

### File compatibility

Bartowski's Venus IQ3_XXS has incompatible Gate/Up types in 11 layers; it is not interchangeable with the tested lavendercomputing file. CUDA IQ accepts compatible GGUF v3 or Q4IQ models and supports multiple expert types including IQ3_S; see [format requirements](docs/gguf-trunk.md) and [native compatibility](docs/native-compatibility.md). For vision, use a compatible F16/F32 projector; BF16 projectors are not supported by CUDA IQ.

### GPU architectures and graphics cards

CUDA IQ build targets include Ampere (sm_80/86: A100, RTX 30), Ada (sm_89: RTX 40), Hopper (sm_90: H100), and Blackwell (sm_120: RTX 50). These are build targets, not a guarantee for every GPU. Version 0.7.2 was tested on Linux RTX 3080 Ti; Windows, Metal, Blackwell, dual GPU, SM75 and SM70 were not retested. Apple Silicon has a separate Metal engine; see [compatibility](docs/native-compatibility.md). The release contains source and a Linux SM86 build helper, not a precompiled engine.

## Install the CLI from source

After building on Linux SM86, stop any managed instance with `tarnik stop` before upgrading. Install the verified set as your own user.

```sh
bash tools/tarnik-linux-sm86.sh install
export PATH="$HOME/.local/bin:$PATH"
tarnik --help
tarnik doctor
```

The installer copies the CLI, server, `tarnik_iq`, Python tools and profiles to `~/.local/lib/tarnik/versions/`. The three commands in `~/.local/bin` follow `current`. You can move the source tree afterwards. Management still requires Python 3. To switch back after an upgrade, stop the daemon, run `python3 ~/.local/lib/tarnik/current/tools/install_runtime.py --rollback` and restart with your usual arguments.

For other source builds, run `python3 tools/scaffold.py --install-shim` with the project interpreter and keep the source directory in place. On Windows, use `python tools\scaffold.py --install-shim` and add the data directory's `bin` folder to PATH. The permanent `qwen4` alias, older `qwen4_fast_iq` workers, historical archives and `QWEN4_*` variables remain supported.

New users get `~/.tarnik/`. If `~/.qwen4_fast/` exists it takes precedence, even when both exist. No data is moved or copied. Explicit `--models-dir` takes priority over `QWEN4_MODELS_DIR` and saved paths. Run `tarnik doctor` to see the cache and resolved model file. A missing `.complete.json` means file sizes could not be checked against the download manifest. It says nothing about the inference KV cache.

With a configured engine and weights, start the managed API from your project directory. The launcher manages one instance per user. Run `tarnik stop` before changing ports or backends. The example overrides the default `127.0.0.1:8080` and previews the Codex files before writing them.

```sh
tarnik api --host 127.0.0.2 --port 18222
tarnik status
tarnik connect codex
tarnik connect codex --write
tarnik stop
```

Use `tarnik serve` for foreground operation. [Build the Rust CLI and server](rust/README.md#cli-and-profiles) for `tarnik preview`, `profiles`, `import` and `hardware`. The SM86 build includes both.

### Launch a Linux example

Start one server from the repository root. This example uses the 128K IQ3_XXS RAM configuration.

```sh
QWEN4_HOST=127.0.0.1 QWEN4_PORT=8080 ./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

### Linux model directories

The `run-*.sh` examples source `tools/launch_paths.sh`. Keep both in the source tree. Set `QWEN4_MODELS_DIR` to the directory containing `tokenizer-compat/` (default `./models`). For shared resources, set `QWEN4_GGUF_DIR` to the directory containing `ngram/`, `DFlash2/` and the appropriate model folder, such as `GSQ-RCO-GGUF/`. Vision examples use `Visual/mmproj-F16-Unsloth.gguf`.

Alternatively, put the absolute shared directory on one line in `Qwen4-35B-A3B.root` under the models directory. An explicit `QWEN4_GGUF_DIR` takes priority. Without a shared layout, the scripts retain the original `iq3_xxs/` and GGUF paths. These settings apply to the shell examples. For Venus, use the [explicit model paths](docs/gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq).

### Choose where to encode images

For CUDA IQ, pass `--mmproj PATH` to `tarnik preview` or `tarnik serve` with a compatible F16 projector. CUDA is the default. Add `--vision-cpu` to encode images in system RAM. To run text only, omit both options or override a saved projector with `--no-vision`.

The Rust preview reports the encoder device and estimated startup VRAM. Keep `--vram-reserve-mb` for runtime allocations. Larger images may need more memory. See [vision settings](rust/README.md#build-and-preview).

### Check the installation

For a CPU-only check without weights, see [Reproduce on Linux without a GPU](rust/README.md#reproduce-on-linux-without-a-gpu). Stop your own server before switching. If the original worker and Python dependencies are installed, `tarnik serve --python` or `QWEN4_PYTHON=./.venv/bin/python` on a `run-*.sh` command selects the reference stack.

Once the worker is ready, run the following checks in another terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/version
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"off","max_tokens":64}'
```

Starting with 0.6.1, a server without an API key accepts only local clients and the same-origin chat page. Set `QWEN4_API_KEY` for remote or cross-origin access. On `0.0.0.0`, any HTTP(S) site can make authenticated requests by default. Restrict that with `--cors https://ai.tarnik.au` or disable it with `--cors none`. See [network and authentication settings](docs/SAFETY.md#browser-access-and-cors).

Check the worker version without loading weights. For the SM86 pair, run `tarnik_iq --version`. For the standalone native build, run `./tarnik_iq --version`. Report problems on [Tarnik Issues](https://github.com/tarnik-ai/Tarnik/issues) with the build version and redacted reproduction steps.

- [Native engine, format and device compatibility](docs/native-compatibility.md)
- [Compatibility and tuning guide](readme-fork.md)
- [Original upstream usage documentation at the migration baseline](docs/provenance/legacy-readme.md) (historical; upstream installation links are not Tarnik releases)
- [Changelog](CHANGELOG.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Issues and contributions are welcome. Security and correctness fixes belong in the public core. See [development policy](AGENTS.md).
