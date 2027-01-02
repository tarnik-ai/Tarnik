# Tarnik

A high-performance, memory-efficient LLM inference engine for local AI infrastructure.

Tarnik is an independently maintained open-source continuation of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), via [the FastCache fork](https://github.com/skygunner/qwen4_fast). The initial public baseline is commit `875dc0f0eb9e0c351fdc93c8fcda041d99e13869`. Full public Git history and contributor attribution are retained.

The Linux SM86 source build runs Qwen4-35B-A3B with the [Rust server](rust/README.md), [Rust Host](rust/host/README.md) and native CUDA kernels. Existing Python installations, executable names, `QWEN4_*` settings and model directories remain usable.

## Choose a version

| Source | What to use it for |
| --- | --- |
| [0.7.0](https://github.com/tarnik-ai/Tarnik/tree/main) · main, testing | Unified `tarnik` CLI with a `qwen4` alias. Rebuild the Linux SM86 CLI, server and worker together, then reinstall the commands below. |
| [0.6.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.1) · stable | Configurable [browser access](docs/SAFETY.md#browser-access-and-cors), images in Responses and Messages, [live telemetry](docs/api-telemetry.md#live-generation) and [optional CUDA IQ cache modes](docs/native-stdin.md). |
| [0.6.0](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.0) · previous | [Rust CLI and TOML profiles](rust/README.md#cli-and-profiles), shared Linux model directories and [Agent-Venus on CUDA IQ](docs/gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq). Bartowski IQ4_XS passed GPU text tests. The lavendercomputing GSQ-RCO IQ3_XXS check covered CPU loading only. |
| [0.5.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.5.1) | Earlier source and Windows packages, including the optional [Rust server](rust/README.md). Keep the matching worker and server together for rollback. |
| [0.5.0-rc.2](docs/releases/0.5.0/RELEASE-READINESS.md) · [`f75adc0`](https://github.com/tarnik-ai/Tarnik/commit/f75adc0e7a988347a72f8913ba939868c396d8f5) | Separate Python and native engine trial. Use its matching source and binaries only after the release and checksums are available. |

[Version 0.6.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.1) ships source, checksums and a [Linux SM86 build and launch helper](https://github.com/tarnik-ai/Tarnik/blob/v0.6.1/tools/tarnik-linux-sm86.sh). Build the worker and any Rust components from the same tag in a fresh directory. Reuse your own model files. The binary updater cannot install this source release. To roll back, restart with your previous executables and settings. See the [bilingual changelog](CHANGELOG.md) and [instance telemetry](docs/api-telemetry.md).

**Upgrading from 0.6.0** requires an API key for non-loopback listeners and cross-origin requests. Check your launch settings before restarting. See the [test results and limitations](upstream-assets-research-report.md#工作区实施与验收).

## Getting started

For Linux CUDA IQ, follow the [source installation guide](install.md) to prepare the tokenizer and weights. On SM86, run `bash tools/tarnik-linux-sm86.sh build` with Cargo, Rust 2024 and a compatible CUDA toolkit. On this branch a successful build selects the Rust pair for `tarnik` and the example scripts. The published v0.6.1 scripts retain their original commands and defaults.

### Install the CLI from main

Run these commands with the Python environment you prepared for Tarnik. The Linux, macOS and Windows installers for this branch run the installation step for you.

```sh
python3 tools/scaffold.py --install-shim
export PATH="$HOME/.local/bin:$PATH"
tarnik --help
tarnik doctor
```

On Windows, use `python tools\scaffold.py --install-shim` and add `%USERPROFILE%\.qwen4_fast\bin` to your user `PATH`. Existing scripts can keep using `qwen4` as an alias. The engine filenames, `QWEN4_*` variables, models and cache stay in place.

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

Check the worker version without loading weights. For the SM86 pair, run `rust/target/release/qwen4_fast_iq --version`. For the standalone native build, run `./qwen4_fast_iq --version`. Report problems on [Tarnik Issues](https://github.com/tarnik-ai/Tarnik/issues) with the build version and redacted reproduction steps.

- [中文入门](docs/lang/README.zh-CN.md)
- [Native engine, format and device compatibility](docs/native-compatibility.md)
- [Compatibility and tuning guide](readme-fork.md)
- [Original upstream usage documentation at the migration baseline](docs/provenance/legacy-readme.md) (historical; upstream installation links are not Tarnik releases)
- [Changelog](CHANGELOG.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Issues and contributions are welcome. Security and correctness fixes belong in the public core. See [development policy](AGENTS.md).
