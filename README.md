# Tarnik

A high-performance, memory-efficient LLM inference engine for local AI infrastructure.

Tarnik is an independently maintained open-source continuation of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), via [the FastCache fork](https://github.com/skygunner/qwen4_fast). The initial public baseline is commit `875dc0f0eb9e0c351fdc93c8fcda041d99e13869`. Full public Git history and contributor attribution are retained.

The default stack runs Qwen4-35B-A3B through the Python server and a native CUDA or Metal engine. Existing executable names, `QWEN4_*` settings and model directories still work.

## Choose a version

| Source | What to use it for |
| --- | --- |
| [0.6.0](CHANGELOG.md) · main | [Agent-Venus IQ4_XS](docs/gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq) GGUF loading with an external BF16 n-gram table. CPU loading verified. GPU inference pending. |
| [0.5.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.5.1) · stable | Source builds and the optional [Rust server](rust/README.md), [Linux Rust Host](rust/host/README.md) and [EXLR8 CPU examples](rust/exlr8/README.md). Qwen4 and Mistral 5 Nano examples have been checked with synthetic tensors. Real checkpoints, GPU performance and model quality remain unverified for these examples. |
| [0.5.0-rc.2](docs/releases/0.5.0/RELEASE-READINESS.md) · [`f75adc0`](https://github.com/tarnik-ai/Tarnik/commit/f75adc0e7a988347a72f8913ba939868c396d8f5) | Separate Python and native engine trial. Use its matching source and binaries only after the release and checksums are available. |

[Version 0.5.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.5.1) ships source, checksums and a Linux SM86 build and launch helper. Build locally with your own model files. The binary updater cannot install this source release. See [instance telemetry](docs/api-telemetry.md) for GPU, cache and decoding settings.

## Getting started

For Linux CUDA IQ, follow the [source installation guide](install.md) to build the engine and prepare the Python environment, tokenizer and weights. With those files in place, start one server from the repository root. This example uses the 128K IQ3_XXS RAM configuration.

```sh
QWEN4_HOST=127.0.0.1 QWEN4_PORT=8080 ./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

For a CPU-only check without weights, see [Reproduce on Linux without a GPU](rust/README.md#reproduce-on-linux-without-a-gpu). To try the [Rust server](rust/README.md#build-and-preview) with an installed engine, build it separately and stop the current server before switching.

Once the worker is ready, run the following checks in another terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/version
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"off","max_tokens":64}'
```

These examples use a local connection and matching Host header. For remote access, see [network and authentication settings](docs/SAFETY.md). Use `./qwen4_fast_iq --version` to check the engine build without loading weights. Report problems on [Tarnik Issues](https://github.com/tarnik-ai/Tarnik/issues) with the build version and redacted reproduction steps.

- [中文入门](docs/lang/README.zh-CN.md)
- [Native engine, format and device compatibility](docs/native-compatibility.md)
- [Compatibility and tuning guide](readme-fork.md)
- [Original upstream usage documentation at the migration baseline](docs/provenance/legacy-readme.md) (historical; upstream installation links are not Tarnik releases)
- [Changelog](CHANGELOG.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Issues and contributions are welcome. Security and correctness fixes belong in the public core. See [development policy](AGENTS.md).
