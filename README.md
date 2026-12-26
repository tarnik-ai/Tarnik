# Tarnik

A high-performance, memory-efficient LLM inference engine for local AI infrastructure.

Tarnik is an independently maintained open-source continuation of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), via [the FastCache fork](https://github.com/skygunner/qwen4_fast). The initial public baseline is commit `875dc0f0eb9e0c351fdc93c8fcda041d99e13869`. Full public Git history and contributor attribution are retained.

The current engine targets Qwen4-35B-A3B. Additional model architectures are planned, not yet claimed as supported. Existing executable names, configuration and API behavior are retained during migration. No new Tarnik binary release has been validated yet.

## Getting started

For a local CUDA IQ build, follow the [source installation guide](install.md). Read the [release checklist and rollback instructions](docs/releases/0.5.0/RELEASE-READINESS.md) before trying a candidate. A prerelease needs its exact tag. The default installer and `qwen4 update` use the stable channel on [Tarnik Releases](https://github.com/tarnik-ai/Tarnik/releases).

Start the server with your local weights and the matching launcher. The default loopback endpoint can be checked with:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/version
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"off","max_tokens":64}'
```

With authentication enabled, pass the configured bearer token in the Authorization header. The binary also supports `--version` without loading weights. Report problems on [Tarnik Issues](https://github.com/tarnik-ai/Tarnik/issues) with the build version and redacted reproduction steps.

- [中文入门](docs/lang/README.zh-CN.md)
- [Opt-in Rust server and offline CPU checks](rust/README.md)
- [Compatibility and tuning guide](readme-fork.md)
- [Original upstream usage documentation at the migration baseline](docs/provenance/legacy-readme.md) (historical; upstream installation links are not Tarnik releases)
- [Changelog](CHANGELOG.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Issues and contributions are welcome. Security and correctness fixes belong in the public core. See [development policy](AGENTS.md).
