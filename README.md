# Tarnik

A high-performance, memory-efficient LLM inference engine for local AI infrastructure.

Tarnik is an independently maintained open-source continuation of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast), via [the FastCache fork](https://github.com/skygunner/qwen4_fast). The initial public baseline is commit `875dc0f0eb9e0c351fdc93c8fcda041d99e13869`. Full public Git history and contributor attribution are retained.

The current engine targets Qwen4-35B-A3B. Additional model architectures are planned, not yet claimed as supported. Existing executable names, configuration and API behavior are retained during migration. No new Tarnik binary release has been validated yet.

- [Legacy usage documentation](readme-fork.md)
- [Original upstream usage documentation at the migration baseline](docs/provenance/legacy-readme.md) (historical; upstream installation links are not Tarnik releases)
- [Changelog](CHANGELOG.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

Issues and contributions are welcome. Security and correctness fixes belong in the public core. See [development policy](AGENTS.md).
