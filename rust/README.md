# Tarnik Rust server preview

This opt-in foreground server speaks the [native worker protocol](../docs/native-stdin.md).
It reuses one local engine, a local Qwen tokenizer and the bundled chat UI.
The standard installer, `qwen4 serve` and daemon still use the Python reference.
The [optional Linux Rust Host](host/README.md) can be tested separately with
either frontend. The Rust server does not require this engine build.
Use a separate loopback port for comparisons. The Rust executable needs no Python interpreter.

Two standalone CPU libraries provide [EXLR8 v4 expert and model math](exlr8/README.md)
and [Tekken v15 text encoding](tekken/README.md). They carry no weights or
vocabularies. Neither changes the served model or the native worker protocol.

## Build and preview

Run from the repository root with Rust 2024, Cargo and a C toolchain. The reference
build used Rust 1.101. The lockfile pins the dependency graph. Add `--offline`
after a successful fetch to prohibit Cargo network access.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server
server=rust/target/release/tarnik-server
"$server" --version
"$server" --engine-dir . --models-dir ./models --track iq3_xxs --dry-run --json
```

The preview needs a tokenizer directory. It resolves the command without
starting a worker. It cannot establish model or device compatibility.
Add `--validate-models` to inspect [model headers and tensor ranges](hostio/README.md)
before a preview or launch. This optional check applies only to built-in
commands. Use `--dry-run --json --validate-models` for a read-only check.
Use the same local native build and files for both servers. The normal model
layout is described in the [installation guide](../install.md).

On a provisioned host, start the foreground service and use the
[HTTP examples](../README.md#getting-started) with port 18080. Only one
server should own the worker and its GPU memory at a time.

```sh
"$server" --engine-dir . --models-dir ./models --track iq3_xxs --port 18080
```

Use Ctrl+C to stop. To roll back, start the same native engine through
`python3 tools/serve.py --models-dir ./models --track iq3_xxs --port 18080`.
The independent Python/C++ comparison baseline is `9b1a0401c6e5c9824a4a4a1f89df7857c434b733`.
The two servers use the same local file layout. No model conversion is required.

* The CLI reports the server version. `GET /version` reports the worker's
  version. `/health`, `/v1/models`, `/v1/telemetry` and `/metrics` expose
  health, discovery, device data and counters. Unavailable device readings
  are null. Loopback access with a matching local Host header is trusted.
  Other clients need a key. Set `QWEN4_API_KEY` before binding a non-loopback
  address. Provide your own TLS termination for remote traffic.
* Chat, Responses and Messages support synchronous JSON and SSE. See the
  [tool contract](../docs/tool-call-contract.md). The Qwen template preserves
  integer tool arguments up to 4,300 decimal digits, including nested values.
  Beyond 128 bits they support rendering only. Image and video data URLs
  are for Chat with an actual `--mmproj` worker. Video needs FFmpeg with the
  `fd` protocol. JPEG decoder rounding can affect RGB bytes.
* Use `max_tokens` or the API-specific completion limit. With thinking enabled,
  the defaults request up to 32,768 tokens, reserving 512 for the answer on
  long generations. A smaller request, context or explicit thinking budget
  changes the first phase. Both phases and any injected closing tokens count
  towards the output limit.
* The server admits up to 16 requests and serializes generation, including
  continuations. The worker read timeout defaults to 1,800 seconds and can be
  changed via `QWEN4_ENGINE_READ_TIMEOUT`. Disconnects cancel queued work.
  An unresponsive worker is discarded after a cancellation grace period.
  One exact in-memory prefix of the previous Qwen prompt may be retained
  for tokenization, capped at 1 MiB of text, IDs and boundaries.
* `--engine-cmd` supplies the worker argv directly. It bypasses built-in model
  selection and stays hidden in previews. Use `--tokenizer DIR` for its local
  tokenizer. The Rust server logs to stderr and leaves browser launch and
  file logging to the caller.
* An explicit POST to `/v1/search` or `/search` sends the query to DuckDuckGo's
  HTTPS HTML endpoint. It uses one provider, no redirects and no proxy.
  The offline suite verifies request validation and synthetic HTML responses.
  It does not test the live service.

For a CPU-only model run, the [Qwen4 EXLR8 example](exlr8/README.md#connect-the-qwen4-cpu-reference-to-the-shared-server)
provides an optional greedy worker for a verified local v3-32g directory.

## Reproduce on Linux without a GPU

Use Bash, a C++17 compiler, Python 3, Rustfmt and Clippy. The first command
uses a tiny generated tokenizer. It runs Rust unit tests, a native C++
sampling fixture, Python contract comparisons, mock device selection, HTTP
replays, Linux process lifecycle checks and the Host CPU comparison suite.
Use a filesystem that supports large sparse files. The optional second command adds
the real tokenizer, template and synthetic images and video. Install Jinja2,
Pillow, tokenizers and FFmpeg before that run. Neither command fetches weights.

```sh
bash rust/check.sh
export TARNIK_TOKENIZER_DIR="$PWD/models/tokenizer-compat"
(cd "$TARNIK_TOKENIZER_DIR" && sha256sum tokenizer.json chat_template.jinja)
bash rust/check.sh
```

The [reference tokenizer revision](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/tree/19470ce0e2f23c891123b288879d9396980a437e/tokenizer-compat)
uses these input hashes. Other templates and vocabulary files require separate comparisons.

| Input | SHA-256 |
| --- | --- |
| tokenizer.json | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |
| chat_template.jinja | `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0` |

Measure HTTP overhead from the same repository with the same tokenizer.
Write the reports outside the checkout. Each round starts a fresh server.
Each workload verifies the prompt IDs, phase limits, streamed content and usage.

```sh
out=$(mktemp -d)
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --rounds 5 --warm 4 > "$out/python.json"
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --rounds 5 --warm 4 --server rust/target/release/tarnik-server > "$out/rust.json"
```

The worker replays synthetic tokens at pipe speed. These timings measure the
HTTP stack, template, tokenizer and process boundary only. Native platform
tests, model quality, GPU resource use and inference performance are separate
release checks. Before distributing any binary, review the licenses and notices
for the selected target's locked dependencies in addition to the repository
license and [third-party notices](../THIRD_PARTY_NOTICES.md).
