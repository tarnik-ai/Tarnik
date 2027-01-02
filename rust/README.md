# Tarnik AI Inference Engine Rust server

The server speaks the [native worker protocol](../docs/native-stdin.md).
By default it reuses one local engine, a local Qwen tokenizer and the bundled chat UI.
The Linux SM86 source helper builds the server and [Rust Host](host/README.md) together. Other installations keep their existing defaults. The Host can also be tested with
either frontend. The Rust server does not require this engine build.
Use a separate loopback port for comparisons. The Rust executable needs no Python interpreter.

Two standalone CPU libraries provide [EXLR8 v4 expert and model math](exlr8/README.md)
and [Tekken v15 text encoding](tekken/README.md). They carry no weights or
vocabularies. [Nano text chat](#mistral-5-nano-text-chat) requires an explicit
worker, tokenizer and model switch.

## CLI and profiles

The CLI and server share the `tarnik-launch` resolver and TOML profiles.
[Tarnik AI Studio](https://github.com/tarnik-ai/tarnik-studio) is a separate desktop
application. This workspace contains no desktop GUI or Slint dependency.
For Linux SM86, build and then run `bash tools/tarnik-linux-sm86.sh install`.
The versioned user installation includes `tarnik`, the permanent `qwen4` alias,
`tarnik_iq`, the server, profiles and Python tools. See the [upgrade and rollback guide](../README.md#install-the-cli-from-main).
For other source builds, run `python3 tools/scaffold.py --install-shim` with the project interpreter.
Add `~/.local/bin` to PATH on Linux and macOS. On Windows add the `bin` directory
under `%USERPROFILE%\.tarnik` or the existing `%USERPROFILE%\.qwen4_fast`.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-cli -p tarnik-server
tarnik profiles
tarnik hardware
```

The native `rust/target/release/tarnik` runs its adjacent Rust server by default.
It finds `tools/scaffold.py` relative to the installation for management commands
and `serve --python`. Set `QWEN4_PYTHON` to specify the interpreter. The installed
launcher supports Python-only systems and selects Rust automatically for paired
Linux IQ builds. Rust foreground launches and previews use the same TOML settings.
Pass `--no-config` to skip the user configuration.

## Build and preview

Run from the repository root with Rust 2024, Cargo and a C toolchain. The reference
build used Rust 1.101. The lockfile pins the dependency graph. Add `--offline`
after a successful fetch to prohibit Cargo network access.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server
server=rust/target/release/tarnik-server
"$server" --version
```

Cargo builds the server only. For [CPU checks without a device or weights](#reproduce-on-linux-without-a-gpu), run `bash rust/check.sh` on Linux.

The following CUDA IQ preview needs a native `tarnik_iq` or legacy `qwen4_fast_iq` executable
(`.exe` on Windows) in the repository root and the `models/tokenizer-compat/`
directory. On Apple Silicon use the Metal executable and `--track metal`.
Built-in launch plans can query device information.

```sh
"$server" --engine-dir . --models-dir ./models --track iq3_xxs --dry-run --json
```

The preview resolves the command without starting a worker. It cannot verify
model or device compatibility. Both servers
emit `schema_version: 1` with the resolved backend, model, PLE, draft,
KV type and arguments. Custom worker commands and their parameters stay hidden.
With `--dry-run --json` a configuration failure returns a nonzero exit code
and writes a JSON error with `code`, `option` and `message` to stderr.
Add `--validate-models` to inspect [model headers and tensor ranges](hostio/README.md)
before a preview or launch. This optional check applies only to built-in
commands. Use `--dry-run --json --validate-models` for a read-only check.
With CUDA IQ and `--mmproj PATH`, Rust previews include `vision_device` and
`vision_startup_vram_mib_estimate`. CUDA vision uses about 181 MiB of initial
buffers at the default grid. `--vision-cpu` (`vision_cpu = true` in TOML) keeps
the encoder in system RAM and adds zero GPU buffers at startup. The worker loads
vision before sizing resident experts, so `--vram-reserve-mb` stays available
for later allocations such as image features and larger grids. The estimate
excludes CUDA library overhead and does not guarantee a fit.

Use the same local native build and files for both servers. The normal model
layout is described in the [installation guide](../install.md).

On a provisioned host, start the foreground service and use the
[HTTP examples](../README.md#getting-started) with port 18080. Only one
server should own the worker and its GPU memory at a time.

```sh
"$server" --engine-dir . --models-dir ./models --track iq3_xxs --port 18080
```

On Linux SM86, run `bash tools/tarnik-linux-sm86.sh build` from the source root.
The helper stages builds in `rust/target/sm86` and checks the CLI, server and IQ
worker before publishing their version and SHA-256 digests in
`rust/target/release/.tarnik-sm86`. Rebuild the pair after replacing any of the
three files or upgrading from a version-only marker. Linux IQ launches through `tarnik serve`,
`tarnik api`, `tarnik chat`, `tarnik opencode` and the shell examples then use the
Rust pair. The standalone server uses its adjacent IQ worker by default.
Explicit `--engine-dir` and TOML settings take precedence. The launcher keeps
existing Python installations unchanged until this build succeeds.
For `bash tools/tarnik-linux-sm86.sh preview` and `serve`, CLI flags override TOML. The helper uses `QWEN4_PORT` or 18080 only when neither specifies a port. The default host is `127.0.0.1`.

For a server-only build, place `--rust` first after `tarnik serve`. A script-only
installation needs a separately built `rust/target/release/tarnik-server`
(`.exe` on Windows) under that root. The launcher reports the expected path
if the executable is missing. This is a foreground command, outside daemon
management. Use `tarnik serve --python` for the original Python command.

```sh
tarnik serve --rust --models-dir ./models --track iq3_xxs --dry-run --json
```

Use Ctrl+C to stop. To roll back, start the same native engine through
`python3 tools/serve.py --models-dir ./models --track iq3_xxs --port 18080`.
For the Linux SM86 migration, use the Python server and native engine from
[v0.6.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.1) as the comparison baseline.
The two servers use the same local file layout. No model conversion is required.

To run the Rust server in the background, build the matching executable above
and use the existing launcher. The API command also sets up the specified project.

```sh
tarnik api --rust --models-dir ./models --track iq3_xxs --port 18080 --project ./my-project
tarnik status
tarnik stop --port 18080
```

A user can run one managed daemon at a time. Stop it before switching ports.
Use ports 1–65535 for background commands. Foreground servers still accept
port 0 for an OS-assigned port. `tarnik chat --rust` and `tarnik opencode --rust`
use the same daemon. The launcher writes `server.log` in `~/.tarnik` or the existing `~/.qwen4_fast` and opens the browser for
`chat`. For a foreground Qwen session, pass `--open` to launch the desktop
browser after the worker is ready. It uses the bound port, including any
fallback selected by `--auto-port`. On Linux this requires a graphical
session with `xdg-open`. A dry run never opens a browser.
Full Rust health responses identify the server with `"server":"rust"`.
Conflicting or unidentified servers are left running. Stop the daemon explicitly
or use Ctrl+C in its foreground terminal before changing servers. Use `--python`
on the next launch to return to Python. The example scripts select the same
fallback when `QWEN4_PYTHON` points at your Python interpreter. This requires
the original engine at the source root, built with `bash tools/build_iq.sh`.

* The CLI reports the server version. `GET /version` reports the worker's
  version. `/health`, `/v1/models`, `/v1/telemetry` and `/metrics` expose
  health, discovery, device data and counters. See the [telemetry field
  reference](../docs/api-telemetry.md) for model aliases, worker settings and
  PCIe measurements. Unavailable readings can be absent or null.
  Set `QWEN4_API_KEY` before binding a non-loopback address or enabling CORS.
  Only local clients and the same-origin UI can use loopback without a key.
  With a key, `--host 0.0.0.0` defaults to `--cors '*'`. To restrict browser
  access, use `--cors https://ai.tarnik.au` or `cors = "https://ai.tarnik.au"`
  in TOML. See [browser access and CORS](../docs/SAFETY.md#browser-access-and-cors).
  Provide your own TLS termination for remote traffic.
* Chat, Responses and Messages support synchronous JSON and SSE. See the
  [tool contract](../docs/tool-call-contract.md). The Qwen template preserves
  integer tool arguments up to 4,300 decimal digits, including nested values.
  Beyond 128 bits they support rendering only. With an actual `--mmproj` worker,
  the last user turn may include inline images. Use `input_image` with a data URL
  in Responses or an `image` block with a base64 source in Messages. The latter
  also works in `/v1/messages/count_tokens`. Remote URLs and nested tool media
  are unsupported. Video data URLs remain Chat-only and require FFmpeg with
  the `fd` protocol. JPEG decoder rounding can affect RGB bytes.
* Use `max_tokens` or the API-specific completion limit. With thinking enabled,
  the defaults request up to 32,768 tokens, reserving 512 for the answer on
  long generations. A smaller request, context or explicit thinking budget
  changes the first phase. Both phases and any injected closing tokens count
  towards the output limit.
* The server admits up to 16 requests and serializes generation, including
  continuations. The worker read timeout defaults to 1,800 seconds and can be
  changed via `QWEN4_ENGINE_READ_TIMEOUT`. Disconnects cancel queued work.
  After a stop string, loop guard or cancellation, the server waits up to
  two seconds or the configured read timeout, whichever is shorter, for the
  worker to finish. If it has to discard the worker after an early stop, it
  counts accepted tokens without estimating their speed. The next request
  starts a fresh worker.
  The server tokenizes each rendered Qwen prompt in full. The worker can
  still receive just the changed suffix through the native delta protocol.
* `--engine-cmd` supplies the worker argv directly. It bypasses built-in model
  selection and stays hidden in previews. Use `--tokenizer DIR` for its local
  tokenizer. Foreground diagnostics go to stderr by default. Use
  `--log-file PATH` to append a copy, including raw worker stderr.
  The worker may print local paths or other sensitive information.
  Keep logs private. `--no-log-file`, an empty path or a dry run disables
  the mirror. If the file cannot be opened or written, the service continues
  with stderr.
* An explicit POST to `/v1/search` or `/search` sends the query to DuckDuckGo's
  HTTPS HTML endpoint. It uses one provider, no redirects and no proxy.
  The offline suite verifies request validation and synthetic HTML responses.
  It does not test the live service.

For a CPU-only model run, the [Qwen4 EXLR8 example](exlr8/README.md#connect-the-qwen4-cpu-reference-to-the-shared-server)
provides an optional greedy worker for a verified local v3-32g or v3-24g directory.

## Mistral 5 Nano text chat

Use the [offline Nano reference](exlr8/README.md#offline-nano-text-reference)
to check the local files and selected profile first. From the repository
root, set `MODEL` to that same directory, including the pinned `tekken.json`.
After building the server above, start a separate foreground process.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-exlr8 --example nano_text
worker="$PWD/rust/target/release/examples/nano_text"
profile="$MODEL/manifests/exlr8-manifest-k1p5.json"
rust/target/release/tarnik-server --mistral-nano --tokenizer "$MODEL" \
  --host 127.0.0.1 --port 18081 --max-tokens 1 \
  --engine-cmd "\"$worker\" \"$MODEL\" \"$profile\" --serve-stdin --max-seq 256"
```

Use a one-token probe from another terminal. Even short prompts can take
minutes on CPU. The worker keeps open files and resets the prefix per turn
by default. For a single trusted conversation, see the EXLR8 worker's
[optional prefix reuse](exlr8/README.md#connect-the-qwen4-cpu-reference-to-the-shared-server).

```sh
curl -fsS http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low","temperature":0,"max_tokens":1}'
```

* Only text Chat (JSON or SSE), health, version, models and metrics are
  available. Use string content and a final user turn. The default model ID
  is `mistral-5-nano`. The tokenizer accepts `low`, `high` (default) and
  `max` for `reasoning_effort`. This setting goes into the prompt.
* Decoding is greedy. Use one of `max_tokens` and `max_completion_tokens`.
  Streaming accepts `stream_options.include_usage`. Generated special tokens
  including EOS count toward usage and are omitted from text. Tools, media,
  sampling, Qwen thinking controls and unknown fields are rejected.
* The server reserves 16 positions and clamps generation to the remaining
  context. A server `--max-seq` may lower the worker limit. The example
  takes the limit from the worker command. Use `--dry-run --json` to verify
  the launch settings and tokenizer without starting the worker.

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
Write the reports outside the source tree. Each round starts a fresh server.
Each workload verifies the prompt IDs, phase limits, streamed content and usage.

```sh
out=$(mktemp -d)
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --rounds 5 --warm 4 > "$out/python.json"
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --rounds 5 --warm 4 --server rust/target/release/tarnik-server > "$out/rust.json"
```

For an end-to-end tool session, compile the CPU fixture and pass it to
the same benchmark. This runs six `lookup` calls with growing synthetic
results followed by an answer. The client reuses the actual tool calls.
The native parser checks every reconstructed prompt ID and thinking limit
against the full template. Replies stop naturally before those limits.

```sh
out=$(mktemp -d)
c++ -std=c++17 -O3 -Icsrc tests/tool_stream_fixture.cpp -o "$out/agent"
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --agent-worker "$out/agent" --rounds 5 --warm 4 > "$out/python-tools.json"
python3 -m tools.bench_server_cpu --tokenizer "$TARNIK_TOKENIZER_DIR" \
  --agent-worker "$out/agent" --rounds 5 --warm 4 \
  --server rust/target/release/tarnik-server > "$out/rust-tools.json"
```

Each tool session includes local HTTP and client history assembly. The
report records first and last time to first token, per-turn times, bytes
in each worker command, prompt and output counts, and server memory.
Cold samples are the first session after readiness. Startup is separate.
The worker replays synthetic tokens at pipe speed. These timings measure the
HTTP stack, template, tokenizer and process boundary only. Native platform
tests, model quality, GPU resource use and inference performance are separate
release checks. Before distributing any binary, review the licenses and notices
for the selected target's locked dependencies in addition to the repository
license and [third-party notices](../THIRD_PARTY_NOTICES.md).
