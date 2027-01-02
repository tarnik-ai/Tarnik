# Tarnik safety, privacy and reporting

Tarnik runs inference on your local engine. The Python server and the [Rust server](../rust/README.md) expose local health and performance metrics. Downloads, updates and optional web searches can contact external services.

---

## 1. Network Exposure & Authentication Defaults

| Mode | Bind Address | Authentication | Intended Use |
|---|---|---|---|
| **Default local launcher** | `127.0.0.1:8080` | Keyless access requires a loopback connection, a matching local Host and port, and a direct client or same-origin page. | Local clients and browser UI |
| **Phone / LAN (`tarnik --phone` / `--lan`)** | `0.0.0.0:8080` | Remote clients need `Authorization: Bearer <token>` or `x-api-key` for protected routes. | Private Tailscale mesh or trusted home LAN |

Use a protected endpoint such as `/v1/models` when checking remote access. `/health` can return a minimal liveness response without a key.

The standalone [IQ RAM example](../run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh) can bind to all IPv4 interfaces when it finds a key in `QWEN4_API_KEY` or `~/.qwen4_fast/launcher-key`. Set `QWEN4_HOST=127.0.0.1` explicitly for a local run.

### Browser access and CORS

Without an API key, both servers reject non-loopback binds and refuse to enable CORS. The built-in chat page works on its own HTTP origin. A page on another port, even on `localhost`, is cross-origin.

With a key, `--host 0.0.0.0` defaults to `--cors '*'` for HTTP(S) origins. Other binds default to browser origins on `localhost`, `127.0.0.1` and `[::1]`. **Every cross-origin API call needs a valid key**, including calls to the loopback interface. Browsers can send an allowed `OPTIONS` preflight without a key. A rejected origin gets no CORS headers. `/health` can still return bare liveness without exposing model details.

Set `QWEN4_API_KEY` in the server environment. Add one of these options to `tarnik serve`, `tarnik serve --rust`, `tarnik serve --python` or `tarnik-server`.

- `--cors https://ai.tarnik.au` permits that site alone for cross-origin access.
- `--cors 'https://app.example,http://localhost:3000'` permits two origins. Include the scheme and any non-default port. Leave out paths and credentials.
- `--cors none` disables CORS even on `0.0.0.0`.
- `--cors '*'` permits all valid HTTP(S) origins with a key. Only provide the key to sites you trust.

An explicit list replaces the defaults. The CLI takes precedence over the Rust profile or TOML setting (`cors = "https://ai.tarnik.au"`), then `QWEN4_CORS_ORIGINS`, then the bind default. Keep keys out of TOML. Restart the server to apply changes.

**Operational recommendations**
- **Prefer Tailscale over raw LAN or port-forwarding.** When Tailscale is installed, `tarnik --phone` automatically detects your `100.x.y.z` Tailscale IP so traffic stays end-to-end WireGuard-encrypted.
- **Do not expose port `8080` directly to the public internet.** Both servers use plain HTTP. For remote clients behind a reverse proxy, [terminate TLS and enforce access control](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html#https) at the proxy. Check its [upstream Host header](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_set_header). The server may treat the proxy as a local client when it connects over loopback.
- **Optional web search.** Inference runs locally. When you enable Web Search, the chat UI sends a search query through `/v1/search` to DuckDuckGo. The query can include the first 300 characters of your message. Leave search off for private prompts. Downloads, updates and installation can also contact external services.

---

## 2. Tool configuration and backups

Run `tarnik connect <tool>` to preview the endpoint, target paths and sample settings. The preview is illustrative. Add `--write` to apply settings and `--check` to send test requests. Project setup can also write these files.

- OpenCode updates the project’s `opencode.json`. Claude Code updates `.claude/settings.local.json` and may set the onboarding flag in `~/.claude.json`.
- Codex updates the `qwen4_fast` provider and profile in `~/.codex/config.toml`. It adds a project profile in `.codex/config.toml` only if no root profile is set. Both configurations are validated before writing. Safe TOML merging needs Python 3.11+ or `tomli`.
- Pi updates `~/.pi/agent/models.json`. Hermes updates the model settings in `~/.hermes/config.yaml`, which can change the default model.
- Managed values may change. Before replacing an existing configuration, the launcher saves a sibling `.bak` or numbered backup. Files are replaced individually. Review each changed file and restore its backup if needed.

---

## 3. Weight Provenance, Integrity & Licensing

- **License:** Both the `qwen4_fast` codebase and pre-packed weights in [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) are distributed under **Apache-2.0**.
- **Upstream Weight Lineage:**
  - `nvfp4/` — packed via `tools/pack_weights.py` from [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
  - `iq3_xxs/` — packed via `tools/pack_gguf_iq.py` from [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
  - `tokenizer-compat/` — derived directly from official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
  - You can also re-pack directly from upstream safetensors or any GGUF quant (`IQ4_XS` through `Q8_0`) offline using `tools/pack_weights.py` / `tools/pack_gguf_iq.py`.
- **Download integrity.** The installer checks size and digest before publishing a downloaded file. Offline discovery checks local files and sizes, including the chat template and all 128 NVFP4 PLE shard headers. Legacy offline caches may lack digests. Benchmark and evaluation loaders disable `trust_remote_code` by default. Use trusted models and templates.
- **Binary Provenance & SHA-256 Verification:** Prebuilt release archives (`qwen4_fast-linux-x86_64.tar.gz`, `qwen4_fast-windows-x86_64.zip`, `qwen4_fast-macos-arm64.tar.gz`) are built transparently in GitHub Actions (`.github/workflows/build-release.yml`) alongside `SHA256SUMS.txt` and `release-manifest.json`. Both `deploy.sh` and `deploy.ps1` verify SHA-256 checksums against `SHA256SUMS.txt` before extracting binaries and refuse mismatched archives. You can pin a specific release tag via `QWEN4_RELEASE_TAG=v0.3.0`, or compile locally from source with `bash deploy.sh --build-from-source`.

---

## Offline evaluation of generated Python

The repository's HumanEval, LiveCodeBench and generated-project graders run generated Python with Linux `bwrap` (Bubblewrap), unprivileged user namespaces, and `/usr/bin/python3`. The runtime needs `--disable-userns` support. The runner clears the environment, creates a new network and PID namespace, mounts system libraries and the candidate read-only, provides a disposable `/tmp`, and bounds time, memory, file size and process creation. It aborts when isolation cannot start. No packages are installed by these tools. GSM8K and ordinary inference do not require Bubblewrap.

Use a dedicated evaluation machine for untrusted submissions. Namespace isolation shares the host kernel and does not establish that a candidate is honest. Verify the dataset version, keep private inputs and logs outside published artifacts, and inspect failed executions before treating results as comparable. The desktop service does not execute these graders.

## 4. Agentic Coding & Tool-Execution Boundaries

- **Inference-only server:** `qwen4_fast` generates token completions and parses structured `<tool_call>` payloads; it **never executes shell commands, edits files, or accesses the network on behalf of the model**.
- **Execution happens in your client harness:** Tools such as OpenCode, Claude Code, Codex CLI, Cline, and Hermes execute commands and file edits under *their* permission prompts and sandboxes.
- **Recommended safeguards:**
  - Work inside version-controlled `git` repositories so every agentic diff is reviewable and reversible.
  - Keep tool-approval prompts enabled when working on repositories containing secrets, deployment credentials, or untrusted third-party code (prompt injection in source files/issues can manipulate local models just like cloud models).
  - Use containers or isolated workspaces when running autonomous benchmark/test loops.

---

## 5. Model Behavior & Optional `--cvec` Disclosure

- The `iq3_xxs/` weight pack derives from `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` (an abliterated community quant of `Qwen4-35B-A3B`), and `qwen4_fast_iq` supports an optional `--cvec` activation-steering vector for local research (`0.00 ms` latency overhead).
- If you require standard upstream alignment behavior, pack an unmodified upstream GGUF (such as `Unsloth UD-Q4_K_M` or `Q4_K`/`Q6_K`/`Q8_0`) via `tools/pack_gguf_iq.py`, or run the `nvfp4/` track on 32 GB+ Blackwell GPUs. Users are responsible for complying with applicable laws and organizational policies in their deployment environment.

---

## 6. Reporting Security Issues

If you discover a security vulnerability (for example in `tools/serve.py` request handling, authentication, path validation, or native binary memory safety), please report it privately via **GitHub Security Advisories** on [`tarnik-ai/Tarnik`](https://github.com/tarnik-ai/Tarnik/security) rather than opening a public issue.
