# Tarnik AI Inference Engine troubleshooting

Check the [native engine and model compatibility table](native-compatibility.md)
before choosing a binary, quantization or PLE format.

Start every diagnosis with the built-in health check and daemon log:

```bash
tarnik doctor                 # checks GPU/Metal, binary, shared cache, port, and live /health
tarnik status                 # shows warm daemon PID, port, backend, and context window
data="$HOME/.tarnik"
if [[ -e $HOME/.qwen4_fast || -L $HOME/.qwen4_fast ]]; then data="$HOME/.qwen4_fast"; fi
tail -n 80 "$data/server.log"
```

---

## 1. Installation & Weight Downloads

### Weight cache diagnostics

`tarnik doctor` reports the cache separately from the resolved model directory and filename. A broken link needs its target restored. A missing `.complete.json` means the download sizes are unknown. A mismatch means the manifest is invalid or file sizes differ. A successful size check does not verify the contents. The inference KV cache is independent of these checks.

### Slow weight downloads or `hf_xet` fallback
`tools/download_weights.py` tries `hf_xet` for fresh large downloads when available. The HTTP fallback uses up to eight concurrent byte ranges by default for files of at least 64 MiB. Set `--workers 1` on the downloader to limit HTTP transfers to one at a time.
- **Speed up rate-limited downloads:** export a free Hugging Face read token (`export HF_TOKEN=hf_...` on Linux/macOS, `$env:HF_TOKEN="hf_..."` in PowerShell) before running `install.sh` / `deploy.ps1`.
- **Ensure `hf_xet` is installed in the isolated venv:**
  ```bash
  "$data/venv/bin/python" -m pip install -U huggingface_hub hf-xet
  ```

### Interrupted download (`Ctrl+C` or network drop)
Re-run the installer with the same model directory. The HTTP downloader resumes a sequential `.part` from its current length. For preallocated files it uses `.part.json` to fetch missing ranges, even after a change to `--workers`. An interrupted range may be fetched again. If the server ignores range requests, the file restarts from the beginning. The downloader checks the digest before replacing the destination and records completed installs in `<track>/.complete.json`.

### Avoiding duplicate 27–45 GB downloads across clones
Tarnik keeps weights in a per-user cache (`~/.tarnik/models` or the existing `~/.qwen4_fast/models`) and automatically detects legacy `./models` or `~/qwen4_fast/models` folders. To move the cache to a secondary SSD:
```bash
export QWEN4_MODELS_DIR="/mnt/nvme/qwen4_models"
bash deploy.sh --serve --models-dir "$QWEN4_MODELS_DIR"
```

### Windows PowerShell execution policy or `tarnik` not found
- If running `deploy.ps1` locally is blocked by execution policy:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\deploy.ps1
  ```
- On main, `deploy.ps1` installs `tarnik.cmd` and its compatibility alias `qwen4.cmd` into `%USERPROFILE%\.tarnik\bin` (or the existing `%USERPROFILE%\.qwen4_fast\bin`) and creates `Start Tarnik.cmd` on the Desktop. Put the bin directory first on your user `PATH` and reopen PowerShell. Check `Get-Command tarnik` if another installation takes precedence.
- To repair the launchers from a source installation, run `python tools\scaffold.py --install-shim` using its interpreter. Older pinned tags retain their own commands. To uninstall the launchers, stop your daemon, verify their paths and remove the two scripts and the desktop shortcut. Restore any previous commands from their backups. Keep the model cache.

---

## 2. NVIDIA CUDA & VRAM Issues

### `libcublas.so.12: cannot open shared object file` (Linux without CUDA Toolkit)
`deploy.sh` checks `ldd` on prebuilt binaries and automatically installs lightweight `nvidia-cublas-cu12` / `nvidia-cuda-runtime-cu12` wheels into `~/.qwen4_fast/venv` (zero full CUDA Toolkit required). If you run `./qwen4_fast_iq` manually outside `tools/serve.py`, add the wheel library path:
```bash
export LD_LIBRARY_PATH="$("$data/venv/bin/python" -c 'import glob,os,site; print(":".join(glob.glob(os.path.join(site.getsitepackages()[0],"nvidia","*","lib"))))'):${LD_LIBRARY_PATH:-}"
```

### Blackwell (`RTX 50xx` / `RTX PRO 4500`) driver or `--build-from-source` errors
- The NVFP4 release targets [exact compute capability 12.0](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (`sm_120a`). Check the selected device with `nvidia-smi --query-gpu=index,compute_cap --format=csv`. Auto selection prefers NVFP4 at 28,000 MiB or more on 12.0. When a different capability is detected, install matching IQ weights and a compatible IQ binary. For a custom NVFP4 build that matches your GPU, select `--track nvfp4` explicitly or set `--engine-cmd`.
- Prebuilt `qwen4_fast` (`sm_120a`) requires an **NVIDIA R570+ driver** supporting CUDA 12.8+ (check with `nvidia-smi`).
- Local compilation with `--build-from-source` requires **CUDA Toolkit 12.8+** (`nvcc --version`).

### Out of Memory (OOM) on 12 GB GPUs (`RTX 3060 / 3080 Ti / 4070 Ti / 5070`)
- Ensure the hot-expert routing profile is enabled (`--expert-profile profiles/expert_profile_q4ep.bin`) and KV cache is `--kv int8` (at `64K`–`128K`) or `--kv int4` (at `256K`). This caps VRAM at `11.63 GiB`.
- Close GPU-heavy background apps (browsers with hardware acceleration, games, other local LLMs).
- **Host System RAM:** 12 GB GPUs place the `10.73 GiB` PLE table, `0.95 GiB` `token_embd`, and cold expert tail in zero-copy UVA pinned host RAM. **32 GB system RAM is strongly recommended** (16 GB hosts may hit OS paging).

### Windows WSL2 memory cap (`Cannot allocate pinned UVA memory`)
By default, WSL2 caps Linux VM memory at 50% of Windows host RAM, which can reject pinned UVA allocations (`11–21 GiB`). Increase the limit in `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown`:
```ini
[wsl2]
memory=24GB
```
*(Or run natively on Windows via `deploy.ps1`, which avoids WSL2 memory overhead completely.)*

### Multi-GPU machines (picking a specific GPU)
`deploy.sh` and `tools/serve.py` automatically select your highest-VRAM NVIDIA GPU unless `CUDA_VISIBLE_DEVICES` is set:
```bash
CUDA_VISIBLE_DEVICES=1 tarnik opencode
```

---

## 3. Apple Silicon Metal Issues (`macOS arm64`)

### Desktop stutter or memory pressure on 16 GB Macs
Wave 13 enforces a safe **`9.76 GiB`** desktop wired ceiling (`phys_footprint ≈ 9.8–10.0 GiB`, well below M2 Pro 16 GB's `11.84 GiB` `recommendedMaxWorkingSetSize`).
- Keep default **`--max-seq 16384 --kv int8`** on 16 GB Macs (use `65536` on 24 GB+ Macs).
- If heavy apps (Docker Desktop, Android Studio, local VMs, or 50+ browser tabs) hold >6 GB of wired/compressed RAM, close them before starting the daemon.
- Never override `--max-seq` past your unified RAM tier; exceeding `recommendedMaxWorkingSetSize` triggers macOS kernel paging and destroys throughput.

### Building `qwen4_fast_metal` from source fails
A matching prebuilt `qwen4_fast_metal` can run without Xcode. If you pass `--build-from-source` or run `make -f Makefile.metal`, install Xcode Command Line Tools first:
```bash
xcode-select --install
make -f Makefile.metal
```

---

## 4. Local Server, Context Limits & Coding Tools

### `Port 8080 is already in use`
- Check if Tarnik AI Inference Engine is already running (`tarnik status` / `tarnik stop`).
- Or pass `--port 8081` (or let `tools/serve.py --auto-port` pick the next open port automatically).

### `context_length_exceeded` in OpenCode / Claude Code / Codex
`tools/serve.py` validates prompt length before generation and returns a structured OpenAI/Anthropic `context_length_exceeded` error so clients like OpenCode trigger **automatic conversation compaction**.
- On 16 GB Macs, the default context is `16,384` tokens (compact more frequently or start a fresh thread for large codebases).
- On 12–16 GB NVIDIA GPUs, increase context up to `256K` with `--kv int4`; on 24–48 GB GPUs, up to `1M` with `--kv int4`.

### Claude Code prompts for Anthropic cloud login
Run `tarnik connect claude --write --check`. It writes project-local `.claude/settings.local.json` (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, `ANTHROPIC_AUTH_TOKEN=local`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`) and seeds `"hasCompletedOnboarding": true` in `~/.claude.json` if missing.

### Phone / Tailscale QR returns `401 Unauthorized`
Off-localhost requests require the persistent Bearer token displayed when launching `tarnik --phone` (`Authorization: Bearer <token>` or `x-api-key: <token>`). Loopback (`127.0.0.1`) requires no key. Re-run `tarnik --phone` to print the current URL, QR code, and token.

### Updating to the latest release
```bash
tarnik update --check
tarnik update
```

Tarnik checks [stable releases](https://github.com/tarnik-ai/Tarnik/releases) by default. Before the first stable release, select a published candidate with `QWEN4_RELEASE_TAG` or [build from source](../install.md). A missing tag, platform archive or SHA-256 entry is a failed update. Keep the working installation and check the release page before retrying. Never substitute an upstream binary. The updater replaces binaries only. Use launcher scripts from the same tag. See [installation and rollback](releases/0.5.0/RELEASE-READINESS.md).

`QWEN4_RELEASE_API_URL` selects a custom release feed. Only set it for a trusted source.
