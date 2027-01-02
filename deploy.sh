#!/usr/bin/env bash
# Fast, resumable one-command deploy for Tarnik (Linux CUDA + macOS Apple Silicon Metal).
# Tarnik is the independent public project derived from qwen4_fast (see README).
# Tarnik modifications: verify release swaps and select the Linux SM86 source pair.
# Flow:
#   1. Instant hardware/RAM/VRAM & shared-cache preflight (zero double-downloads across clones).
#   2. Up-front interactive choices (~8s): client/harness, project folder, CLI install, phone QR.
#   3. Isolated lightweight venv (tokenizers + jinja2 only; zero PyTorch / global pip pollution)
#      + fast SHA-256-verified prebuilt release binary with automatic tag-tracked upgrades
#      & .prev atomic swap (1-2s; --build-from-source available).
#   4. Aggregate GB / MB/s / ETA resumable weight download (shared user cache).
#   5. Install tarnik, then launch the server and selected coding client.
# Legacy compatibility: QWEN4_* env vars, ~/.qwen4_fast cache/state paths, qwen4_fast_*
# binary/asset names and the `qwen4` alias are retained.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Source repo defaults to the Tarnik organization; QWEN4_REPO_* kept for compat.
REPO_OWNER="${QWEN4_REPO_OWNER:-tarnik-ai}"
REPO_NAME="${QWEN4_REPO_NAME:-Tarnik}"
RELEASE_REPO="${REPO_OWNER}/${REPO_NAME}"
# Model weights remain hosted upstream; override QWEN4_HF_REPO if mirrored.
HF_REPO="${QWEN4_HF_REPO:-chenwainuo/Qwen4-35B-A3B-qwen4_fast}"
MODELS_DIR="${QWEN4_MODELS_DIR:-}"
TRACK="auto"
SKIP_RUN=0
SERVE=0
SERVE_HOST="127.0.0.1"
SERVE_PORT="8080"
PREC_FLAG="--fp6"
HARNESS="auto"
PROJECT_NAME=""
PHONE=0
BUILD_FROM_SOURCE=0
FORCE_UPGRADE=0
[[ "${QWEN4_FORCE_BINARY_UPDATE:-0}" == "1" ]] && FORCE_UPGRADE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)        MODELS_DIR="$2"; shift 2 ;;
    --repo)              HF_REPO="$2"; shift 2 ;;
    --track)             TRACK="$2"; shift 2 ;;
    --fp4)               PREC_FLAG="--fp4"; shift ;;
    --fp6)               PREC_FLAG="--fp6"; shift ;;
    --skip-run)          SKIP_RUN=1; shift ;;
    --bench)             shift ;;  # Default action unless --serve or --skip-run is set.
    --serve)             SERVE=1; shift ;;
    --harness)           HARNESS="$2"; SERVE=1; shift 2 ;;
    --project)           PROJECT_NAME="$2"; SERVE=1; shift 2 ;;
    --phone|--lan)       PHONE=1; SERVE=1; shift ;;
    --host)              SERVE_HOST="$2"; shift 2 ;;
    --port)              SERVE_PORT="$2"; shift 2 ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    --force-upgrade)     FORCE_UPGRADE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash deploy.sh [options]
  --serve                 Launch local server + interactive harness & project scaffolder (skips 3-min bench)
  --harness <name>        opencode (recommended) | browser | api
  --project <name>        Create/open project folder (sibling ../<name> or absolute path)
  --phone / --lan         Enable Tailscale/LAN phone access with Bearer token + terminal QR code
  --models-dir <dir>      Override shared weight cache (default: reuse or ~/.tarnik/models)
  --track <t>             auto|nvfp4|ud_iq4_xs|iq3_xxs
  --fp6 | --fp4           Blackwell precision preset (default: --fp6)
  --bench                 Run full 0-diff parity + step profile benchmark
  --skip-run              Install engine, weights and tarnik without launching the server
  --build-from-source     Build locally. Linux SM86 IQ uses Rust when Cargo is available.
  --force-upgrade         Re-download the prebuilt engine even if already installed
  QWEN4_RELEASE_TAG       Exact prebuilt release tag (default: latest stable)
  --host / --port         Server bind host & port (default: 127.0.0.1:8080)
EOF
      exit 0 ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
  esac
done
if (( SKIP_RUN )); then SERVE=0; fi

echo ""
echo "=== Tarnik AI Inference Engine Setup ==="

if [[ -e .git && "${BUILD_FROM_SOURCE}" == 0 ]]; then
  EXPECTED_ORIGIN="${QWEN4_REPO_URL:-https://github.com/${RELEASE_REPO}.git}"
  ORIGIN="$(git remote get-url origin)"
  if [[ "${ORIGIN%.git}" != "${EXPECTED_ORIGIN%.git}" ]]; then
    echo "ERROR: This checkout uses a different origin. Select the correct QWEN4_DIR or QWEN4_REPO_URL." >&2
    exit 1
  fi
  if [[ -n "${QWEN4_RELEASE_TAG:-}" ]]; then
    if ! PIN="$(git rev-parse --verify "refs/tags/${QWEN4_RELEASE_TAG}^{commit}")" || [[ "$(git rev-parse HEAD)" != "${PIN}" ]]; then
      echo "ERROR: Check out ${QWEN4_RELEASE_TAG} before installing its binaries or run install.sh." >&2
      exit 1
    fi
  fi
fi

# ----------------------------------------------------------------------------
# Helper: Isolated lightweight Python venv (tokenizers + jinja2 ONLY; no transformers/PyTorch!)
# ----------------------------------------------------------------------------
STATE_DIR="$HOME/.tarnik"
if [[ -e $HOME/.qwen4_fast || -L $HOME/.qwen4_fast ]]; then STATE_DIR="$HOME/.qwen4_fast"; fi

setup_python_env() {
  local sys_py="python3"
  local check="import tokenizers, jinja2, huggingface_hub, hf_xet; t=tokenizers.Tokenizer(tokenizers.models.BPE({'x':0}, [])); t=t.compile() if hasattr(t,'compile') else t; import sys; sys.exit(0 if t.token_to_id('x') == 0 and list(t.encode('x').ids) == [0] and t.decode([0]) == 'x' else 1)"
  if ! command -v "${sys_py}" >/dev/null 2>&1; then
    echo "ERROR: python3 is required. Please install Python 3.9+ first." >&2
    exit 1
  fi
  local venv_dir="$STATE_DIR/venv"
  if [[ -x "./.venv/bin/python" ]] && "./.venv/bin/python" -c "$check" 2>/dev/null; then
    PY_BIN="./.venv/bin/python"
    return 0
  fi
  if [[ -x "${venv_dir}/bin/python" ]] && "${venv_dir}/bin/python" -c "$check" 2>/dev/null; then
    PY_BIN="${venv_dir}/bin/python"
    return 0
  fi
  # If system python already has all packages, use it directly with zero pip wait
  if "${sys_py}" -c "$check" 2>/dev/null; then
    PY_BIN="${sys_py}"
    return 0
  fi
  mkdir -p "$STATE_DIR"
  if "${sys_py}" -m venv "${venv_dir}" 2>/dev/null && [[ -x "${venv_dir}/bin/python" ]]; then
    PY_BIN="${venv_dir}/bin/python"
    echo "  Installing lightweight tokenizer + fast Xet download deps into ${venv_dir} (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  else
    PY_BIN="${sys_py}"
    echo "  Installing lightweight tokenizer + fast Xet download deps (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary --user tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary --break-system-packages tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  fi
  "${PY_BIN}" -c "$check" || { echo "Tokenizer inference check failed" >&2; exit 1; }
}

# ----------------------------------------------------------------------------
# Helpers: Release tag state, SHA-256 verification & atomic swap (.prev backup)
# ----------------------------------------------------------------------------
release_state() {
  python3 - "${RELEASE_REPO}" "${TARGET_BIN}" "$@" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
import scaffold
try:
    if len(sys.argv) == 3:
        print(scaffold._installed_tag(Path.cwd(), sys.argv[1], sys.argv[2]))
    else:
        scaffold._record_release(Path.cwd(), sys.argv[1], sys.argv[3], sys.argv[2])
except scaffold.ConfigError as exc:
    sys.exit(f"ERROR: {exc}")
PY
}

resolve_latest_release_tag() {
  if [[ -n "${QWEN4_RELEASE_TAG:-}" ]]; then
    echo "${QWEN4_RELEASE_TAG}"
    return 0
  fi
  local eff_url=""
  eff_url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
    --connect-timeout 5 --max-time 10 \
    "https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ "${eff_url}" == *"/releases/tag/"* ]]; then
    local tag="${eff_url##*/releases/tag/}"
    tag="${tag%%\?*}"
    tag="${tag%%#*}"
    if [[ -n "${tag}" ]]; then
      echo "${tag}"
      return 0
    fi
  fi
  local api_json=""
  api_json=$(curl -fsSL --connect-timeout 5 --max-time 10 \
    -H "Accept: application/vnd.github+json" -H "User-Agent: tarnik" \
    "https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/releases/latest" 2>/dev/null || true)
  if [[ -n "${api_json}" ]]; then
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("" if d.get("prerelease") or d.get("draft") else (d.get("tag_name") or "").strip())' "${api_json}" 2>/dev/null || true
  fi
}

install_prebuilt_archive() {
  python3 - "${RELEASE_REPO}" "$1" "$2" <<'PY'
import subprocess, sys, tempfile, urllib.parse
from pathlib import Path
sys.path.insert(0, "tools")
import scaffold
repo, tag, asset = sys.argv[1:]
base = f"https://github.com/{repo}/releases/download/{urllib.parse.quote(tag, safe='')}"
with tempfile.TemporaryDirectory(prefix=".qwen4_upgrade.", dir=Path.cwd()) as tmp:
    for name in (asset, "SHA256SUMS.txt"):
        cmd = ["curl", "-fsSL", "--retry", "2", "--retry-delay", "1", "--connect-timeout", "10",
               "--max-time", "300" if name == asset else "20", f"{base}/{name}", "-o", str(Path(tmp) / name)]
        if subprocess.run(cmd).returncode:
            print(f"ERROR: Cannot download {name} from {base}.", file=sys.stderr)
            # Only a missing archive can fall back to an existing installation.
            sys.exit(2 if name == asset else 1)
    try:
        sums = (Path(tmp) / "SHA256SUMS.txt").read_text(encoding="utf-8")
        scaffold._install_release(Path.cwd(), Path(tmp) / asset, sums, repo, tag)
    except scaffold.ConfigError as exc:
        sys.exit(f"ERROR: {exc}")
PY
}

# ----------------------------------------------------------------------------
# Platform Detection (Apple Silicon Metal vs NVIDIA CUDA)
# ----------------------------------------------------------------------------
IS_MAC_ARM=0
if [[ "$(uname -s)" == "Darwin" ]] && { [[ "$(uname -m)" == "arm64" ]] || [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; }; then
  IS_MAC_ARM=1
  CHIP_NAME=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
  MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)
  MEM_GB=$(( MEM_BYTES / 1073741824 ))
  echo "  Device : ${CHIP_NAME} (${MEM_GB} GiB Unified Memory · Metal 3.1)"
  if (( MEM_GB < 16 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 16 GiB Unified Memory (detected ${MEM_GB} GiB)." >&2
    exit 1
  fi
  TRACK="iq3_xxs"
  SERVE_TRACK="metal"
  if (( MEM_GB >= 32 )); then
    KV_MODE="bf16"; MAX_SEQ=65536
  elif (( MEM_GB >= 24 )); then
    KV_MODE="int8"; MAX_SEQ=65536
  else
    KV_MODE="int8"; MAX_SEQ=16384
  fi
else
  export PATH="/usr/local/cuda/bin:${PATH}"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. An NVIDIA CUDA GPU (8 GB+ VRAM) or Apple Silicon Mac (16 GB+) is required." >&2
    exit 1
  fi
  # Respect CUDA_VISIBLE_DEVICES; otherwise pick the highest-VRAM NVIDIA GPU
  GPU_INFO=$(python3 - <<'PY'
from tools.scaffold import _detect_doctor_gpu
gpu = _detect_doctor_gpu()
if gpu["kind"] != "cuda":
    raise SystemExit("ERROR: No unambiguous visible CUDA GPU. Check CUDA_VISIBLE_DEVICES and nvidia-smi.")
print(f"{gpu['index']}|{gpu['name']}|{gpu['vram_total_mb']}|{gpu['cc_raw']}")
PY
  )
  IFS='|' read -r GPU_IDX GPU_NAME VRAM_MB CC_RAW <<< "${GPU_INFO}"
  CC_MAJOR=${CC_RAW%%.*}
  CC_MINOR=${CC_RAW#*.}
  SM_NUM="${CC_MAJOR}${CC_MINOR}"
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && "${GPU_IDX}" != "0" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
  fi
  echo "  Device : ${GPU_NAME} (${VRAM_MB} MiB VRAM · sm_${SM_NUM})"
  if (( VRAM_MB < 7000 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 8 GB NVIDIA VRAM (detected ${VRAM_MB} MiB on ${GPU_NAME})." >&2
    exit 1
  fi
  if (( VRAM_MB < 11000 )); then
    echo "  8 GB GPU tier detected (${VRAM_MB} MiB): hot-VRAM/cold-UVA IQ3_XXS with 32K INT8 KV (32 GB+ system RAM recommended)."
  fi
  if [[ "$TRACK" == "auto" ]]; then
    if [[ "$CC_RAW" == "12.0" ]] && (( VRAM_MB >= 28000 )); then
      TRACK="nvfp4"
    elif (( VRAM_MB >= 22000 )); then
      TRACK="ud_iq4_xs"
    else
      TRACK="iq3_xxs"
    fi
  fi
  SERVE_TRACK="${TRACK}"
fi

# Resolve shared models directory immediately (auto-reuses existing ./models or ~/.qwen4_fast/models!)
RESOLVE_ARGS=(--track "${TRACK}" --resolve-only)
[[ -n "${MODELS_DIR}" ]] && RESOLVE_ARGS+=(--models-dir "${MODELS_DIR}")
RES_JSON=$(python3 tools/download_weights.py "${RESOLVE_ARGS[@]}")
MODELS_DIR=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["models_dir"])' "${RES_JSON}")
ALREADY_CACHED=$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["cached"] else "0")' "${RES_JSON}")
if [[ "${ALREADY_CACHED}" == "1" ]]; then
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (already downloaded ✓)"
else
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (shared across all projects)"
fi

# ----------------------------------------------------------------------------
# Step 1 (Up Front ~8s!): Collect client/project/phone choices & install CLI tool FIRST!
# ----------------------------------------------------------------------------
CHOICES_FILE=""
if (( SERVE == 1 )); then
  mkdir -p "$STATE_DIR"
  CHOICES_FILE="$STATE_DIR/pending_choices.json"
  COLLECT_ARGS=(--collect-choices "${CHOICES_FILE}" --harness "${HARNESS}")
  [[ -n "${PROJECT_NAME}" ]] && COLLECT_ARGS+=(--project "${PROJECT_NAME}")
  (( PHONE == 1 )) && COLLECT_ARGS+=(--phone)
  python3 tools/scaffold.py "${COLLECT_ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# Step 2: Lightweight Python deps + Verified Prebuilt Binary (with auto-upgrade & .prev swap)
# ----------------------------------------------------------------------------
echo ""
echo "[1/3] Setting up lightweight Python runtime & native engine binary..."
setup_python_env

ASSET_NAME=""
if (( IS_MAC_ARM == 1 )); then
  TARGET_BIN="qwen4_fast_metal"
  ASSET_NAME="qwen4_fast-macos-arm64.tar.gz"
else
  TARGET_BIN="tarnik_iq"
  if [[ ! -e ./tarnik_iq && -x ./qwen4_fast_iq ]]; then TARGET_BIN=qwen4_fast_iq; fi
  [[ "${TRACK}" == "nvfp4" ]] && TARGET_BIN="qwen4_fast"
  [[ "$(uname -m)" == "x86_64" ]] && ASSET_NAME="qwen4_fast-linux-x86_64.tar.gz"
fi

INSTALLED_TAG="$(release_state)"
if (( BUILD_FROM_SOURCE == 0 )); then
  LATEST_TAG=""
  if [[ -n "${ASSET_NAME}" ]]; then
    LATEST_TAG="$(resolve_latest_release_tag)"
  elif [[ -n "${QWEN4_RELEASE_TAG:-}" ]]; then
    echo "ERROR: No prebuilt archive for $(uname -m) at ${QWEN4_RELEASE_TAG}." >&2
    exit 1
  fi

  if [[ -x "./${TARGET_BIN}" && -n "${INSTALLED_TAG}" && "${FORCE_UPGRADE}" == 0 &&
        ( -z "${LATEST_TAG}" || "${INSTALLED_TAG}" == "${LATEST_TAG}" ) ]]; then
    echo "  Reusing ./${TARGET_BIN} (${INSTALLED_TAG})"
  elif [[ -n "${LATEST_TAG}" ]]; then
    echo "  Fetching ${ASSET_NAME} from ${RELEASE_REPO} (${LATEST_TAG})..."
    if install_prebuilt_archive "${LATEST_TAG}" "${ASSET_NAME}"; then
      if [[ $TARGET_BIN == *_iq ]]; then
        TARGET_BIN=tarnik_iq
        if [[ ! -x ./tarnik_iq ]]; then TARGET_BIN=qwen4_fast_iq; fi
      fi
      echo "  Ready: ./${TARGET_BIN} (${LATEST_TAG})"
    elif [[ $? != 2 || -n "${QWEN4_RELEASE_TAG:-}" || "${FORCE_UPGRADE}" == 1 ]]; then
      exit 1
    elif [[ -x "./${TARGET_BIN}" && -n "${INSTALLED_TAG}" ]]; then
      echo "  WARNING: Download unavailable, keeping ${TARGET_BIN} (${INSTALLED_TAG})." >&2
    else
      BUILD_FROM_SOURCE=1
    fi
  elif [[ -n "${ASSET_NAME}" ]]; then
    echo "ERROR: Cannot resolve a stable release at https://github.com/${RELEASE_REPO}/releases." >&2
    echo "  Check the network, set QWEN4_RELEASE_TAG to an available prerelease or use --build-from-source." >&2
    exit 1
  else
    BUILD_FROM_SOURCE=1
  fi
fi

if [[ $BUILD_FROM_SOURCE == 1 && $TARGET_BIN == qwen4_fast_iq ]]; then TARGET_BIN=tarnik_iq; fi
if [[ $BUILD_FROM_SOURCE == 1 && $OSTYPE == linux* && ${SM_NUM:-} == 86 && $TARGET_BIN == tarnik_iq ]] && command -v cargo >/dev/null; then
  echo "  Building the Rust server and SM86 IQ worker..."
  NVCC="${NVCC:-nvcc}" CCBIN="${CCBIN:-g++}" bash tools/tarnik-linux-sm86.sh build
  TARGET_BIN=rust/target/release/tarnik_iq
elif (( BUILD_FROM_SOURCE == 1 )); then
  echo "  Compiling Tarnik ${TARGET_BIN} locally..."
  if (( IS_MAC_ARM == 1 )); then
    xcode-select -p >/dev/null 2>&1 || { echo "ERROR: Run xcode-select --install." >&2; exit 1; }
    make -f Makefile.metal TARGET="${TARGET_BIN}.new"
  else
    if ! command -v nvcc >/dev/null 2>&1; then
      echo "ERROR: Prebuilt binary unavailable for $(uname -m) and nvcc not found. Install CUDA Toolkit 12.8+." >&2
      exit 1
    fi
    STAMP="$(bash tools/build_version.sh)"
    if [[ "${TRACK}" == "nvfp4" ]]; then
      nvcc -O3 -std=c++17 -Icsrc -gencode=arch=compute_120a,code=sm_120a --use_fast_math \
        -DQWEN4_BUILD_VERSION="\"${STAMP}\"" -Xcompiler -fopenmp -lineinfo csrc/engine.cu -o qwen4_fast.new -lcudart -lcublasLt
    else
      nvcc -O3 -std=c++17 -Icsrc --use_fast_math -DQWEN4_BUILD_VERSION="\"${STAMP}\"" \
        -gencode "arch=compute_${SM_NUM},code=sm_${SM_NUM}" csrc/engine_iq.cu -lcublas -o tarnik_iq.new
    fi
  fi
  if [[ -e "./${TARGET_BIN}" ]]; then
    cp -pf "./${TARGET_BIN}" "./${TARGET_BIN}.prev.tmp"
    mv -f "./${TARGET_BIN}.prev.tmp" "./${TARGET_BIN}.prev"
  fi
  mv -f "./${TARGET_BIN}.new" "./${TARGET_BIN}"
  release_state "local-source"
fi

if (( IS_MAC_ARM == 0 )); then
  # Ensure libcublas.so.12 / libcudart.so.12 are resolvable even without system CUDA Toolkit
  if [[ -x "./${TARGET_BIN}" ]] && command -v ldd >/dev/null 2>&1 && ldd "./${TARGET_BIN}" 2>/dev/null | grep "libcublas.*not found" >/dev/null; then
    echo "  Installing lightweight CUDA runtime wheels (nvidia-cublas-cu12) into Python runtime..."
    "${PY_BIN}" -m pip install -q --prefer-binary nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 2>/dev/null || true
  fi
fi

# ----------------------------------------------------------------------------
# Step 3: Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
# ----------------------------------------------------------------------------
echo ""
echo "[2/3] Checking & downloading pre-packed ${TRACK} weights..."
DL_ARGS=(--repo "${HF_REPO}" --track "${TRACK}" --models-dir "${MODELS_DIR}")
(( IS_MAC_ARM == 1 )) && DL_ARGS+=(--apple-silicon)
"${PY_BIN}" tools/download_weights.py "${DL_ARGS[@]}"
if (( IS_MAC_ARM == 1 )) && command -v tmutil >/dev/null 2>&1; then
  tmutil addexclusion "${MODELS_DIR}" 2>/dev/null || true
fi

# Install both entry points even with --skip-run. Report installation failures.
launcher=("${PY_BIN}" tools/scaffold.py)
if [[ $TARGET_BIN == rust/target/release/tarnik_iq ]]; then
  bash tools/tarnik-linux-sm86.sh install
  launcher=("$HOME/.local/bin/tarnik")
else
  "${launcher[@]}" --install-shim
fi

# ----------------------------------------------------------------------------
# Step 4: Launch chosen harness (when --serve) OR run live-streaming parity bench!
# ----------------------------------------------------------------------------
if (( SERVE == 1 )); then
  echo ""
  echo "[3/3] Booting local server & launching your selected client..."
  APPLY_ARGS=(
    --models-dir "${MODELS_DIR}"
    --track "${SERVE_TRACK}"
    "${PREC_FLAG}"
    --host "${SERVE_HOST}"
    --port "${SERVE_PORT}"
  )
  [[ -n "${CHOICES_FILE}" && -f "${CHOICES_FILE}" ]] && APPLY_ARGS+=(--apply-choices "${CHOICES_FILE}")
  exec "${launcher[@]}" "${APPLY_ARGS[@]}"
fi

if (( SKIP_RUN == 0 )); then
  echo ""
  echo "[3/3] Running verification benchmark (streaming live output)..."
  if (( IS_MAC_ARM == 1 )); then
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_metal \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --expert-profile profiles/expert_profile_q4ep.bin \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${MAX_SEQ}" --kv "${KV_MODE}" --profile-step
  elif [[ "${TRACK}" == "nvfp4" ]]; then
    ./qwen4_fast \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8" \
      "${PREC_FLAG}" --profile
    "${PY_BIN}" tools/eval_engine.py 256 --quick "${PREC_FLAG}" \
      --bin ./qwen4_fast \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8"
  else
    EXTRA_ARGS=()
    if [[ "${TRACK}" == "ud_iq4_xs" ]]; then
      MODEL_FILE="${MODELS_DIR}/ud_iq4_xs/qwen4_ud_iq4xs.q4iq"
      if (( VRAM_MB >= 32000 )); then
        KV_MODE="bf16"
      else
        KV_MODE="int8"
      fi
    else
      MODEL_FILE="${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq"
      if (( VRAM_MB >= 22000 )); then
        KV_MODE="bf16"
        BENCH_SEQ=65536
      elif (( VRAM_MB >= 15000 )); then
        KV_MODE="int8"
        BENCH_SEQ=65536
      elif (( VRAM_MB >= 11000 )); then
        KV_MODE="int8"
        BENCH_SEQ=65536
        EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
        echo "  12 GB tier detected: enabling hot-VRAM expert profile (11.63 GiB VRAM)."
      else
        KV_MODE="int8"
        BENCH_SEQ=32768
        EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
        echo "  8 GB tier detected: enabling hot-VRAM/cold-UVA expert profile + 32K INT8 KV."
      fi
    fi
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin "./${TARGET_BIN}" \
      --model "${MODEL_FILE}" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${BENCH_SEQ:-65536}" --kv "${KV_MODE}" --profile-step \
      "${EXTRA_ARGS[@]}"
  fi
fi

echo ""
echo "=== Deploy complete! ==="
echo "Start coding (OpenCode / Browser Chat UI / Phone QR) anytime with:"
echo "  tarnik  (or: ${PY_BIN} tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track \"${SERVE_TRACK}\" ${PREC_FLAG} --port ${SERVE_PORT})"
