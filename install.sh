#!/usr/bin/env bash
# True 1-line installer for Tarnik (Linux CUDA + macOS Apple Silicon Metal):
#   curl -fsSL https://raw.githubusercontent.com/tarnik-ai/Tarnik/main/install.sh | bash
# Tarnik is the independent public project derived from qwen4_fast (see README).
# Tarnik modifications: check the existing remote and pair pinned binaries with their source tag.
# Wrapped in main() so piped `curl | bash` is truncation-safe.

main() {
  set -euo pipefail

  local repo_url="${QWEN4_REPO_URL:-https://github.com/${QWEN4_REPO_OWNER:-tarnik-ai}/${QWEN4_REPO_NAME:-Tarnik}.git}"
  local install_dir="${QWEN4_DIR:-}"
  if [[ -z $install_dir ]]; then
    install_dir="$HOME/.tarnik/source"
    if [[ -e $HOME/.qwen4_fast || -L $HOME/.qwen4_fast ]]; then install_dir="$HOME/.qwen4_fast/source"; fi
    if [[ -e $HOME/qwen4_fast/.git ]]; then install_dir="$HOME/qwen4_fast"; fi
  fi
  local tag="${QWEN4_RELEASE_TAG:-}"

  echo ""
  echo "=== Tarnik AI Inference Engine Installer ==="

  if ! command -v git >/dev/null 2>&1; then
    echo "ERROR: git is required. Install git and re-run." >&2
    exit 1
  fi
  if [[ -n "${tag}" ]]; then
    git check-ref-format "refs/tags/${tag}"
  fi

  if [[ -e "${install_dir}/.git" ]]; then
    local origin
    origin="$(git -C "${install_dir}" remote get-url origin)"
    if [[ "${origin%.git}" != "${repo_url%.git}" ]]; then
      echo "ERROR: This installation uses a different origin. Set QWEN4_DIR to a new directory or explicitly select QWEN4_REPO_URL." >&2
      exit 1
    fi
    echo "  Updating existing install in ${install_dir}..."
    if [[ -n "${tag}" ]]; then
      git -C "${install_dir}" diff --quiet HEAD -- || { echo "ERROR: Save local edits before switching tags." >&2; exit 1; }
      git -C "${install_dir}" fetch --no-tags origin "refs/tags/${tag}:refs/tags/${tag}"
      git -C "${install_dir}" checkout --detach --no-overwrite-ignore "refs/tags/${tag}"
    else
      git -C "${install_dir}" pull --ff-only origin HEAD
    fi
  else
    echo "  Cloning Tarnik into ${install_dir}..."
    if [[ -n "${tag}" ]]; then
      git clone --depth 1 -q --branch "${tag}" -- "${repo_url}" "${install_dir}"
      # --branch accepts a branch or a tag. A same-named branch must not select the launcher.
      git -C "${install_dir}" checkout --detach "refs/tags/${tag}"
    else
      git clone --depth 1 -q -- "${repo_url}" "${install_dir}"
    fi
  fi

  cd "${install_dir}"

  for arg in "$@"; do
    if [[ "$arg" == --skip-run ]]; then
      exec bash deploy.sh "$@"
    fi
  done
  # Reattach the terminal only for interactive setup.
  if [[ ! -t 0 ]] && { : </dev/tty; } 2>/dev/null; then
    exec bash deploy.sh --serve "$@" </dev/tty
  else
    exec bash deploy.sh --serve "$@"
  fi
}

main "$@"
