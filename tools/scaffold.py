#!/usr/bin/env python3
# Tarnik modifications: verified Community updates, portable CLI, Rust server selection and Windows process checks.
"""
Interactive CLI harness launcher, Day-2 daemon manager (`tarnik`), phone QR helper,
and project scaffolder for Tarnik AI Inference Engine.

Supports:
  [1] Browser Chat UI   (built-in dark web + mobile PWA at http://127.0.0.1:8080)
  [2] Claude Code       (official `claude` via /v1/messages + .claude/settings.local.json)
  [3] Codex CLI         (official `codex` via /v1/responses + non-clobbering profile)
  [4] OpenCode          (`opencode` + deep-merged opencode.json)
  [5] Pi                (`pi` + schema-valid ~/.pi/agent/models.json)
  [6] Hermes            (`hermes` + Telegram/Discord gateway safe YAML merge)
  [7] OpenClaude        (`openclaude` CLI wrapper)
  [8] Cline / Cursor / API Server Only (/v1 + /v1/messages + /v1/responses)

Also supports:
  --collect-choices <file> : Ask all user choices UP FRONT (8s) + optionally install CLI tool
                             BEFORE downloading 25-42 GiB weights.
  --apply-choices <file>   : Boot/reuse warm server daemon, scaffold project, and launch harness.
  --phone / --lan          : Bind LAN/Tailscale with persistent Bearer token + terminal QR code.
  --status / --stop        : Check or stop the warm background Tarnik AI Inference Engine daemon.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MODEL_ID = "qwen4-35b-a3b"
RELEASE_REPO = "tarnik-ai/Tarnik"
RELEASE_FILES = {
    "qwen4_fast-linux-x86_64.tar.gz": {"qwen4_fast", "qwen4_fast_iq"},
    "qwen4_fast-macos-arm64.tar.gz": {"qwen4_fast_metal"},
    "qwen4_fast-windows-x86_64.zip": {
        "qwen4_fast.exe", "qwen4_fast_iq.exe", "cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll",
    },
}
STATE_DIR = Path.home() / (".qwen4_fast" if os.path.lexists(Path.home() / ".qwen4_fast") else ".tarnik")
USER_PATH = os.environ.get("PATH", os.defpath)  # Before harness discovery adds directories for this process.
STATE_FILE = STATE_DIR / "state.json"
SERVER_FILE = STATE_DIR / "server.json"
SERVER_LOG = STATE_DIR / "server.log"

HARNESS_CHOICES = [
    ("1", "opencode", "OpenCode (Recommended)", "terminal coding agent + new project folder",   "opencode"),
    ("2", "browser",  "Browser Chat UI",        "built-in dark web + mobile PWA, zero installs", None),
    ("3", "api",      "Local API Server Only",  "OpenAI /v1 + Anthropic /v1/messages",           None),
]
CONNECT_TOOLS = ("opencode", "claude", "codex", "pi", "hermes", "openclaude", "cline")
VALID_HARNESSES = {"auto", "opencode", "browser", "api"}
ALL_HARNESSES = VALID_HARNESSES | set(CONNECT_TOOLS) | {"happy"}


# ============================================================================
# Terminal I/O that works even when installer is piped (`curl | bash` / `irm | iex`)
# ============================================================================
_TTY_IN = None


def _open_tty_in():
    global _TTY_IN
    if _TTY_IN is not None:
        return _TTY_IN
    if sys.stdin.isatty():
        _TTY_IN = sys.stdin
        return _TTY_IN
    tty_path = "CONIN$" if os.name == "nt" else "/dev/tty"
    try:
        _TTY_IN = open(tty_path, "r", encoding="utf-8", errors="replace")
        return _TTY_IN
    except OSError:
        return None


def _can_prompt() -> bool:
    if os.environ.get("QWEN4_NONINTERACTIVE") == "1" or os.environ.get("CI") == "true":
        return False
    return _open_tty_in() is not None and sys.stdout.isatty()


def _ask(prompt: str, default: str = "") -> str:
    tty = _open_tty_in()
    if tty is None:
        return default
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = tty.readline()
        if not line:
            return default
        val = line.strip()
        return val if val else default
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(130)


# ============================================================================
# Persistent state & PATH helpers (Windows + POSIX safe)
# ============================================================================
def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write(path: Path, data: bytes, *, backup: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if backup:
            # Publish the complete backup only under a name we create exclusively.
            index = 0
            while True:
                suffix = f".bak.{index}" if index else ".bak"
                try:
                    os.link(tmp, path.with_name(path.name + suffix))
                    break
                except FileExistsError:
                    index += 1
        else:
            os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _write_config(path: Path, text: str) -> None:
    path = path.resolve()
    data = text.encode("utf-8")
    if path.exists():
        old = path.read_bytes()
        if old == data:
            return
        _atomic_write(path, old, backup=True)
    _atomic_write(path, data)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    _atomic_write(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _refresh_tool_path() -> None:
    """Include common user CLI bin locations (npm, local, claude, opencode, cargo)."""
    extra: List[Path] = [
        Path.home() / ".local" / "bin",
        Path.home() / ".opencode" / "bin",
        Path.home() / ".claude" / "bin",
        STATE_DIR / "bin",
    ]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        localapp = os.environ.get("LOCALAPPDATA")
        if appdata:
            extra.append(Path(appdata) / "npm")
        if localapp:
            extra.append(Path(localapp) / "Programs" / "opencode")
    else:
        npm_bin = shutil.which("npm")
        if npm_bin:
            try:
                pref = subprocess.check_output([npm_bin, "prefix", "-g"], text=True, stderr=subprocess.DEVNULL, timeout=4).strip()
                if pref:
                    extra.append(Path(pref) / "bin")
            except Exception:
                pass
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    add = [str(p) for p in extra if p.exists() and str(p) not in parts]
    if add:
        os.environ["PATH"] = os.pathsep.join(add + parts)


def _find_bin(name: str) -> Optional[str]:
    _refresh_tool_path()
    return shutil.which(name)


def _ensure_api_token(*, persist: bool = True) -> str:
    st = _load_json(STATE_FILE)
    tok = st.get("phone_api_key")
    if not isinstance(tok, str) or len(tok) < 16:
        tok = "sk-qwen4-" + secrets.token_hex(12)
    if persist:
        st["phone_api_key"] = tok
        _save_json(STATE_FILE, st)
    return tok


# ============================================================================
# Phone / LAN / Tailscale IP detection + minimal pure-Python terminal QR code
# ============================================================================
def detect_phone_ip() -> Tuple[str, str]:
    """Return (ip, network_label) preferring Tailscale (100.x.y.z) -> Wi-Fi LAN IP."""
    ts_bin = shutil.which("tailscale")
    if ts_bin:
        try:
            ip = subprocess.check_output([ts_bin, "ip", "-4"], text=True, stderr=subprocess.DEVNULL, timeout=3).strip().splitlines()[0]
            if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip):
                return ip, "Tailscale (works anywhere over 5G/Wi-Fi)"
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip, "Local Wi-Fi / LAN"
    except Exception:
        pass
    return "127.0.0.1", "Loopback"


def _render_qr_unicode(text: str) -> Optional[str]:
    """Render a compact terminal QR code if `qrcode` or `qrencode` is available."""
    qre = shutil.which("qrencode")
    if qre:
        try:
            return subprocess.check_output([qre, "-t", "UTF8", "-m", "1", text], text=True, stderr=subprocess.DEVNULL, timeout=3)
        except Exception:
            pass
    try:
        import qrcode  # type: ignore
        import io
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make(fit=True)
        buf = io.StringIO()
        qr.print_ascii(out=buf, invert=True)
        return buf.getvalue()
    except Exception:
        return None


def print_phone_access_info(port: int, api_key: str) -> None:
    ip, net_label = detect_phone_ip()
    chat_url = f"http://{ip}:{port}/#token={api_key}"
    v1_url = f"http://{ip}:{port}/v1"
    print(f"\n  Phone / Mobile Access ({net_label}):")
    print(f"    Mobile Web / PWA : {chat_url}")
    print(f"    iOS/Android API  : {v1_url}")
    print(f"    API Key (Bearer) : {api_key}  (required off-localhost; 127.0.0.1 needs no key)")
    print(f"    Model ID         : {MODEL_ID}")
    qr = _render_qr_unicode(chat_url)
    if qr:
        print("    Scan on your phone (or Add to Home Screen):")
        for ln in qr.splitlines():
            print("    " + ln)
    print(
        "    Tip: Works with Safari/Chrome PWA, Enchanted/Pal Chat/ChatBox, Happy Coder (`happy`), "
        "or Hermes Telegram bot (`hermes gateway`)."
    )


# ============================================================================
# Safe Non-Clobbering Project & Harness Scaffolding
# ============================================================================
def resolve_project_dir(raw_name: str, repo_root: Path) -> Path:
    """Create new project sibling to qwen4_fast/ — NEVER scaffold inside the engine repo itself!"""
    cwd = Path.cwd().resolve()
    rr = repo_root.resolve()
    if not raw_name:
        target = (rr.parent / "my-qwen4-app").resolve() if (cwd == rr or rr in cwd.parents) else cwd
        target.mkdir(parents=True, exist_ok=True)
        return target
    expanded = Path(os.path.expanduser(raw_name))
    if expanded.is_absolute():
        target = expanded
    else:
        base = rr.parent if (cwd == rr or rr in cwd.parents) else cwd
        target = (base / expanded).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None


class ConfigError(ValueError):
    """A harness configuration cannot be safely merged."""


def _load_config(path: Path) -> Dict[str, Any]:
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    def finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite number")
        return number

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object,
                          parse_constant=finite_number, parse_float=finite_number)
    except FileNotFoundError:
        return {}
    except ValueError:
        raise ConfigError(f"Invalid JSON in {path}. Refusing to overwrite it.") from None
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a JSON object in {path}. Refusing to overwrite it.")
    return data


def _merge_config(path: Path, current: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict):
            child = current.setdefault(key, {})
            if not isinstance(child, dict):
                raise ConfigError(f"Expected an object for {key} in {path}.")
            _merge_config(path, child, value)
        elif key == "models" and isinstance(value, list):  # Pi stores models by ID in an array.
            models = current.setdefault(key, [])
            if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
                raise ConfigError(f"Expected a model list in {path}.")
            matches = [m for m in models if m.get("id") == MODEL_ID]
            if len(matches) > 1:
                raise ConfigError(f"Duplicate model ID {MODEL_ID} in {path}.")
            if matches:
                _merge_config(path, matches[0], value[0])
            else:
                models.extend(value)
        else:
            current[key] = value


def _merge_hermes_model(path: Path, raw: str, base_url: str) -> str:
    """Edit only plain block mappings and single-line model scalars, keeping other lines intact."""
    fields = {"default": MODEL_ID, "provider": "custom", "base_url": base_url, "api_key": "local"}
    lines = raw.splitlines()
    error = ConfigError(f"Ambiguous or unsupported YAML in {path}. Please merge the model settings manually.")
    header = root = indent = None
    scalar = False
    managed = True
    end = len(lines)
    seen = set()
    for i, line in enumerate(lines):
        text = line.lstrip(" ")
        if not text or text.startswith("#"):
            continue
        depth = len(line) - len(text)
        if text.startswith("\t"):
            raise error
        if text == "---" and not seen and depth == 0:
            seen.add(text)
            continue
        if root is None:
            root = depth
        if depth < root:
            raise error
        if depth == root:
            if header is not None:
                end = min(end, i)
        elif header is None or i >= end:
            continue
        else:
            if indent is None:
                indent = depth
            if depth < indent or scalar:
                raise error
            if depth > indent:
                if managed:
                    raise error
                continue
        # YAML allows a sequence at the same indentation as its owning key.
        if not managed and text.startswith("- "):
            continue
        entry = re.fullmatch(r'''(['"]?)([\w.-]+)\1 *:(?=\s|$)(.*)''', text)
        if not entry:
            raise error
        key, tail = entry[2], entry[3]
        identity = (depth, key)
        if identity in seen:
            raise error
        seen.add(identity)
        managed = key == "model" if depth == root else key in fields
        if not managed:
            continue
        # A flow collection, alias or multiline value cannot be replaced as a scalar.
        match = re.fullmatch(r'''(?:[ \t]+("(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[\w./$+-][^\s]*))?([ \t]+#.*|[ \t]*)''', tail)
        if not match:
            raise error
        prefix = line[:line.index(":") + 1]
        if depth == root:
            header = i
            scalar = bool(match[1])
            lines[i] = prefix + match[2]
        else:
            lines[i] = prefix + " " + fields.pop(key) + match[2]

    root = root or 0
    if header is None:
        lines.append(" " * root + "model:")
        end = len(lines)
    else:
        # Indented '#' lines may be literal content inside an unrelated block scalar.
        while end > header + 1 and (not lines[end - 1].strip() or lines[end - 1].startswith(" " * root + "#")):
            end -= 1
    padding = " " * (indent or root + 2)
    lines[end:end] = [f"{padding}{key}: {value}" for key, value in fields.items()]
    newline = "\r\n" if "\r\n" in raw else "\n"
    return newline.join(lines) + newline


def _parse_toml(text: str) -> Dict[str, Any]:
    if tomllib is None:
        raise ConfigError("Safe Codex configuration requires Python 3.11+ or tomli.")
    try:
        return tomllib.loads(text)
    except ValueError as exc:
        raise ConfigError(f"Cannot safely merge Codex TOML: {exc}") from exc


def _upsert_toml_section(text: str, section_hdr: str, body_lines: List[str]) -> str:
    """Replace an existing [section] block or append cleanly without touching other TOML sections."""
    pattern = re.compile(
        r"(?ms)^[ \t]*" + re.escape(section_hdr) + r"[ \t]*(?:#[^\n]*)?$(.*?)(?=^[ \t]*\[|\Z)"
    )
    new_block = section_hdr + "\n" + "\n".join(body_lines) + "\n"
    match = pattern.search(text)
    if match:
        body = match[1]
        for line in body_lines:
            key = re.escape(line.split("=", 1)[0].strip())
            body, count = re.subn(r"(?m)^[ \t]*" + key + r"[ \t]*=.*$", lambda _: line, body, count=1)
            if not count:
                body = body.rstrip() + "\n" + line + "\n"
        result = text[:match.start(1)] + body + text[match.end():]
    else:
        sep = "\n\n" if text.strip() else ""
        result = text.rstrip() + sep + "# Managed by qwen4_fast\n" + new_block
    # Also catch section-like text inside multiline strings.
    expected = _parse_toml(text)
    section = expected
    for key in section_hdr[1:-1].split("."):
        section = section.setdefault(key, {})
        if not isinstance(section, dict):
            raise ConfigError(f"Expected a table for {section_hdr}")
    section.update(_parse_toml("\n".join(body_lines)))
    if _parse_toml(result) != expected:
        raise ConfigError(f"Cannot safely merge {section_hdr} without changing unrelated settings")
    return result


def write_harness_config(project_dir: Path, harness: str, base_url: str, ctx_window: int, *, project_only: bool = False) -> List[str]:
    """Write/merge ONLY the harness config file(s) safely (non-clobbering, with .bak backups)."""
    created: List[str] = []
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    max_out = min(32768, max(4096, ctx_window // 2))
    project_dir.mkdir(parents=True, exist_ok=True)
    if project_only:
        config_path = {
            "opencode": "opencode.json", "claude": ".claude/settings.local.json",
            "happy": ".claude/settings.local.json", "codex": ".codex/config.toml",
            "openclaude": ".env.qwen4_fast", "cline": "CLIENT_SETUP.txt", "api": "CLIENT_SETUP.txt",
        }.get(harness)
        if config_path and project_dir.resolve() not in (project_dir / config_path).resolve().parents:
            raise ConfigError(f"Dry-run config path escapes project: {project_dir / config_path}.")

    if harness == "opencode":
        oc_path = project_dir / "opencode.json"
        oc_cfg = _load_config(oc_path)
        oc_cfg.setdefault("$schema", "https://opencode.ai/config.json")
        oc_cfg["model"] = f"qwen4_fast/{MODEL_ID}"
        provider = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)",
            "options": {
                "baseURL": base_url,
                "apiKey": "local",
            },
            "models": {
                MODEL_ID: {
                    "name": "Qwen4-35B-A3B (Tarnik AI Inference Engine)",
                    "reasoning": True,
                    "tool_call": True,
                    "limit": {
                        "context": ctx_window,
                        "output": max_out,
                    },
                }
            },
        }
        _merge_config(oc_path, oc_cfg, {"provider": {"qwen4_fast": provider}})
        _write_config(oc_path, json.dumps(oc_cfg, indent=2) + "\n")
        created.append(str(oc_path))

    elif harness == "pi" and not project_only:
        pi_dir = Path.home() / ".pi" / "agent"
        pi_dir.mkdir(parents=True, exist_ok=True)
        models_path = pi_dir / "models.json"
        existing = _load_config(models_path)
        existing.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
        provider = {
            "name": "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)",
            "api": "openai-completions",
            "baseUrl": base_url,
            "apiKey": "local",
            "models": [
                {
                    "id": MODEL_ID,
                    "name": "Qwen4-35B-A3B (Tarnik AI Inference Engine)",
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": ctx_window,
                    "maxTokens": max_out,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                }
            ],
        }
        _merge_config(models_path, existing, {"providers": {"qwen4_fast": provider}})
        _write_config(models_path, json.dumps(existing, indent=2) + "\n")
        created.append(str(models_path))

    elif harness in ("claude", "happy"):
        # Project-local .claude/settings.local.json -> native Day-2 `claude` works with ZERO wrapper!
        claude_dir = project_dir / ".claude"
        claude_dir.mkdir(parents=True, exist_ok=True)
        settings_p = claude_dir / "settings.local.json"
        cfg = _load_config(settings_p)
        user_claude = Path.home() / ".claude.json"
        uc = _load_config(user_claude) if not project_only else {}
        _merge_config(settings_p, cfg, {"env": {
            "ANTHROPIC_BASE_URL": root_url,
            "ANTHROPIC_AUTH_TOKEN": "local",
            "ANTHROPIC_MODEL": MODEL_ID,
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ID,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx_window),
            "API_TIMEOUT_MS": "600000",
        }})
        _write_config(settings_p, json.dumps(cfg, indent=2) + "\n")
        created.append(str(settings_p))

        # Seed hasCompletedOnboarding=true in ~/.claude.json only if missing (avoids cloud OAuth wall)
        if not project_only and "hasCompletedOnboarding" not in uc:
            uc["hasCompletedOnboarding"] = True
            _write_config(user_claude, json.dumps(uc, indent=2) + "\n")
            created.append(str(user_claude))

    elif harness == "codex":
        # Non-clobbering: add [model_providers.qwen4_fast] + [profiles.qwen4_fast] in ~/.codex/config.toml
        # WITHOUT hijacking global root model_provider, and set project-local .codex/config.toml!
        proj_cfg = project_dir / ".codex/config.toml"
        cfg_path = proj_cfg if project_only else Path.home() / ".codex/config.toml"
        txt = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
        txt = _upsert_toml_section(txt, "[model_providers.qwen4_fast]", [
            'name = "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)"',
            f'base_url = {json.dumps(base_url)}',
            'wire_api = "responses"',
            'stream_idle_timeout_ms = 1200000',
        ])
        txt = _upsert_toml_section(txt, "[profiles.qwen4_fast]", [
            f'model = "{MODEL_ID}"',
            'model_provider = "qwen4_fast"',
        ])
        pending = {cfg_path: txt}
        if proj_cfg.resolve() != cfg_path.resolve() or project_only:
            project = txt if project_only else (proj_cfg.read_text(encoding="utf-8") if proj_cfg.exists() else "")
            if "profile" not in _parse_toml(project):
                pending[proj_cfg] = 'profile = "qwen4_fast"\n' + project
        for candidate in pending.values():
            _parse_toml(candidate)
        for path, candidate in pending.items():
            _write_config(path, candidate)
            created.append(str(path))

    elif harness == "hermes" and not project_only:
        hermes_dir = Path.home() / ".hermes"
        hermes_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = hermes_dir / "config.yaml"
        raw = cfg_path.read_bytes().decode("utf-8") if cfg_path.exists() else "# Generated by qwen4_fast\n"
        _write_config(cfg_path, _merge_hermes_model(cfg_path, raw, base_url))
        created.append(str(cfg_path))

    elif harness == "openclaude":
        env_path = project_dir / ".env.qwen4_fast"
        _write_config(env_path,
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n"
            f"ANTHROPIC_BASE_URL={root_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local\n",
        )
        created.append(str(env_path))

    elif harness in ("cline", "api"):
        guide = project_dir / "CLIENT_SETUP.txt"
        _write_config(guide,
            "=== Tarnik AI Inference Engine Local Endpoints ===\n"
            f"OpenAI / Cline / Cursor Base URL : {base_url}\n"
            f"Anthropic (/v1/messages) Base URL: {root_url}\n"
            "API Key                          : local\n"
            f"Model ID                         : {MODEL_ID}\n"
            f"Context Window                   : {ctx_window:,} tokens\n\n"
            "VS Code Cline:\n"
            "  API Provider -> OpenAI Compatible\n"
            f"  Base URL     -> {base_url}\n"
            "  API Key      -> local\n"
            f"  Model ID     -> {MODEL_ID}\n",
        )
        created.append(str(guide))

    return created


def scaffold_project_files(project_dir: Path, harness: str, base_url: str, ctx_window: int, *, project_only: bool = False) -> List[str]:
    """Initialize git + starter docs + safe, non-clobbering harness config files."""
    created: List[str] = []
    if project_only:
        for name in (".git", "README.md", "AGENTS.md"):
            if project_dir.resolve() not in (project_dir / name).resolve().parents:
                raise ConfigError(f"Dry-run scaffold path escapes project: {project_dir / name}.")

    if not (project_dir / ".git").exists() and shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=str(project_dir), check=False)
        created.append(".git/")

    readme = project_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            f"# {project_dir.name}\n\n"
            f"Scaffolded with [Tarnik](https://github.com/tarnik-ai/Tarnik) "
            f"(local `Qwen4-35B-A3B` at `{base_url}`).\n",
            encoding="utf-8",
        )
        created.append("README.md")

    agents_md = project_dir / "AGENTS.md"
    if not agents_md.exists():
        agents_md.write_text(
            f"# {project_dir.name} — Agent Instructions\n\n"
            "- Keep changes minimal, clean, and verified with tests before finishing.\n"
            "- Prefer standard library and lightweight dependencies unless requested.\n"
            f"- Local inference server: `{base_url}` (`{MODEL_ID}`, `{ctx_window:,}` ctx).\n",
            encoding="utf-8",
        )
        created.append("AGENTS.md")

    for p_str in write_harness_config(project_dir, harness, base_url, ctx_window, project_only=project_only):
        try:
            rel = str(Path(p_str).relative_to(project_dir))
            created.append(rel)
        except Exception:
            created.append(p_str)

    return created


# ============================================================================
# CLI Tool Installation (Windows npm.cmd safe + zero-Node fallbacks)
# ============================================================================
def _install_spec(harness: str) -> Optional[Tuple[str, str, str]]:
    """Return (bin_name, human_label, manual_hint)."""
    specs = {
        "claude":     ("claude",     "Claude Code",   "curl -fsSL https://claude.ai/install.sh | bash  (or npm i -g @anthropic-ai/claude-code)"),
        "codex":      ("codex",      "Codex CLI",     "npm install -g @openai/codex"),
        "opencode":   ("opencode",   "OpenCode",      "curl -fsSL https://opencode.ai/install | bash  (or npm i -g opencode-ai)"),
        "pi":         ("pi",         "Pi",            "npm install -g @earendil-works/pi-coding-agent"),
        "hermes":     ("hermes",     "Hermes Agent",  "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"),
        "openclaude": ("openclaude", "OpenClaude",    "npm install -g @gitlawb/openclaude"),
        "happy":      ("happy",      "Happy Coder",   "npm install -g happy-coder"),
    }
    return specs.get(harness)


def ensure_harness_installed(harness: str, auto_install: Optional[bool] = None) -> Optional[str]:
    """Return resolved executable path for harness, optionally auto-installing it cleanly."""
    spec = _install_spec(harness)
    if not spec:
        return None
    bin_name, label, manual_hint = spec
    found = _find_bin(bin_name)
    if found:
        return found

    if auto_install is False:
        return None
    if auto_install is None:
        if not _can_prompt():
            return None
        ans = _ask(f"  `{bin_name}` ({label}) is not installed yet. Install now? [Y/n]: ", "y").lower()
        if ans not in ("y", "yes"):
            print(f"  Skipped install. You can install anytime with: {manual_hint}")
            return None

    npm_bin = _find_bin("npm")
    curl_bin = _find_bin("curl")
    bash_bin = _find_bin("bash")
    cmd: Optional[List[str]] = None
    use_shell = False

    if harness == "claude":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://claude.ai/install.sh | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "@anthropic-ai/claude-code"]
    elif harness == "opencode":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://opencode.ai/install | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "opencode-ai"]
    elif harness == "codex" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@openai/codex"]
    elif harness == "pi" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@earendil-works/pi-coding-agent"]
    elif harness == "openclaude" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@gitlawb/openclaude"]
    elif harness == "happy" and npm_bin:
        cmd = [npm_bin, "install", "-g", "happy-coder"]
    elif harness == "hermes" and os.name != "nt" and curl_bin and bash_bin:
        cmd = [bash_bin, "-c", "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"]

    if not cmd:
        print(f"  Cannot auto-install `{bin_name}` (missing Node.js/npm). Install manually:\n    {manual_hint}", flush=True)
        return None

    print(f"  Installing {label}...", flush=True)
    res = subprocess.run(cmd, shell=use_shell, check=False)
    if res.returncode != 0:
        print(f"  WARNING: Installer returned exit code {res.returncode}. Manual command:\n    {manual_hint}", flush=True)
        return None
    return _find_bin(bin_name)


# ============================================================================
# Warm Detached Server Daemon Management (Ctrl+C safe!)
# ============================================================================
def _client_host(host: str) -> str:
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)


def _server_url(host: str, port: int) -> str:
    host = _client_host(host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _daemon_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("daemon port must be between 1 and 65535")
    return port


def probe_qwen4_health(host: str, port: int, timeout: float = 1.5, *, api_key: str = "") -> Tuple[str, Dict[str, Any]]:
    """
    Probe http://<host>:<port>/health.
    Returns ('qwen4_fast', data), ('other', {}), or ('free', {}).
    """
    url = _server_url(host, port) + "/health"
    try:
        req = urllib.request.Request(url)
        if api_key:
            # Do not forward credentials if a different server redirects the probe.
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                try:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("service") == "qwen4_fast":
                        # Older Rust previews lacked a marker. Only the Python server sends BaseHTTP.
                        if "server" not in data and not resp.headers.get("Server", "").startswith("BaseHTTP/"):
                            data["server"] = "unknown"
                        return "qwen4_fast", data
                except Exception:
                    pass
                return "other", {}
            return "other", {}
    except urllib.error.HTTPError:
        return "other", {}
    except Exception:
        # Also verify TCP connect in case another non-HTTP service owns the port
        try:
            with socket.create_connection((_client_host(host), port), timeout=0.4):
                return "other", {}
        except OSError:
            return "free", {}


def find_free_port(host: str, start_port: int) -> int:
    for p in range(max(1, start_port), min(65536, start_port + 20)):
        st, _ = probe_qwen4_health(host, p, timeout=0.6)
        if st == "free":
            return p
    sys.exit("ERROR: No free daemon port in the search range (maximum 65535).")


def _is_pid_alive(pid: int) -> Optional[bool]:
    """Return None when Windows denies the probe. Only False permits cleanup."""
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) terminates the process on Windows.
        import _winapi
        if pid > 0xFFFFFFFF:
            return None
        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            try:
                return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
            finally:
                _winapi.CloseHandle(handle)
        except OSError as exc:
            return False if getattr(exc, "winerror", None) == 87 else None  # ERROR_INVALID_PARAMETER
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return None


def _stop_manual_server(pid: int, port: int, *, rust: bool) -> bool:
    """Signal only this installation's Linux listener, never its shell or pipeline."""
    try:
        fd = os.pidfd_open(pid)
        try:
            proc = Path("/proc") / str(pid)
            if proc.stat().st_uid != os.getuid():
                print(f"Refusing to stop PID {pid}: different owner.")
                return False
            if rust:
                expected = _rust_server(Path(__file__).resolve().parents[1])
                matches = (proc / "exe").readlink() == expected
            else:
                expected = Path(__file__).with_name("serve.py")
                argv = (proc / "cmdline").read_bytes().split(b"\0")
                index = 2 if len(argv) > 1 and argv[1] == b"-u" else 1
                matches = (len(argv) > index and argv[index]
                           and (proc / "cwd" / os.fsdecode(argv[index])).samefile(expected))
            if not matches:
                print(f"Refusing to stop PID {pid}: expected {expected}.")
                return False
            # A /health PID alone is untrusted. Match the listening socket to an open fd.
            addresses = {f"00000000:{port:04X}", f"{socket.htonl(0x7F000001):08X}:{port:04X}"}
            rows = (line.split() for line in Path("/proc/net/tcp").read_text().splitlines())
            listeners = {f"socket:[{row[9]}]" for row in rows
                         if len(row) >= 10 and row[3] == "0A" and row[1] in addresses}
            if not any(os.readlink(link) in listeners for link in (proc / "fd").iterdir()):
                print(f"Refusing to stop PID {pid}: cannot verify listener on port {port}.")
                return False
            print(f"Stopping manual Tarnik AI Inference Engine (PID {pid}, port {port})...")
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            if not select.select([fd], [], [], 10)[0]:
                print(f"PID {pid} still running after stop request.")
                return False
        finally:
            os.close(fd)
    except (OSError, OverflowError) as e:
        print(f"Cannot stop manual server PID {pid}: {type(e).__name__}")
        return False
    print("✓ Stopped manual Tarnik AI Inference Engine.")
    return True


def stop_daemon(*, allow_manual: bool = False, port_override: Optional[int] = None) -> bool:
    info = _load_json(SERVER_FILE)
    pid = int(info.get("pid") or 0)
    port = int(info.get("port") or 8080)
    if port_override is not None:
        if not 1 <= port_override <= 65535:
            print(f"Invalid port: {port_override}")
            return False
        if pid and port_override != port:
            print(f"Refusing to stop: recorded daemon is on port {port}, not {port_override}.")
            return False
        port = port_override
    key = str(_load_json(STATE_FILE).get("phone_api_key") or "")
    st, data = probe_qwen4_health(info.get("host") or "127.0.0.1", port, api_key=key)
    if st == "qwen4_fast":
        try:
            health_pid = int(data.get("pid") or 0)
        except (TypeError, ValueError):
            health_pid = 0
        if (allow_manual and not pid and health_pid > 0
                and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")):
            return _stop_manual_server(health_pid, port, rust=data.get("server") == "rust")
        # Group signals are reserved for a recorded daemon launched with start_new_session.
        if not pid or health_pid != pid:
            print(f"Refusing to stop: recorded PID {pid or 'none'} does not match live Tarnik AI Inference Engine PID {health_pid or 'none'} on port {port} (possible PID reuse); state unchanged.")
            return False
        if not _is_pid_alive(pid):
            print(f"Refusing to stop: PID {pid} answered /health but is not signalable; state unchanged.")
            return False
        if os.name != "nt":
            try:
                leader = os.getpgid(pid) == pid
            except OSError:
                leader = False
            if not leader:
                print(f"Refusing to stop PID {pid}: not a process-group leader; state unchanged.")
                return False
    elif not pid or _is_pid_alive(pid) is False:
        SERVER_FILE.unlink(missing_ok=True)
        print("No running Tarnik AI Inference Engine daemon found.")
        return True
    else:
        print(f"Refusing to stop unverified PID {pid}: /health on port {port} unavailable or not Tarnik AI Inference Engine; state unchanged.")
        return False
    print(f"Stopping Tarnik AI Inference Engine daemon (PID {pid}, port {port})...")
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not _is_pid_alive(pid):
                    break
                time.sleep(0.2)
            if _is_pid_alive(pid):
                os.killpg(pid, signal.SIGKILL)
    except Exception as e:
        print(f"Warning while stopping PID {pid}: {e} (state preserved; not stopped)")
        return False
    for _ in range(10):
        if _is_pid_alive(pid) is False:
            break
        time.sleep(0.1)
    else:
        print(f"PID {pid} still running after stop request; state unchanged.")
        return False
    SERVER_FILE.unlink(missing_ok=True)
    print("✓ Stopped and freed GPU memory.")
    return True


def _binary_supports_sampling(bin_path: Path) -> bool:
    """Instant (<5 ms), zero-subprocess check for GEN_S lossless sampling support in native engine binary."""
    try:
        if not bin_path.is_file():
            return False
        overlap = b""
        with open(bin_path, "rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf = overlap + chunk
                if b"GEN_S" in buf:
                    return True
                overlap = buf[-16:]
        return False
    except OSError:
        return False


def _fmt_uptime(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def probe_qwen4_telemetry(host: str, port: int, timeout: float = 1.5, *, api_key: str = "") -> Dict[str, Any]:
    """Fetch live telemetry JSON from http://<host>:<port>/v1/telemetry, or {} if unavailable."""
    url = _server_url(host, port) + "/v1/telemetry"
    try:
        req = urllib.request.Request(url)
        if api_key:
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _format_vram_line(telem: Dict[str, Any]) -> str:
    used = telem.get("vram_used_mb")
    if used is None:
        used = telem.get("gpu_vram_used_mb")
    total = telem.get("vram_total_mb")
    if total is None:
        total = telem.get("gpu_vram_total_mb")
    if used is None or total is None or total <= 0:
        return ""
    pct = 100.0 * float(used) / float(total)
    mem_lbl = "Unified RAM" if telem.get("memory_type") == "unified" else "VRAM"
    extra: List[str] = []
    if telem.get("gpu_util_pct") is not None:
        extra.append(f"util {telem['gpu_util_pct']}%")
    if telem.get("gpu_temp_c") is not None:
        extra.append(f"{telem['gpu_temp_c']}°C")
    suffix = f" ({', '.join(extra)})" if extra else ""
    return f"{used / 1024:.2f} / {total / 1024:.2f} GiB {mem_lbl} ({pct:.0f}%){suffix}"


def show_daemon_status(port_override: Optional[int] = None) -> None:
    info = _load_json(SERVER_FILE)
    port = int(port_override or info.get("port") or 8080)
    host = info.get("host") or "127.0.0.1"
    key = _recorded_key(info, port)
    st, data = probe_qwen4_health(host, port, api_key=key)
    if st != "qwen4_fast":
        print(f"Tarnik AI Inference Engine daemon is NOT running (checked {host}:{port}). Start anytime with: {_cli_hint()}")
        return

    telem = probe_qwen4_telemetry(host, port, api_key=key)
    backend = telem.get("backend") or data.get("backend", "unknown")
    max_seq = telem.get("max_seq") or data.get("max_seq", "?")
    mode = telem.get("mode") or data.get("mode") or "hybrid"
    pid = telem.get("pid") or data.get("pid") or info.get("pid", "?")
    sampling_on = telem.get("sampling_enabled")
    if sampling_on is None:
        sampling_on = data.get("sampling_enabled")
    if sampling_on is True:
        samp_str = "enabled (GEN_S)"
    elif sampling_on is False:
        samp_str = "disabled (greedy)"
    else:
        samp_str = "unknown"

    lines = [
        "✓ Tarnik AI Inference Engine daemon is RUNNING",
        f"  URL      : {_server_url(host, port)} (API: /v1, /v1/messages, /v1/responses, /v1/telemetry)",
        f"  Backend  : {backend}",
    ]
    if data.get("server") == "rust":
        lines.append("  Server   : Rust")
    if telem.get("host_runtime") in ("rust", "cpp"):
        lines.append("  Host     : " + ("Rust" if telem["host_runtime"] == "rust" else "C++"))
    if info.get("pid") == pid and info.get("engine"):
        lines.append(f"  Engine   : {info['engine']}")
    if telem.get("engine_version"):
        lines.append(f"  Version  : {telem['engine_version']}")
    vram_str = _format_vram_line(telem)
    if vram_str:
        lines.append(f"  Memory   : {vram_str}")
    ctx_str = f"{int(max_seq):,} tokens" if isinstance(max_seq, int) else f"{max_seq} tokens"
    lines.append(f"  Context  : {ctx_str} · mode={mode}")
    lines.append(f"  Sampling : {samp_str}")
    if telem:
        req_total = int(telem.get("requests_total", 0))
        req_active = int(telem.get("active_requests", 0))
        uptime = _fmt_uptime(float(telem.get("uptime_sec", 0.0)))
        lines.append(f"  Requests : {req_total} total ({req_active} active) · uptime {uptime}")
        last_dec = float(telem.get("last_decode_tps", 0.0))
        last_pre = float(telem.get("last_prefill_tps", 0.0))
        last_acc = float(telem.get("last_avg_accept", 1.0))
        if req_total > 0 or last_dec > 0:
            lp = int(telem.get("last_prompt_tokens", 0))
            lc = int(telem.get("last_completion_tokens", 0))
            fr = telem.get("last_finish_reason") or "ok"
            lines.append(
                f"  Last Gen : {last_dec:.1f} tok/s decode · {last_pre:.0f} tok/s prefill · "
                f"{last_acc:.2f}× accept ({lp}→{lc} tok, {fr})"
            )
    lines.append(f"  PID      : {pid}")
    lines.append(f"  Log      : {SERVER_LOG}")
    print("\n".join(lines))


def _check_daemon_identity(data: Dict[str, Any], track: str, prec_flag: str, models_dir: str,
                           host: str, port: int, api_key: str, *, server: str, pid: Optional[int] = None) -> None:
    live_track = data.get("track")
    mismatches = []
    if data.get("server", "python") != server:
        mismatches.append(f"server implementation (expected {server})")
    if live_track not in ("nvfp4", "ud_iq4_xs", "iq3_xxs", "metal") or (track != "auto" and track != live_track):
        mismatches.append("track")
    live_models = data.get("models_dir")
    if not isinstance(live_models, str) or not Path(live_models).is_absolute() or Path(live_models) != Path(models_dir):
        mismatches.append("models_dir")
    if live_track == "nvfp4":
        precision = "fp4" if prec_flag == "--fp4" else "fp6"
        if data.get("precision") != precision:
            mismatches.append("precision")
    expected_host = "127.0.0.1" if host.lower() == "localhost" else host
    live_host = data.get("host")
    if live_host not in (host, expected_host):
        mismatches.append("host")
    live_pid = data.get("pid")
    if type(live_pid) is not int or live_pid <= 0 or (pid is not None and live_pid != pid):
        mismatches.append("pid")
    if api_key and data.get("api_key_valid") is not True:
        mismatches.append("API key")
    if mismatches:
        sys.exit(f"ERROR: Cannot establish a matching Tarnik AI Inference Engine daemon on port {port} "
                 f"(different or unknown {', '.join(mismatches)}). "
                 "Stop the existing server explicitly or choose another port.")


def _cleanup_failed_launch(proc: subprocess.Popen, record: Dict[str, Any]) -> None:
    # The Popen handle belongs to this launch. Never signal a PID reported by /health.
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        if proc.poll() is not None:
            return
        # Retain ownership evidence without replacing a previously recorded daemon.
        pending = SERVER_FILE.with_name(f"server-starting-{proc.pid}.json") if SERVER_FILE.exists() else SERVER_FILE
        try:
            _save_json(pending, {**record, "status": "startup_failed"})
            print(f"  WARNING: Could not clean up launched PID {proc.pid}: {exc}. Recorded in {pending}.", file=sys.stderr)
        except OSError as save_error:
            print(f"  WARNING: Launched PID {proc.pid} may still be running. Could not record it: {save_error}.", file=sys.stderr)


@contextlib.contextmanager
def _daemon_start_lock():
    SERVER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SERVER_FILE.with_suffix(".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            sys.exit(f"Cannot acquire daemon startup lock: {exc}")
        yield


@_daemon_start_lock()
def start_or_reuse_daemon(
    serve_script: Path,
    models_dir: str,
    track: str,
    prec_flag: str,
    host: str,
    port: int,
    api_key: str,
    *,
    rust_server: Optional[Path] = None,
    max_seq: Optional[int] = None,
    kv: Optional[str] = None,
) -> Tuple[int, Dict[str, Any], bool]:
    """
    Reuse an already-warm qwen4_fast server if present; otherwise spawn a detached daemon
    (start_new_session=True / CREATE_NEW_PROCESS_GROUP so Ctrl+C in harnesses NEVER kills it!)
    and stream live loading progress until /health returns 200.
    Returns (active_port, health_data, started_new).
    """
    if not 1 <= port <= 65535:
        sys.exit("ERROR: daemon port must be between 1 and 65535")
    if host.lower() == "localhost":
        host = "127.0.0.1"
    models_dir = str(Path(models_dir).expanduser().resolve())
    server = "rust" if rust_server else "python"
    record = _load_config(SERVER_FILE)
    pid = record.get("pid")
    if record and (type(pid) is not int or pid <= 0):
        raise ConfigError(f"Invalid daemon PID in {SERVER_FILE}. Refusing to overwrite it.")
    live = pid and _is_pid_alive(pid) is not False
    if live and record.get("port") != port:
        sys.exit(f"A managed daemon is already recorded on port {record.get('port')} "
                 f"(PID {pid}). Check tarnik status and stop it before starting another.")
    st, data = probe_qwen4_health(host, port, api_key=api_key)
    if live and (st != "qwen4_fast" or data.get("pid") != pid):
        sys.exit(f"Cannot verify the managed daemon on port {port} (PID {pid}). Keeping its record.")
    if st == "qwen4_fast":
        _check_daemon_identity(data, track, prec_flag, models_dir, host, port, api_key, server=server)
        for name, value in (("max_seq", max_seq), ("kv", kv)):
            if value is not None and value != data.get(name):
                print(f"Warning: warm server {name}={data.get(name, 'unknown')}, requested {value}. "
                      "Keeping the running server. Stop it explicitly to change settings.", file=sys.stderr)
        print(f"  ✓ Reusing warm Tarnik AI Inference Engine on {_server_url(host, port)} ({data.get('backend', 'ready')})", flush=True)
        return port, data, False

    if st == "other":
        new_port = find_free_port(host, port + 1)
        print(f"  Port {port} is busy (another process) — switching cleanly to port {new_port}.", flush=True)
        port = new_port

    repo_root = serve_script.parent.parent
    engine_dir = rust_server.parent if rust_server and _sm86_default(repo_root, track) else repo_root
    serve_cmd = ([str(rust_server), "--engine-dir", str(engine_dir)]
                 if rust_server else [sys.executable, str(serve_script)])
    serve_cmd.extend([
        "--models-dir", models_dir,
        "--track", track,
        "--host", host,
        "--port", str(port),
    ])
    # Rust rejects NVFP4 options on IQ. Its default for a detected NVFP4 worker is FP6.
    use_precision = not rust_server or track == "nvfp4" or (track == "auto" and prec_flag == "--fp4")
    if use_precision and prec_flag in ("--fp4", "--fp6"):
        serve_cmd.append(prec_flag)
    if max_seq is not None:
        serve_cmd.extend(["--max-seq", str(max_seq)])
    if kv is not None:
        serve_cmd.extend(["--kv", kv])

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    popen_kw: Dict[str, Any] = {
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": dict(os.environ, QWEN4_API_KEY=api_key),
    }
    if os.name == "nt":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        popen_kw["start_new_session"] = True

    print(f"  Starting Tarnik AI Inference Engine on {_server_url(host, port)} (streaming boot log)...", flush=True)
    with open(SERVER_LOG, "w", encoding="utf-8") as log_f:
        try:
            proc = subprocess.Popen(serve_cmd, stdout=log_f, **popen_kw)
        except OSError as exc:
            if not rust_server:
                raise
            raise _rust_start_error(rust_server, exc.strerror or str(exc)) from exc

    accepted = False
    record = {"pid": proc.pid, "port": port, "host": host, "models_dir": models_dir, "track": track}
    try:
        t0 = time.monotonic()
        last_pos = 0
        while time.monotonic() - t0 < 240.0:
            try:
                with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as rf:
                    rf.seek(last_pos)
                    chunk = rf.read()
                    last_pos = rf.tell()
                    for ln in chunk.splitlines():
                        s = ln.strip()
                        if s and not s.startswith("[http]"):
                            print(f"    {s}", flush=True)
            except OSError:
                pass

            if proc.poll() is not None:
                tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                sys.exit(f"\nERROR: Tarnik AI Inference Engine exited during boot (code {proc.returncode}). Log ({SERVER_LOG}):\n{tail}")

            cur_st, cur_data = probe_qwen4_health(host, port, timeout=1.0, api_key=api_key)
            if cur_st == "qwen4_fast":
                _check_daemon_identity(cur_data, track, prec_flag, models_dir, host, port, api_key,
                                       server=server, pid=proc.pid)
                record.update(track=cur_data["track"], precision=cur_data.get("precision"),
                              max_seq=int(cur_data.get("max_seq") or 65536))
                if record["track"] in ("iq3_xxs", "ud_iq4_xs") and sys.platform != "darwin":
                    record["engine"] = _iq_binary(engine_dir).name
                _save_json(SERVER_FILE, record)
                accepted = True
                return port, cur_data, True
            time.sleep(0.4)

        tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        sys.exit(f"\nERROR: Timed out after 240s waiting for server on port {port}. Last log lines ({SERVER_LOG}):\n{tail}")
    finally:
        if not accepted:
            _cleanup_failed_launch(proc, record)


# ============================================================================
# Interactive Up-Front Choice Collector (8 seconds, zero later prompts!)
# ============================================================================
def collect_choices_interactive(
    default_harness: str = "auto",
    default_project: str = "",
    default_phone: bool = False,
    allow_install_now: bool = True,
) -> Dict[str, Any]:
    prev = _load_json(STATE_FILE)
    prev_h = prev.get("harness", "opencode")
    if prev_h not in ("opencode", "browser", "api"):
        prev_h = "opencode"
    prev_proj = prev.get("project_dir", "")

    harness = default_harness
    project_raw = default_project
    phone = default_phone
    install_cli = False

    if harness == "auto":
        if not _can_prompt():
            harness = "browser"
        else:
            print("\nHow would you like to start with local Qwen4-35B-A3B?", flush=True)
            default_num = "1"
            for num, key, label, desc, bname in HARNESS_CHOICES:
                if key == prev_h:
                    default_num = num
                tag = ""
                if bname:
                    tag = "  [installed ✓]" if _find_bin(bname) else ""
                print(f"  [{num}] {label:<24s} ({desc}){tag}", flush=True)
            choice = _ask(f"\nChoose [1-3] (default {default_num}): ", default_num).lower()
            by_num = {num: key for num, key, _, _, _ in HARNESS_CHOICES}
            harness = by_num.get(choice, choice if choice in VALID_HARNESSES else by_num[default_num])

    if harness == "opencode":
        if not project_raw and _can_prompt():
            default_hint = prev_proj if prev_proj else "my-qwen4-app"
            project_raw = _ask(f"Project folder name or path (default: {default_hint}): ", default_hint)

    # Install OpenCode RIGHT NOW (before downloading 25-42 GiB weights!) if interactive
    if allow_install_now and harness == "opencode":
        if not _find_bin("opencode"):
            if _can_prompt():
                ans = _ask("`opencode` isn't installed yet. Auto-install OpenCode now? [Y/n]: ", "y").lower()
                install_cli = ans in ("y", "yes")
            if install_cli:
                ensure_harness_installed("opencode", auto_install=True)

    if not phone and _can_prompt():
        p_ans = _ask("Also enable Phone / LAN / Tailscale QR access? [y/N]: ", "n").lower()
        phone = p_ans in ("y", "yes")

    return {
        "harness": harness,
        "project": project_raw,
        "phone": phone,
        "install_cli": install_cli,
    }


def launch_harness_session(
    harness: str,
    project_dir: Path,
    port: int,
    health_data: Dict[str, Any],
    phone: bool,
    api_key: str,
) -> None:
    root_url = _server_url(health_data.get("host") or "127.0.0.1", port)
    base_url = root_url + "/v1"
    ctx_window = int(health_data.get("max_seq") or 65536)
    cli = _cli_hint()

    if harness == "browser":
        print(f"\n=== Tarnik AI Inference Engine chat ready at {root_url} ===", flush=True)
        if phone and api_key:
            print_phone_access_info(port, api_key)
        elif os.environ.get("SSH_CONNECTION"):
            print(f"  SSH tunnel from your laptop: ssh -NL {port}:{root_url.removeprefix('http://')} <user>@<host>", flush=True)
        can_open = (sys.platform in ("darwin", "win32")) or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if can_open:
            import webbrowser
            webbrowser.open(root_url)
        print(f"  Daemon stays warm in background (stop anytime with: {cli} stop · logs: {SERVER_LOG})", flush=True)
        return

    created = scaffold_project_files(project_dir, harness, base_url, ctx_window)
    print(f"\n=== Project ready: {project_dir} ===", flush=True)
    if created:
        print(f"  Configured: {', '.join(created)}", flush=True)
    print(f"  Local API : {base_url} (context={ctx_window:,} tok)", flush=True)
    if phone and api_key:
        print_phone_access_info(port, api_key)

    if harness in ("api", "cline"):
        print(
            f"\n  Server is warm at {root_url} (OpenAI /v1 · Anthropic /v1/messages · OpenAI /v1/responses).\n"
            f"  Use `{cli} status` to inspect or `{cli} stop` to free GPU memory.",
            flush=True,
        )
        return

    bin_path = ensure_harness_installed(harness, auto_install=None)
    if not bin_path:
        print(
            f"\n  Server is running at {base_url}. Install `{harness}` and run it inside {project_dir} anytime!",
            flush=True,
        )
        return

    env = os.environ.copy()
    if harness in ("claude", "happy"):
        env.pop("ANTHROPIC_API_KEY", None)
        env["ANTHROPIC_BASE_URL"] = root_url
        env["ANTHROPIC_AUTH_TOKEN"] = "local"
        env["ANTHROPIC_MODEL"] = MODEL_ID
        env["ANTHROPIC_SMALL_FAST_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = MODEL_ID
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["API_TIMEOUT_MS"] = "600000"
        launch_cmd = [bin_path] if harness == "happy" else [bin_path, "--model", MODEL_ID]
    elif harness == "codex":
        launch_cmd = [bin_path, "-p", "qwen4_fast"]
    elif harness == "opencode":
        launch_cmd = [bin_path]
    elif harness == "pi":
        launch_cmd = [bin_path, "--provider", "qwen4_fast", "--model", MODEL_ID]
    elif harness == "hermes":
        launch_cmd = [bin_path, "-m", MODEL_ID]
    elif harness == "openclaude":
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = "local"
        env["OPENAI_MODEL"] = MODEL_ID
        launch_cmd = [bin_path]
    else:
        return

    print(f"\n  Launching {harness} in {project_dir} (Ctrl+C inside {harness} will NOT stop the server)...\n", flush=True)
    try:
        subprocess.run(launch_cmd, cwd=str(project_dir), env=env, check=False)
    except KeyboardInterrupt:
        pass
    print(
        f"\n  Exited {harness}. Local Qwen4 server is still warm on {root_url}!\n"
        f"  Re-enter instantly: `{cli}` (or `cd {project_dir} && {Path(bin_path).name}`)\n"
        f"  Free GPU memory   : `{cli} stop`",
        flush=True,
    )


# ============================================================================
# Day-2 CLI Commands: `tarnik connect`, `tarnik doctor`, `tarnik update`
# ============================================================================
def _connect_preview_spec(
    tool: str,
    target_dir: Path,
    base_url: str,
    ctx_window: int,
) -> Tuple[List[str], str, str, str]:
    """Return (target_paths, config_preview, launch_cmd, protocol_desc) for `tarnik connect <tool>`."""
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    max_out = min(32768, max(4096, ctx_window // 2))

    if tool == "opencode":
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"qwen4_fast/{MODEL_ID}",
            "provider": {
                "qwen4_fast": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)",
                    "options": {"baseURL": base_url, "apiKey": "local"},
                    "models": {
                        MODEL_ID: {
                            "name": "Qwen4-35B-A3B (Tarnik AI Inference Engine)",
                            "reasoning": True,
                            "tool_call": True,
                            "limit": {"context": ctx_window, "output": max_out},
                        }
                    },
                }
            },
        }
        return (
            [str(target_dir / "opencode.json")],
            json.dumps(cfg, indent=2),
            f'cd "{target_dir}" && opencode',
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "claude":
        cfg = {
            "env": {
                "ANTHROPIC_BASE_URL": root_url,
                "ANTHROPIC_AUTH_TOKEN": "local",
                "ANTHROPIC_MODEL": MODEL_ID,
                "ANTHROPIC_SMALL_FAST_MODEL": MODEL_ID,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ID,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ID,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
                "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
                "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx_window),
                "API_TIMEOUT_MS": "600000",
            }
        }
        return (
            [str(target_dir / ".claude" / "settings.local.json"), str(Path.home() / ".claude.json")],
            json.dumps(cfg, indent=2),
            f'cd "{target_dir}" && claude --model {MODEL_ID}',
            "Anthropic Messages API (/v1/messages)",
        )

    if tool == "codex":
        toml_preview = (
            "# ~/.codex/config.toml (non-clobbering upsert)\n"
            "[model_providers.qwen4_fast]\n"
            'name = "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)"\n'
            f'base_url = "{base_url}"\n'
            'wire_api = "responses"\n'
            'stream_idle_timeout_ms = 1200000\n\n'
            "[profiles.qwen4_fast]\n"
            f'model = "{MODEL_ID}"\n'
            'model_provider = "qwen4_fast"\n\n'
            f"# {target_dir / '.codex' / 'config.toml'}\n"
            'profile = "qwen4_fast"'
        )
        return (
            [str(Path.home() / ".codex" / "config.toml"), str(target_dir / ".codex" / "config.toml")],
            toml_preview,
            f'cd "{target_dir}" && codex -p qwen4_fast',
            "OpenAI Responses API (/v1/responses)",
        )

    if tool == "pi":
        cfg = {
            "$schema": "https://pi.dev/schemas/models.schema.json",
            "providers": {
                "qwen4_fast": {
                    "name": "Tarnik AI Inference Engine (Local Qwen4-35B-A3B)",
                    "api": "openai-completions",
                    "baseUrl": base_url,
                    "apiKey": "local",
                    "models": [
                        {
                            "id": MODEL_ID,
                            "name": "Qwen4-35B-A3B (Tarnik AI Inference Engine)",
                            "reasoning": True,
                            "input": ["text"],
                            "contextWindow": ctx_window,
                            "maxTokens": max_out,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ],
                }
            },
        }
        return (
            [str(Path.home() / ".pi" / "agent" / "models.json")],
            json.dumps(cfg, indent=2),
            f"pi --provider qwen4_fast --model {MODEL_ID}",
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "hermes":
        yaml_preview = (
            "model:\n"
            f"  default: {MODEL_ID}\n"
            "  provider: custom\n"
            f"  base_url: {base_url}\n"
            "  api_key: local"
        )
        return (
            [str(Path.home() / ".hermes" / "config.yaml")],
            yaml_preview,
            f"hermes -m {MODEL_ID}",
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "openclaude":
        env_preview = (
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n"
            f"ANTHROPIC_BASE_URL={root_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local"
        )
        return (
            [str(target_dir / ".env.qwen4_fast")],
            env_preview,
            f'cd "{target_dir}" && set -a && source .env.qwen4_fast && set +a && openclaude',
            "OpenAI (/v1/chat/completions) + Anthropic (/v1/messages)",
        )

    # cline
    guide_preview = (
        "VS Code Cline Settings:\n"
        "  API Provider : OpenAI Compatible\n"
        f"  Base URL     : {base_url}\n"
        "  API Key      : local\n"
        f"  Model ID     : {MODEL_ID}\n"
        f"  Context      : {ctx_window:,} tokens"
    )
    return (
        [str(target_dir / "CLIENT_SETUP.txt")],
        guide_preview,
        f"Open VS Code -> Cline -> API Provider: OpenAI Compatible -> Base URL: {base_url}",
        "OpenAI Chat Completions (/v1/chat/completions)",
    )


def _recorded_key(info: Dict[str, Any], port: int) -> str:
    # Never send the saved key to an override port or a stale listener.
    pid = info.get("pid")
    if info.get("port") == port and type(pid) is int and _is_pid_alive(pid):
        return str(_load_json(STATE_FILE).get("phone_api_key") or "")
    return ""


def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 90.0) -> Tuple[int, Dict[str, Any], float]:
    hdrs = {"Content-Type": "application/json", "Authorization": "Bearer local"}
    if headers:
        hdrs.update(headers)
    raw = json.dumps(payload).encode("utf-8")
    auth = hdrs.pop("Authorization")
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    req.add_unredirected_header("Authorization", auth)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dt = time.perf_counter() - t0
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, (body if isinstance(body, dict) else {}), dt
    except urllib.error.HTTPError as e:
        dt = time.perf_counter() - t0
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        return e.code, (body if isinstance(body, dict) else {"error": str(body)}), dt


def _run_connect_check(tool: str, port: int, host: str, api_key: str = "") -> bool:
    """Verify /health and run 1-prompt + 1-tool-call live smoke checks against the tool's native endpoint."""
    root_url = _server_url(host, port)
    print(f"\n=== tarnik connect {tool} --check ({root_url}) ===", flush=True)

    st, health = probe_qwen4_health(host, port, timeout=2.0, api_key=api_key)
    if st != "qwen4_fast":
        print(f"  [FAIL] /health unreachable at {root_url}/health (status={st})", flush=True)
        print("         Start the local server first with: tarnik", flush=True)
        return False
    print(
        f"  [PASS] /health          : ok ({health.get('backend', 'ready')}, max_seq={health.get('max_seq', '?')})",
        flush=True,
    )

    all_ok = True
    if tool == "claude":
        endpoint = f"{root_url}/v1/messages"
        extra_hdrs = {"x-api-key": "local", "anthropic-version": "2023-06-01"}
        prompt_payload = {
            "model": MODEL_ID,
            "max_tokens": 64,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_tokens": 128,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "tools": [{
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }],
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
        }
    elif tool == "codex":
        endpoint = f"{root_url}/v1/responses"
        extra_hdrs = {}
        prompt_payload = {
            "model": MODEL_ID,
            "max_output_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "off",
            "input": "Reply with exactly OK.",
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_output_tokens": 128,
            "temperature": 0,
            "reasoning_effort": "off",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }],
            "input": "Call get_weather for Tokyo.",
        }
    else:
        endpoint = f"{root_url}/v1/chat/completions"
        extra_hdrs = {}
        prompt_payload = {
            "model": MODEL_ID,
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_tokens": 128,
            "temperature": 0,
            "reasoning_effort": "off",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
        }

    if api_key and health.get("api_key_valid"):
        extra_hdrs["Authorization"] = f"Bearer {api_key}"

    def _extract_tps(resp_obj: Dict[str, Any], out_toks: int, dt_sec: float) -> float:
        timings = resp_obj.get("timings")
        if isinstance(timings, dict) and timings.get("decode_tokens_per_second"):
            return float(timings["decode_tokens_per_second"])
        telem = probe_qwen4_telemetry(host, port, timeout=1.0, api_key=api_key)
        if telem.get("last_decode_tps"):
            return float(telem["last_decode_tps"])
        return (out_toks / max(1e-6, dt_sec)) if out_toks > 0 else 0.0

    # 1. Prompt smoke check
    try:
        code, resp, dt = _post_json(endpoint, prompt_payload, headers=extra_hdrs)
        if code != 200:
            print(f"  [FAIL] Prompt smoke     : HTTP {code} ({dt * 1000:.0f} ms) — {resp}", flush=True)
            all_ok = False
        else:
            if tool == "claude":
                text_out = " ".join(b.get("text", "") for b in (resp.get("content") or []) if isinstance(b, dict) and b.get("type") == "text").strip()
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
            elif tool == "codex":
                text_out = str(resp.get("output_text") or "").strip()
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
            else:
                msg = ((resp.get("choices") or [{}])[0].get("message") or {})
                text_out = str(msg.get("content") or "").strip()
                out_toks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
            tps = _extract_tps(resp, out_toks, dt)
            if text_out:
                preview = text_out.replace("\n", " ")[:48]
                print(
                    f"  [PASS] Prompt smoke     : {endpoint.split(root_url)[-1]} · {dt * 1000:.0f} ms · "
                    f"{tps:.1f} tok/s · reply={preview!r}",
                    flush=True,
                )
            else:
                print(f"  [FAIL] Prompt smoke     : empty response ({dt * 1000:.0f} ms)", flush=True)
                all_ok = False
    except Exception as e:
        print(f"  [FAIL] Prompt smoke     : {e}", flush=True)
        all_ok = False

    # 2. Tool-call smoke check
    try:
        code, resp, dt = _post_json(endpoint, tool_payload, headers=extra_hdrs)
        if code != 200:
            print(f"  [FAIL] Tool-call smoke  : HTTP {code} ({dt * 1000:.0f} ms) — {resp}", flush=True)
            all_ok = False
        else:
            tool_name = ""
            tool_args = ""
            if tool == "claude":
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
                for b in (resp.get("content") or []):
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        tool_name = str(b.get("name") or "")
                        tool_args = json.dumps(b.get("input", {}), ensure_ascii=False)
                        break
            elif tool == "codex":
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
                for item in (resp.get("output") or []):
                    if isinstance(item, dict) and item.get("type") == "function_call":
                        tool_name = str(item.get("name") or "")
                        tool_args = str(item.get("arguments") or "{}")
                        break
            else:
                out_toks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
                tcs = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
                if tcs and isinstance(tcs[0], dict):
                    fn = tcs[0].get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    tool_args = str(fn.get("arguments") or "{}")
            tps = _extract_tps(resp, out_toks, dt)
            if tool_name == "get_weather":
                print(
                    f"  [PASS] Tool-call smoke  : {tool_name}({tool_args}) · {dt * 1000:.0f} ms · {tps:.1f} tok/s",
                    flush=True,
                )
            else:
                print(
                    f"  [FAIL] Tool-call smoke  : expected get_weather, got {tool_name or 'no tool call'} ({dt * 1000:.0f} ms)",
                    flush=True,
                )
                all_ok = False
    except Exception as e:
        print(f"  [FAIL] Tool-call smoke  : {e}", flush=True)
        all_ok = False

    print(f"  Result: {'ALL CHECKS PASSED ✓' if all_ok else 'FAILED ✗'}", flush=True)
    return all_ok


def cmd_connect(repo_root: Path, argv: List[str]) -> None:
    """Handle `tarnik connect <tool> [--write] [--check] [--dir <path>] [--port <port>]`."""
    ap = argparse.ArgumentParser(
        prog="tarnik connect",
        description="Preview, write, or test client configurations for the local Tarnik server.",
    )
    ap.add_argument("tool", nargs="?", default="", help=f"Target client ({', '.join(CONNECT_TOOLS)})")
    ap.add_argument("--write", action="store_true", help="Safely write/merge config files (non-clobbering, with .bak backup)")
    ap.add_argument("--check", action="store_true", help="Verify /health and run live 1-prompt + 1-tool-call smoke tests")
    ap.add_argument("--dir", dest="target_dir", default=".", help="Project directory for project-local configs (default: .)")
    ap.add_argument("--port", type=_daemon_port, default=0, help="Override local server port (default: auto from daemon or 8080)")
    args = ap.parse_args(argv)

    tool = args.tool.strip().lower()
    if not tool or tool not in CONNECT_TOOLS:
        if tool:
            print(f"ERROR: Unsupported client '{tool}'.", file=sys.stderr)
        print("Usage: tarnik connect <tool> [--write] [--check] [--dir <path>]\n")
        print("Supported clients:")
        proto_map = {
            "opencode": "/v1/chat/completions",
            "claude": "/v1/messages",
            "codex": "/v1/responses",
            "pi": "/v1/chat/completions",
            "hermes": "/v1/chat/completions",
            "openclaude": "/v1/chat/completions + /v1/messages",
            "cline": "/v1/chat/completions",
        }
        for t in CONNECT_TOOLS:
            spec = _install_spec(t)
            bname = spec[0] if spec else None
            inst = "installed ✓" if (bname and _find_bin(bname)) else ("VS Code ext" if t == "cline" else "not installed")
            print(f"  {t:<12s}  {proto_map[t]:<36s}  [{inst}]")
        print("\nExamples:")
        print("  tarnik connect claude                  # Preview .claude/settings.local.json")
        print("  tarnik connect opencode --write        # Merge opencode.json in current directory")
        print("  tarnik connect codex --write --check   # Configure Codex profile + run live check")
        if tool:
            sys.exit(2)
        return

    info = _load_json(SERVER_FILE)
    port = int(args.port or info.get("port") or 8080)
    host = info.get("host") or "127.0.0.1"
    api_key = _recorded_key(info, port)
    st, health = probe_qwen4_health(host, port, timeout=1.0, api_key=api_key)
    ctx_window = int((health.get("max_seq") if st == "qwen4_fast" else info.get("max_seq")) or 65536)
    base_url = _server_url(host, port) + "/v1"
    target_dir = Path(os.path.expanduser(args.target_dir)).resolve()

    paths, preview, launch_cmd, proto = _connect_preview_spec(tool, target_dir, base_url, ctx_window)
    spec = _install_spec(tool)

    if args.write:
        written = write_harness_config(target_dir, tool, base_url, ctx_window)
        print(f"=== Connected {tool} -> {base_url} ===", flush=True)
        print(f"  Protocol : {proto}", flush=True)
        for wp in written:
            print(f"  Wrote    : {wp}", flush=True)
        print(f"  Run      : {launch_cmd}", flush=True)
        if spec and not _find_bin(spec[0]):
            print(f"  Install  : {spec[2]}", flush=True)
    elif not args.check:
        print(f"=== tarnik connect {tool} (preview — no files modified) ===", flush=True)
        print(f"  Endpoint : {base_url} ({proto})", flush=True)
        print(f"  Context  : {ctx_window:,} tokens", flush=True)
        print(f"  Files    : {', '.join(paths)}", flush=True)
        print("\n--- Config Preview ---")
        print(preview)
        print("----------------------")
        print(f"  Run      : {launch_cmd}", flush=True)
        if spec:
            found = _find_bin(spec[0])
            if found:
                print(f"  Binary   : {found} ✓", flush=True)
            else:
                print(f"  Install  : {spec[2]}", flush=True)
        print(f"\n  Apply with : tarnik connect {tool} --write --dir \"{target_dir}\"", flush=True)
        print(f"  Verify live: tarnik connect {tool} --check", flush=True)

    if args.check:
        ok = _run_connect_check(tool, port, host, api_key)
        if not ok:
            sys.exit(1)


def _detect_doctor_gpu() -> Dict[str, Any]:
    """Detect GPU/VRAM/SM on CUDA or Apple Silicon chip/RAM on macOS."""
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip() or "Apple Silicon"
        except Exception:
            chip = "Apple Silicon"
        try:
            mem_bytes = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip())
            mem_gib = mem_bytes / (1024 ** 3)
        except Exception:
            mem_gib = 0.0
        return {"kind": "metal", "name": chip, "vram_total_mb": int(mem_gib * 1024), "mem_gib": mem_gib}

    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,compute_cap,driver_version,uuid",
                "--format=csv,noheader,nounits",
            ],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip().splitlines()
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "all").strip()
        first = cvd.split(",")[0].strip()
        gpus = []
        for ln in lines:
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                if cvd != "all" and p[0] != first and not (
                        first.startswith("GPU-") and len(p) > 6 and p[6].startswith(first)):
                    continue
                gpus.append({
                    "index": p[0],
                    "name": p[1],
                    "vram_used_mb": int(float(p[2])),
                    "vram_total_mb": int(float(p[3])),
                    "cc_raw": p[4],
                    "cc_major": int(p[4].split(".")[0]),
                    "driver": p[5] if len(p) > 5 else "",
                })
        if gpus and (cvd == "all" or len(gpus) == 1):
            pick = max(gpus, key=lambda g: (g["vram_total_mb"], g["cc_major"]))
            pick["kind"] = "cuda"
            return pick
    except Exception:
        pass
    return {"kind": "none"}


def _detect_host_ram_gib() -> Tuple[float, bool]:
    """Return (ram_gib, is_wsl2)."""
    is_wsl = False
    try:
        if sys.platform.startswith("linux"):
            ver = Path("/proc/version").read_text(errors="ignore").lower()
            is_wsl = ("microsoft" in ver) or ("wsl" in ver)
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / (1024 * 1024), is_wsl
        elif sys.platform == "darwin":
            b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            return b / (1024 ** 3), False
        elif os.name == "nt":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullTotalPhys / (1024 ** 3), False
    except Exception:
        pass
    return 0.0, is_wsl


def _disk_free_gib(path: Path) -> Optional[float]:
    cur = path
    try:
        while not cur.exists() and cur.parent != cur:
            cur = cur.parent
        if cur.exists():
            return shutil.disk_usage(str(cur)).free / (1024 ** 3)
    except Exception:
        pass
    return None


def cmd_doctor(repo_root: Path, argv: List[str]) -> None:
    """Handle `tarnik doctor` — crisp diagnostic table of hardware, binary, weights, harnesses & live server."""
    ap = argparse.ArgumentParser(prog="tarnik doctor", description="Run Tarnik AI Inference Engine environment and server diagnostics.")
    ap.add_argument("--port", type=_daemon_port, default=0, help="Override local server port to inspect")
    ap.add_argument("--models-dir", default=None, help="Override models directory to check")
    args = ap.parse_args(argv)

    st_data = _load_json(STATE_FILE)
    srv_info = _load_json(SERVER_FILE)
    port = int(args.port or srv_info.get("port") or 8080)

    gpu = _detect_doctor_gpu()
    ram_gib, is_wsl = _detect_host_ram_gib()

    # Determine weights track
    saved_track = st_data.get("track", "auto")
    if gpu.get("kind") == "metal":
        w_track = "iq3_xxs"
    elif saved_track == "nvfp4" or (saved_track == "auto" and gpu.get("kind") == "cuda" and gpu.get("cc_raw") == "12.0" and gpu.get("vram_total_mb", 0) >= 28000):
        w_track = "nvfp4"
    elif saved_track == "ud_iq4_xs" or (saved_track == "auto" and gpu.get("kind") == "cuda" and gpu.get("vram_total_mb", 0) >= 22000):
        w_track = "ud_iq4_xs"
    else:
        w_track = "iq3_xxs"
    ext = ".exe" if os.name == "nt" else ""
    expected_bins = [repo_root / f"qwen4_fast{ext}"]
    if gpu.get("kind") == "metal":
        expected_bins = [repo_root / "qwen4_fast_metal"]
    elif w_track != "nvfp4":
        expected_bins = [_iq_binary(repo_root)]

    # Verify cached weights via download_weights.py --resolve-only
    dl_script = repo_root / "tools" / "download_weights.py"
    resolve_info: Dict[str, Any] = {}
    explicit_md = args.models_dir or os.environ.get("QWEN4_MODELS_DIR") or st_data.get("models_dir")
    if dl_script.exists():
        rcmd = [sys.executable, str(dl_script), "--track", w_track, "--resolve-only"]
        if explicit_md:
            rcmd.extend(["--models-dir", str(explicit_md)])
        try:
            out = subprocess.check_output(rcmd, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
            resolve_info = json.loads(out)
        except Exception:
            resolve_info = {}

    models_dir = Path(resolve_info.get("models_dir") or explicit_md or (STATE_DIR / "models")).expanduser().absolute()
    free_gib = _disk_free_gib(models_dir)

    rows: List[Tuple[str, str]] = []
    # 1. OS / Arch
    os_str = f"{platform.system()} {platform.release()} ({platform.machine()}) · Python {platform.python_version()}"
    rows.append(("OS / Arch", os_str))

    # 2. GPU / Accelerator
    if gpu.get("kind") == "metal":
        rows.append(("Accelerator", f"{gpu['name']} ({gpu['mem_gib']:.0f} GiB Unified RAM · Metal 3.1)"))
    elif gpu.get("kind") == "cuda":
        sm = gpu["cc_raw"].replace(".", "")
        drv = f" · driver {gpu['driver']}" if gpu.get("driver") else ""
        rows.append((
            "GPU / VRAM",
            f"{gpu['name']} ({gpu['vram_used_mb']:,} / {gpu['vram_total_mb']:,} MiB · sm_{sm}{drv})",
        ))
    else:
        rows.append(("GPU / VRAM", "! No NVIDIA GPU (nvidia-smi) or Apple Silicon detected"))

    # 3. Host / WSL2 RAM
    if ram_gib > 0:
        wsl_tag = " (WSL2)" if is_wsl else ""
        rows.append(("Host RAM", f"{ram_gib:.1f} GiB{wsl_tag}"))
    else:
        rows.append(("Host RAM", "unknown"))

    # 4. Models Dir & Disk Free
    disk_str = f"{free_gib:.1f} GiB free" if free_gib is not None else "disk free unknown"
    rows.append(("Installation", str(repo_root)))
    rows.append(("Data Dir", str(STATE_DIR) + (" (legacy)" if STATE_DIR.name == ".qwen4_fast" else "")))
    rows.append(("Models Dir", f"{models_dir} ({disk_str})"))

    # 5. Report the cache layout and the file the link actually addresses.
    cache = models_dir / w_track
    rows.append(("Weights Cache", str(cache)))
    if resolve_info.get("main_model"):
        model = Path(resolve_info["main_model"])
        try:
            target = model.resolve(strict=True)
        except (OSError, RuntimeError):
            reason = "Broken link" if model.is_symlink() else "Missing or inaccessible"
            rows.append(("Main Model", f"! {reason}: {model}"))
        else:
            rows.append(("Main Model Dir", str(target.parent)))
            rows.append(("Main Model File", target.name))
            if target != model:
                rows.append(("Model Link", str(model)))
    if not resolve_info:
        rows.append(("Weights Status", "! Could not inspect the weights cache"))
    else:
        status = "✓ Core files present" if resolve_info.get("cached") else "! Core files missing or incomplete"
        rows.append(("Weights Status", status))
        if resolve_info.get("manifest_verified"):
            size = int(resolve_info["cached_bytes"]) / (1024 ** 3)
            manifest = f"✓ File sizes match .complete.json ({size:.2f} GiB)"
        elif os.path.lexists(cache / ".complete.json"):
            manifest = "! Invalid .complete.json or file sizes do not match"
        else:
            manifest = "No .complete.json · file sizes not verified"
        rows.append(("Manifest", manifest))

    # 6. Engine Binary + GEN_S + release tag
    paired = _sm86_default(repo_root, w_track)
    if paired:
        expected_bins = [_iq_binary(_rust_server(repo_root).parent)]
    found_bins = [b for b in expected_bins if b.is_file()]
    if found_bins:
        primary_bin = found_bins[0]
        rel_tag = ("local Rust Host" if paired else
                   _installed_tag(repo_root, st_data.get("binary_release_repo", ""), primary_bin.name) or "untracked")
        sz_mb = primary_bin.stat().st_size / (1024 * 1024)
        gen_s = _binary_supports_sampling(primary_bin)
        samp_lbl = "GEN_S sampling ✓" if gen_s else "legacy greedy only (run `tarnik update`)"
        rows.append(("Engine Binary", f"{primary_bin} ({sz_mb:.1f} MiB)"))
        rows.append(("Binary Caps", f"{samp_lbl} · release={rel_tag}"))
    else:
        rows.append(("Engine Binary", f"✗ missing ({expected_bins[0]})"))

    # 7. CLI Shim
    shim_p = _shim_path()
    if shim_p.exists():
        in_path = _cli_hint() == "tarnik"
        rows.append(("CLI Shim", f"✓ {shim_p}" + ("" if in_path else " (add parent dir to PATH)")))
    else:
        rows.append(("CLI Shim", f"! not installed (run: python3 tools/scaffold.py --install-shim)"))

    # 8. Installed Harnesses
    installed_h: List[str] = []
    missing_h: List[str] = []
    for h in ("opencode", "claude", "codex", "pi", "hermes", "openclaude"):
        if _find_bin(h):
            installed_h.append(h)
        else:
            missing_h.append(h)
    h_str = (
        f"✓ {', '.join(installed_h)}" if installed_h else "none installed"
    )
    if missing_h:
        h_str += f"  (available via `tarnik connect`: {', '.join(missing_h)})"
    rows.append(("Harnesses assistant", h_str))

    # 9. Live Server /health + /v1/telemetry
    host = srv_info.get("host") or "127.0.0.1"
    api_key = _recorded_key(srv_info, port)
    hst, hdata = probe_qwen4_health(host, port, timeout=1.5, api_key=api_key)
    if hst == "qwen4_fast":
        telem = probe_qwen4_telemetry(host, port, timeout=1.5, api_key=api_key)
        samp_on = telem.get("sampling_enabled", hdata.get("sampling_enabled"))
        samp_tag = "GEN_S" if samp_on else "greedy"
        rows.append((
            "Server Health",
            f"✓ RUNNING on {_server_url(host, port)} (PID {hdata.get('pid', '?')} · {hdata.get('backend', '?')})",
        ))
        if telem:
            v_str = _format_vram_line(telem)
            req_t = int(telem.get("requests_total", 0))
            last_dec = float(telem.get("last_decode_tps", 0.0))
            last_acc = float(telem.get("last_avg_accept", 1.0))
            t_parts = [
                f"ctx={telem.get('max_seq', '?')}",
                f"sampling={samp_tag}",
                f"reqs={req_t}",
                f"up={_fmt_uptime(float(telem.get('uptime_sec', 0.0)))}",
            ]
            if req_t > 0 or last_dec > 0:
                t_parts.append(f"last={last_dec:.1f} tok/s ({last_acc:.2f}×)")
            if v_str:
                t_parts.append(v_str)
            rows.append(("Telemetry", " · ".join(t_parts)))
    else:
        rows.append(("Server Health", f"· not running on port {port} (start anytime with: {_cli_hint()})"))

    print("=== Tarnik AI Inference Engine Doctor ===", flush=True)
    for k, v in rows:
        print(f"  {k:<20s}: {v}", flush=True)


def _platform_release_asset_name() -> Optional[str]:
    mach = platform.machine().lower()
    if sys.platform == "darwin" and mach in ("arm64", "aarch64"):
        return "qwen4_fast-macos-arm64.tar.gz"
    if os.name == "nt" and mach in ("amd64", "x86_64"):
        return "qwen4_fast-windows-x86_64.zip"
    if sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        return "qwen4_fast-linux-x86_64.tar.gz"
    return None


def _installed_tag(repo_root: Path, release_repo: str, target: str = "") -> str:
    state = _load_config(STATE_FILE)
    if state.get("binary_release_repo") != release_repo or state.get("binary_release_root") != str(repo_root):
        return ""
    tag = state.get("binary_release_tag")
    if tag == "local-source" and state.get("binary_release_target") != target:
        return ""
    return tag if isinstance(tag, str) else ""


def _record_release(repo_root: Path, release_repo: str, tag: str, target: str = "") -> None:
    state = _load_config(STATE_FILE)
    state.update(binary_release_repo=release_repo, binary_release_root=str(repo_root),
                 binary_release_tag=tag, binary_release_target=target,
                 binary_updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _save_json(STATE_FILE, state)


def _github_headers() -> Dict[str, str]:
    hdrs = {
        "User-Agent": "qwen4_fast-updater",
        "Accept": "application/vnd.github+json",
    }
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok.strip()}"
    return hdrs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _parse_sha256sums(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", s)
        if m:
            digest = m.group(1).lower()
            fname = m.group(2).strip().lstrip("./")
            out[fname] = digest
            out[Path(fname).name] = digest
    return out


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> List[Path]:
    """Safely extract .tar.gz or .zip into dest_dir, blocking path traversal, returning extracted files."""
    extracted: List[Path] = []
    dest_resolved = dest_dir.resolve()
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (dest_resolved / member.filename).resolve()
                if dest_resolved not in target.parents:
                    raise RuntimeError(f"Unsafe zip member path: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target = (dest_resolved / member.name).resolve()
                if dest_resolved not in target.parents:
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted.append(target)
    return extracted


def cmd_update(repo_root: Path, argv: List[str]) -> None:
    """Handle `tarnik update [--check] [--force]` — check/download/verify/atomically swap release binaries."""
    ap = argparse.ArgumentParser(prog="tarnik update", description="Install the latest stable Tarnik binaries or an exact QWEN4_RELEASE_TAG.")
    ap.add_argument("--check", action="store_true", help="Only check current vs latest GitHub Release version and exit")
    ap.add_argument("--force", action="store_true", help="Re-download and install even if recorded release tag matches")
    args = ap.parse_args(argv)

    if not args.check and (repo_root / ".tarnik-sm86").is_file():
        ap.error("Update the complete installation with bash tools/tarnik-linux-sm86.sh install from source.")
    # The installed command remains bound to one source directory.
    install_dir = os.environ.get("QWEN4_DIR")
    if install_dir and Path(os.path.expanduser(install_dir)).resolve() != repo_root.resolve():
        print(f"ERROR: This launcher updates {repo_root}, but QWEN4_DIR selects {install_dir}. "
              "Run tools/scaffold.py update in the intended source directory with its Python interpreter.", file=sys.stderr)
        sys.exit(1)

    asset_name = _platform_release_asset_name()
    owner, name = RELEASE_REPO.split("/")
    release_repo = f"{os.environ.get('QWEN4_REPO_OWNER') or owner}/{os.environ.get('QWEN4_REPO_NAME') or name}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", release_repo):
        sys.exit("Invalid QWEN4_REPO_OWNER or QWEN4_REPO_NAME")
    current_tag = _installed_tag(repo_root, release_repo)
    pin = os.environ.get("QWEN4_RELEASE_TAG", "").strip()
    endpoint = "tags/" + urllib.parse.quote(pin, safe="") if pin else "latest"
    api_url = os.environ.get("QWEN4_RELEASE_API_URL") or f"https://api.github.com/repos/{release_repo}/releases/{endpoint}"
    manual_url = f"https://github.com/{release_repo}/releases"

    def refuse(reason: str) -> None:
        print(f"ERROR: {reason}\n  Manual releases: {manual_url}", file=sys.stderr)
        sys.exit(1)

    try:
        headers = _github_headers()
        if not api_url.startswith("https://api.github.com/"):
            headers.pop("Authorization", None)
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        if isinstance(e, urllib.error.HTTPError) and e.code == 404:
            if pin:
                refuse(f"Release {pin} not found.")
            refuse("No stable release found. Set QWEN4_RELEASE_TAG to an available prerelease.")
        refuse(f"Could not query GitHub Releases: {e}")
    if not isinstance(rel, dict) or rel.get("draft") or not isinstance(rel.get("tag_name"), str):
        refuse("Updates require a published, tagged release.")

    latest_tag = rel["tag_name"].strip()
    if pin and latest_tag != pin:
        refuse(f"Expected release {pin}, got {latest_tag!r}.")
    if not latest_tag or (rel.get("prerelease") and not pin):
        refuse("Automatic updates require a stable release. Use QWEN4_RELEASE_TAG for a prerelease.")
    published_at = str(rel.get("published_at") or "")[:10]
    html_url = str(rel.get("html_url") or manual_url)
    assets = rel.get("assets") or []

    up_to_date = current_tag == latest_tag and all(
        (_iq_binary(repo_root) if name.startswith("qwen4_fast_iq") else repo_root / name).is_file()
        for name in RELEASE_FILES.get(asset_name, ())
    )

    target_asset = next((a for a in assets if isinstance(a, dict) and a.get("name") == asset_name), None)
    sums_asset = next(
        (a for a in assets if isinstance(a, dict) and str(a.get("name", "")).lower() == "sha256sums.txt"),
        None,
    )

    print("=== Tarnik AI Inference Engine Update ===", flush=True)
    print(f"  Install path    : {repo_root}", flush=True)
    print(f"  Current version : {current_tag or 'untracked (local build or pre-v0.3.0)'}", flush=True)
    print(f"  Target release  : {latest_tag}" + (f" ({published_at})" if published_at else ""), flush=True)
    print(f"  Release URL     : {html_url}", flush=True)
    if asset_name:
        if target_asset:
            sz_mb = float(target_asset.get("size") or 0) / (1024 * 1024)
            print(f"  Platform asset  : {asset_name} ({sz_mb:.1f} MiB)", flush=True)
        else:
            print(f"  Platform asset  : {asset_name} (not attached to {latest_tag})", flush=True)
    else:
        print(f"  Platform asset  : unsupported prebuilt arch ({platform.system()} {platform.machine()})", flush=True)

    if not asset_name or not target_asset or not target_asset.get("browser_download_url"):
        refuse(f"No compatible binary archive for {platform.system()} {platform.machine()} in {latest_tag}.")
    if not sums_asset or not sums_asset.get("browser_download_url"):
        refuse(f"No SHA256SUMS.txt for {latest_tag}.")

    if args.check:
        if up_to_date:
            print(f"  Status          : ✓ Up to date ({latest_tag}).", flush=True)
        else:
            print(f"  Status          : ↑ Update available ({current_tag or 'untracked'} -> {latest_tag}). "
                  "Repeat this command without --check to install.", flush=True)
        return

    if up_to_date and not args.force:
        print(f"  ✓ Already up to date ({latest_tag}). Pass --force to reinstall.", flush=True)
        return

    dl_url = str(target_asset["browser_download_url"])
    # Stage inside repo_root so final os.replace() stays atomic on the same filesystem
    with tempfile.TemporaryDirectory(prefix=".qwen4_update_", dir=str(repo_root)) as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_path = tmp_dir / asset_name
        print(f"  Downloading {asset_name}...", flush=True)
        try:
            dreq = urllib.request.Request(dl_url, headers={"User-Agent": "qwen4_fast-updater"})
            with urllib.request.urlopen(dreq, timeout=180) as resp, open(archive_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        except Exception as e:
            print(f"ERROR: Failed to download {dl_url}: {e}", file=sys.stderr)
            sys.exit(1)

        try:
            sreq = urllib.request.Request(str(sums_asset["browser_download_url"]), headers={"User-Agent": "qwen4_fast-updater"})
            with urllib.request.urlopen(sreq, timeout=30) as sresp:
                sums_txt = sresp.read().decode("utf-8", errors="replace")
        except Exception as e:
            refuse(f"Failed to fetch SHA256SUMS.txt: {e}")
        try:
            _install_release(repo_root, archive_path, sums_txt, release_repo, latest_tag, stop_server=True)
        except ConfigError as e:
            refuse(str(e))


def _install_release(repo_root: Path, archive_path: Path, sums_txt: str, release_repo: str,
                     latest_tag: str, *, stop_server: bool = False) -> None:
    """Verify and swap only the runtime files, leaving source and release metadata untouched."""
    asset_name = archive_path.name
    expected_sha = _parse_sha256sums(sums_txt).get(asset_name)
    if not expected_sha:
        raise ConfigError(f"{asset_name} is missing from SHA256SUMS.txt.")
    actual_sha = _sha256_file(archive_path)
    if actual_sha != expected_sha:
        raise ConfigError(f"SHA-256 mismatch for {asset_name}! Expected {expected_sha}, got {actual_sha}.")
    print(f"  ✓ SHA-256 verified ({actual_sha[:16]}...)", flush=True)

    tmp_dir = archive_path.parent
    extract_dir = tmp_dir / "extracted"
    extract_dir.mkdir()
    try:
        files = _safe_extract_archive(archive_path, extract_dir)
        runtime = RELEASE_FILES[asset_name]
        names = {p.name for p in files}
        ext = ".exe" if asset_name.endswith(".zip") else ""
        old_iq, new_iq = "qwen4_fast_iq" + ext, "tarnik_iq" + ext
        if old_iq in runtime and new_iq in names:
            runtime = (runtime - {old_iq}) | {new_iq}
        if (len(names) != len(files) or any(p.parent != extract_dir for p in files) or
                not runtime <= names or names - runtime - {"VERSION", "LICENSE", "THIRD_PARTY_NOTICES.md"}):
            raise ValueError(f"Unexpected or missing files in {asset_name}.")
        if "VERSION" in names and latest_tag.startswith("v"):
            version = (extract_dir / "VERSION").read_text(encoding="utf-8").strip()
            if f"v{version}" != latest_tag:
                raise ValueError(f"Archive VERSION {version!r} does not match {latest_tag}.")
        extracted_files = [p for p in files if p.name in runtime]
    except Exception as e:
        raise ConfigError(f"Failed to extract {asset_name}: {e}") from e

    installed = [repo_root / src.name for src in extracted_files]
    # A pinned older release must replace the worker preferred by the launcher.
    if old_iq in runtime and (repo_root / new_iq).exists():
        installed[installed.index(repo_root / old_iq)] = repo_root / new_iq
    backed_up = [(dest.with_name(dest.name + ".prev"), dest) for dest in installed if dest.exists()]
    swaps = list(zip(extracted_files, installed))
    swaps.extend((tmp_dir / prev.name, prev) for prev, _ in backed_up)
    # Keep recovery copies outside the download directory if rollback itself fails.
    recovery = Path(tempfile.mkdtemp(prefix=".qwen4_rollback_", dir=repo_root))
    snapshots: Dict[Path, Path] = {}
    replaced: List[Path] = []
    failures = []
    was_running = False
    try:
        for src in extracted_files:
            if os.name != "nt":
                src.chmod(0o755)
        for _, dest in swaps:
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise OSError(f"Unsafe update destination {dest}")
            if dest.exists():
                snapshot = recovery / dest.name
                try:
                    os.link(dest, snapshot)
                except OSError:
                    shutil.copy2(dest, snapshot)
                snapshots[dest] = snapshot
        for prev, dest in backed_up:
            shutil.copy2(dest, tmp_dir / prev.name)

        if stop_server:
            srv_info = _load_json(SERVER_FILE)
            srv_port = int(srv_info.get("port") or 8080)
            was_running = probe_qwen4_health(
                srv_info.get("host") or "127.0.0.1", srv_port, timeout=1.0,
                api_key=_recorded_key(srv_info, srv_port))[0] == "qwen4_fast"
        if was_running:
            print("  Active Tarnik AI Inference Engine daemon detected — stopping cleanly before binary swap...", flush=True)
            if not stop_daemon():
                sys.exit("Update aborted because the server could not be stopped.")

        for src, dest in swaps:
            os.replace(src, dest)
            replaced.append(dest)
        _record_release(repo_root, release_repo, latest_tag)
    except (Exception, KeyboardInterrupt) as exc:
        for dest in reversed(replaced):
            try:
                if dest in snapshots:
                    os.replace(snapshots[dest], dest)
                else:
                    dest.unlink(missing_ok=True)
            except OSError as err:
                failures.append(f"{dest}: {err}")
        if failures:
            print(f"ERROR: Rollback incomplete. Recovery files in {recovery}: {failures}", file=sys.stderr)
        elif was_running:
            print(f"  Daemon was stopped. Restart with: {_cli_hint()}", file=sys.stderr)
        raise ConfigError(f"Update failed: {exc}") from exc
    finally:
        if not failures:
            shutil.rmtree(recovery)

    print(f"  ✓ Updated to {latest_tag}:", flush=True)
    for p in installed:
        cap = ""
        if p.suffix != ".dll":
            cap = " (GEN_S sampling ✓)" if _binary_supports_sampling(p) else " (greedy)"
        print(f"    - {p}{cap}", flush=True)
    if backed_up:
        cli = _cli_hint()
        print("  For a tracked rollback, select the previous checkout and QWEN4_RELEASE_TAG, "
              "then run tools/scaffold.py update --force with its Python interpreter.", flush=True)
        print(f"  Emergency offline restore after {cli} stop (use --force on the next update):", flush=True)
        for prev_bak, dest in backed_up:
            if os.name == "nt":
                print(f'    Move-Item -Force "{prev_bak}" "{dest}"', flush=True)
            else:
                print(f'    mv -f "{prev_bak}" "{dest}"', flush=True)
    if was_running:
        print(f"  Daemon was stopped for the update. Restart anytime with: {_cli_hint()}", flush=True)


def _shim_path(name: str = "tarnik") -> Path:
    if os.name == "nt":
        return STATE_DIR / "bin" / f"{name}.cmd"
    return Path.home() / ".local/bin" / name


def _cli_hint() -> str:
    shim = _shim_path()
    found = shutil.which("tarnik", path=USER_PATH)
    if found and Path(found) == shim:
        return "tarnik"
    cmd = [str(shim)] if shim.is_file() else [sys.executable, str(Path(__file__).resolve())]
    return subprocess.list2cmdline(["cmd", "/c", *cmd]) if os.name == "nt" else shlex.join(cmd)


def install_cli_shims(repo_root: Path, py_bin: str) -> Path:
    """Install tarnik and the legacy qwen4 entry point with identical arguments."""
    script = repo_root / "tools/scaffold.py"
    if os.name == "nt":
        text = f'@echo off\r\n"{py_bin}" "{script}" %*\r\n'
    else:
        text = f'#!/usr/bin/env bash\nexec {shlex.join([py_bin, str(script)])} "$@"\n'
    paths = (_shim_path(), _shim_path("qwen4"))
    for shim in paths:
        if shim.is_symlink():
            raise ConfigError(f"Refusing to replace symbolic link {shim}.")
    try:
        for shim in paths:
            _write_config(shim, text)
            if os.name != "nt":
                shim.chmod(0o755)
    except OSError as exc:
        raise ConfigError(f"Cannot install CLI shim {shim}: {exc}") from exc
    return paths[0]


def _rust_server(repo_root: Path) -> Path:
    directory = repo_root if (repo_root / ".tarnik-sm86").is_file() else repo_root / "rust/target/release"
    return directory / ("tarnik-server.exe" if os.name == "nt" else "tarnik-server")


def _iq_binary(directory: Path) -> Path:
    ext = ".exe" if os.name == "nt" else ""
    current = directory / f"tarnik_iq{ext}"
    legacy = directory / f"qwen4_fast_iq{ext}"
    return legacy if not current.exists() and legacy.is_file() else current


def _sm86_default(repo_root: Path, track: str) -> bool:
    """Select the Rust pair only after the Linux SM86 build succeeds."""
    if not sys.platform.startswith("linux") or track not in ("auto", "iq3_xxs", "ud_iq4_xs"):
        return False
    server = _rust_server(repo_root)
    stamp = server.with_name(".tarnik-sm86")
    if not stamp.is_file() or not (repo_root / "VERSION").is_file():
        return False
    version = (repo_root / "VERSION").read_text().strip()
    actual = stamp.read_text()
    if not version or actual.partition("\n")[0] != version:
        return False
    expected = version + "\n"
    for program in (server.with_name("tarnik"), server, _iq_binary(server.parent)):
        if not program.is_file() or not os.access(program, os.X_OK):
            raise ConfigError(f"Missing {program}. Rebuild with bash tools/tarnik-linux-sm86.sh build or use --python.")
        expected += f"{_sha256_file(program)}  {program.name}\n"
    if actual != expected:
        raise ConfigError("Mismatched SM86 build. Rebuild with bash tools/tarnik-linux-sm86.sh build or use --python.")
    return True


def _rust_start_error(server: Path, detail: str) -> ConfigError:
    return ConfigError(
        f"Cannot start {server} ({detail}).\n"
        "From the Tarnik source root, build the executable and place it at the path above.\n"
        "  cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server\n"
        "Repeat the command with --python to use Python."
    )


def _serve_track(argv: List[str]) -> str:
    for i, arg in enumerate(argv):
        if arg == "--track" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--track="):
            return arg.split("=", 1)[1]
    return "auto"


def _serve_rust(repo_root: Path, argv: List[str]) -> None:
    # Use the same TOML defaults as native tarnik. A CLI --engine-dir would
    # override the user's profile, so pass the installation only as a fallback.
    os.environ["_TARNIK_LAUNCHER_ROOT"] = str(repo_root)
    if "--user-config" not in argv:
        argv = ["--user-config", *argv]
    _exec_rust(_rust_server(repo_root), argv)


def _exec_rust(program: Path, argv: List[str]) -> None:
    cmd = [str(program), *argv]
    try:
        if os.name == "posix":
            return os.execv(cmd[0], cmd)
        child = subprocess.Popen(cmd)
    except OSError as exc:
        if program.stem == "tarnik":
            raise ConfigError(
                f"Cannot start {program} ({exc.strerror or exc}). Build the Rust CLI with:\n"
                "  cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-cli -p tarnik-server"
            ) from exc
        raise _rust_start_error(program, exc.strerror or str(exc)) from exc
    # Windows delivers Ctrl+C to both processes sharing the console. Let Rust drain the worker.
    try:
        sys.exit(child.wait())
    except KeyboardInterrupt:
        sys.exit(child.wait())


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and stream.encoding != "utf-8":
            stream.reconfigure(errors="backslashreplace")
    repo_root = Path(__file__).resolve().parent.parent

    argv = list(sys.argv[1:])
    if argv in (["--version"], ["-V"]):
        version = repo_root / "VERSION"
        print("tarnik " + (version.read_text().strip() if version.is_file() else "unversioned"))
        return
    if argv and not argv[0].startswith("-"):
        sub = argv[0].lower()
        rest = argv[1:]
        if sub in ("preview", "profiles", "import", "hardware"):
            cli = _rust_server(repo_root).with_name("tarnik.exe" if os.name == "nt" else "tarnik")
            return _exec_rust(cli, [sub, *rest])
        if sub == "serve":
            if rest[:1] == ["--rust"]:
                return _serve_rust(repo_root, rest[1:])
            if rest[:1] == ["--python"]:
                rest = rest[1:]
                argv = [sub, *rest]
            elif _sm86_default(repo_root, _serve_track(rest)):
                return _serve_rust(repo_root, rest)
            script = str(repo_root / "tools" / "serve.py")
            if os.name == "posix":
                # Keep the PID and the exact script identity checked by "tarnik stop".
                os.execv(sys.executable, [sys.executable, script, *rest])
            import runpy
            previous = sys.argv
            try:
                sys.argv = argv
                runpy.run_path(script, run_name="__main__")
            finally:
                sys.argv = previous
            return
        if sub == "stop":
            argv = ["--stop", *rest]
        if sub == "status":
            sp = argparse.ArgumentParser(prog="tarnik status", description="Show warm server daemon status & live telemetry.")
            sp.add_argument("--port", type=_daemon_port, default=0, help="Override local server port")
            sargs = sp.parse_args(rest)
            show_daemon_status(port_override=sargs.port or None)
            return
        if sub == "doctor":
            cmd_doctor(repo_root, rest)
            return
        if sub == "update":
            cmd_update(repo_root, rest)
            return
        if sub == "connect":
            cmd_connect(repo_root, rest)
            return
        if sub == "help":
            argv = ["--help"]
        elif sub in ("chat", "ui", "browser"):
            argv = ["--harness", "browser"] + rest
        elif sub in ALL_HARNESSES:
            argv = ["--harness", sub] + rest

    ap = argparse.ArgumentParser(
        prog="tarnik",
        description="Tarnik AI Inference Engine launcher and server manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Commands:\n"
            "  tarnik                          Pick a client or start the API server\n"
            "  tarnik opencode                 Start/reuse a daemon and launch OpenCode\n"
            "  tarnik chat                     Start/reuse a daemon and open Browser Chat\n"
            "  tarnik api [--rust|--python]    Start/reuse a background server\n"
            "  tarnik serve [options]          Run in the foreground (tarnik serve --help)\n"
            "  tarnik serve --rust [options]   Require the local Rust server\n"
            "  tarnik serve --python [opts]    Use Python and the original engine\n"
            "  tarnik --phone                  Enable LAN access with a Bearer token and QR code\n"
            "  tarnik connect <tool> [opts]    Preview, write or check client configs\n"
            "                                  (opencode, claude, codex, pi, hermes, openclaude, cline)\n"
            "  tarnik doctor                   Inspect hardware, weights and server health\n"
            "  tarnik update [--check]         Check for or install a prebuilt engine\n"
            "  tarnik status                   Show live server status and telemetry\n"
            "  tarnik stop [--port PORT]       Stop the daemon or a verified manual Linux server\n"
            "With the Rust CLI installed:\n"
            "  tarnik preview [options]        Resolve a launch without starting a worker\n"
            "  tarnik profiles                 List profiles\n"
            "  tarnik import SCRIPT            Convert a legacy launch command to TOML\n"
            "  tarnik hardware                 Probe the selected device\n"
        ),
    )
    ap.add_argument("--models-dir", default=None, help="Path to models directory (auto-detects shared or local models)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "ud_iq4_xs", "iq3_xxs", "metal"], default="auto")
    ap.add_argument("--fp6", action="store_true")
    ap.add_argument("--fp4", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=_daemon_port)
    ap.add_argument("--harness", choices=sorted(ALL_HARNESSES), default="auto")
    kv_modes = ("bf16", "fp8", "int8", "int4", "k8v4")
    ap.add_argument("--max-seq", type=int)
    ap.add_argument("--kv", choices=kv_modes)
    runtime = ap.add_mutually_exclusive_group()
    runtime.add_argument("--rust", action="store_true", help="Require the local Rust daemon")
    runtime.add_argument("--python", action="store_true", help="Use Python even after a Linux SM86 source build")
    ap.add_argument("--project", default="", help="Project folder name or path")
    ap.add_argument("--phone", "--lan", dest="phone", action="store_true", help="Expose on Tailscale/LAN with Bearer token + QR code")
    ap.add_argument("--collect-choices", default="", help="Collect interactive choices up front and write JSON to this path")
    ap.add_argument("--apply-choices", default="", help="Load choices from JSON written by --collect-choices")
    ap.add_argument("--install-shim", action="store_true", help="Install tarnik and its qwen4 compatibility alias")
    ap.add_argument("--status", action="store_true", help="Show warm server daemon status")
    ap.add_argument("--stop", action="store_true", help="Stop the daemon or a verified manual Linux server")
    ap.add_argument("--dry-run", action="store_true", help="Scaffold files without booting the GPU server")
    args = ap.parse_args(argv)

    rust_server = None
    if (args.rust or args.python) and (args.stop or args.status or args.install_shim or args.collect_choices or args.dry_run):
        ap.error("--rust and --python are only for starting or reusing a daemon")
    if args.rust:
        rust_server = _rust_server(repo_root)
        if not rust_server.is_file() or not os.access(rust_server, os.X_OK):
            raise _rust_start_error(rust_server, "missing or not executable")

    if args.dry_run and (args.stop or args.status or args.install_shim or args.collect_choices):
        ap.error("--dry-run is only for project scaffolding")
    if args.stop:
        if not stop_daemon(allow_manual=True, port_override=args.port):
            sys.exit(1)
        return
    if args.status:
        show_daemon_status(port_override=args.port)
        return
    if args.install_shim:
        shim = install_cli_shims(repo_root, sys.executable)
        print(f"  ✓ Installed {shim} (compatibility alias: qwen4)", flush=True)
        if _cli_hint() != "tarnik":
            print(f"  Put {shim.parent} first on PATH to use this installation.", flush=True)
        return

    if args.collect_choices:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        _save_json(Path(args.collect_choices), choices)
        return

    prev = _load_json(STATE_FILE)
    if args.port is None:
        try:
            args.port = _daemon_port(str(prev.get("port", 8080)))
        except (ValueError, argparse.ArgumentTypeError):
            ap.error("Invalid saved port. Specify --port between 1 and 65535.")
    if args.apply_choices and Path(args.apply_choices).exists():
        choices = _load_json(Path(args.apply_choices))
        harness = choices.get("harness", args.harness)
        project_raw = choices.get("project", args.project)
        phone = bool(choices.get("phone", args.phone))
    else:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        harness = choices["harness"]
        project_raw = choices["project"]
        phone = bool(choices["phone"])

    track = args.track if args.track != "auto" else prev.get("track", "auto")
    prec_flag = "--fp4" if args.fp4 else ("--fp6" if args.fp6 else prev.get("prec_flag", "--fp6"))
    max_seq = args.max_seq if args.max_seq is not None else choices.get("max_seq", prev.get("max_seq"))
    kv = args.kv or choices.get("kv", prev.get("kv"))
    if max_seq is not None and (type(max_seq) is not int or not 17 <= max_seq <= 2147483647):
        ap.error("--max-seq must be between 17 and 2147483647")
    if kv is not None and kv not in kv_modes:
        ap.error("unsupported --kv mode")
    project_dir = resolve_project_dir(project_raw, repo_root)
    if args.dry_run:
        ctx_win = max_seq or (262144 if track == "nvfp4" else (16384 if track == "metal" else 65536))
        base_url = _server_url("0.0.0.0" if phone else args.host, args.port) + "/v1"
        created = scaffold_project_files(project_dir, harness, base_url, ctx_win, project_only=True)
        print(f"[dry-run] harness={harness} project={project_dir} ctx={ctx_win} created={created}")
        return

    # Resolve models_dir cleanly without ever duplicating weights
    models_dir = args.models_dir or os.environ.get("QWEN4_MODELS_DIR") or prev.get("models_dir")
    if not models_dir:
        try:
            sys.path.insert(0, str(repo_root / "tools"))
            import download_weights as dw
            t = args.track if args.track in ("nvfp4", "ud_iq4_xs", "iq3_xxs") else "iq3_xxs"
            p, _ = dw.resolve_models_dir(None, t, repo_root)
            models_dir = str(p)
        except Exception:
            models_dir = str(STATE_DIR / "models")

    models_dir = str(Path(models_dir).expanduser().resolve())
    bind_host = "0.0.0.0" if phone else args.host
    api_key = _ensure_api_token(persist=False) if (phone or bind_host not in ("127.0.0.1", "localhost")) else ""

    if not args.python and _sm86_default(repo_root, track):
        rust_server = _rust_server(repo_root)
    serve_script = repo_root / "tools" / "serve.py"
    active_port, health_data, _ = start_or_reuse_daemon(
        serve_script=serve_script,
        rust_server=rust_server,
        max_seq=max_seq, kv=kv,
        models_dir=str(models_dir),
        track=track,
        prec_flag=prec_flag,
        host=bind_host,
        port=args.port,
        api_key=api_key,
    )
    # Persist choices only when the requested daemon is confirmed healthy.
    st = _load_json(STATE_FILE)
    st.update({
        "harness": harness,
        "project_dir": str(project_dir),
        "models_dir": models_dir,
        "track": health_data["track"],
        "prec_flag": prec_flag,
        "max_seq": max_seq, "kv": kv,
        "port": active_port,
        "phone": phone,
    })
    if api_key:
        st["phone_api_key"] = api_key
    _save_json(STATE_FILE, st)
    # A normal launch must not replace a different installation on PATH.
    if not any(os.path.lexists(_shim_path(name)) for name in ("tarnik", "qwen4")):
        install_cli_shims(repo_root, sys.executable)
    launch_harness_session(
        harness=harness,
        project_dir=project_dir,
        port=active_port,
        health_data=health_data,
        phone=phone,
        api_key=api_key,
    )


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        sys.exit(f"ERROR: {exc}")
