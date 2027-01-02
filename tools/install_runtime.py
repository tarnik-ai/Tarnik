#!/usr/bin/env python3
"""Install a complete Linux SM86 build for the current user, without model files."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import scaffold


ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = ('tarnik', 'tarnik-server', 'tarnik_iq', '.tarnik-sm86')
RESOURCES = ('VERSION', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
             'profiles/expert_profile_q4ep.bin', 'profiles/agent-venus-iq4-xs.toml',
             'tools/scaffold.py', 'tools/serve.py', 'tools/download_weights.py',
             'tools/install_runtime.py', 'tools/chat_ui.html')


def verify(directory):
    if not scaffold._sm86_default(directory, 'iq3_xxs'):
        raise ValueError(f'Incomplete SM86 build in {directory}')
    digest = hashlib.sha256()
    for name in (*PROGRAMS, *RESOURCES):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or unsafe runtime file {path}')
        if name not in PROGRAMS[:3]:  # The manifest already covers the three executables.
            digest.update(bytes.fromhex(scaffold._sha256_file(path)))
    return digest.hexdigest()[:12]


def stage(versions):
    release = ROOT / 'rust/target/release'
    with tempfile.TemporaryDirectory(dir=versions) as tmp:
        runtime = Path(tmp) / 'runtime'
        for name in (*PROGRAMS, *RESOURCES):
            src = (release if name in PROGRAMS else ROOT) / name
            dst = runtime / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        digest = verify(runtime)
        version = (runtime / 'VERSION').read_text().strip()
        if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-[a-zA-Z0-9.-]+)?', version):
            raise ValueError('Invalid VERSION')
        commit = 'source'
        if (ROOT / '.git').exists():
            commit = subprocess.check_output(['git', 'rev-parse', '--short=7', 'HEAD'], cwd=ROOT, text=True).strip()
        # Local edits may produce multiple builds at one commit.
        dest = versions / f'{version}-{commit}-{digest}'
        if not os.path.lexists(dest):
            runtime.rename(dest)
        elif dest.is_symlink() or verify(dest) != digest:
            raise ValueError(f'Existing runtime differs at {dest}')
        return dest


def linked_version(link, versions):
    if not os.path.lexists(link):
        return None
    if not link.is_symlink():
        raise ValueError(f'Expected a version link at {link}')
    target = link.resolve(strict=True)
    if target.parent != versions.resolve() or not target.is_dir():
        raise ValueError(f'Unexpected version link {link}')
    return target


def replace_link(path, target):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        link = Path(tmp) / 'link'
        link.symlink_to(os.path.relpath(target, path.parent))
        link.replace(path)


def switch(base, rollback):
    versions = base / 'versions'
    if versions.is_symlink():
        raise ValueError(f'Refusing to follow {versions}')
    versions.mkdir(exist_ok=True)
    current, previous = base / 'current', base / 'previous'
    old = linked_version(current, versions)
    prior = linked_version(previous, versions)
    if rollback:
        if not prior or not old:
            raise ValueError('No previous version to restore')
        dest = prior
        if not dest.name.endswith('-' + verify(dest)):
            raise ValueError(f'Previous version has changed at {dest}')

    bindir = Path.home() / '.local/bin'
    bindir.mkdir(parents=True, exist_ok=True)
    changes = {}
    backups = {}
    for name in ('tarnik', 'qwen4', 'tarnik_iq'):
        path = bindir / name
        target = current / ('tarnik' if name == 'qwen4' else name)
        if path.is_symlink() and os.readlink(path) == os.path.relpath(target, bindir):
            continue
        if os.path.lexists(path):
            if path.is_symlink() or not path.is_file() or name == 'tarnik_iq' or path.stat().st_size > 4096:
                raise ValueError(f'Refusing to replace {path}')
            lines = path.read_text().splitlines()
            args = shlex.split(lines[1]) if len(lines) == 2 else []
            if (len(args) != 4 or args[0] != 'exec' or not args[2].endswith('/tools/scaffold.py')
                    or args[3] != '$@' or lines[0] != '#!/usr/bin/env bash'):
                raise ValueError(f'Unrecognized launcher {path}')
            backup = base / f'{name}.before-install'
            if os.path.lexists(backup):
                raise ValueError(f'Preserving existing backup {backup}')
            backups[path] = backup
        changes[path] = target

    if not rollback:
        dest = stage(versions)
    try:
        for path, backup in backups.items():
            os.link(path, backup)
        if old and old != dest:
            replace_link(previous, old)
        replace_link(current, dest)
        for path, target in changes.items():
            replace_link(path, target)
    except (OSError, KeyboardInterrupt):
        if old:
            replace_link(current, old)
        else:
            current.unlink(missing_ok=True)
        if prior:
            replace_link(previous, prior)
        else:
            previous.unlink(missing_ok=True)
        for path in changes:
            if path.is_symlink():
                path.unlink()
            if path in backups and backups[path].exists():
                if path.exists():
                    backups[path].unlink()
                else:
                    backups[path].replace(path)
        raise
    print(f'Tarnik AI Inference Engine installed at {dest}')
    print(f'Commands in {bindir} — tarnik, qwen4, tarnik_iq')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollback', action='store_true')
    args = parser.parse_args()
    base = Path.home() / '.local/lib/tarnik'
    if base.is_symlink():
        raise ValueError(f'Refusing to follow {base}')
    base.mkdir(parents=True, exist_ok=True)
    with (base / '.install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch(base, args.rollback)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, scaffold.ConfigError, subprocess.CalledProcessError) as error:
        sys.exit(f'Installation failed: {error}')
