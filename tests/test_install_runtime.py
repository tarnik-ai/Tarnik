"""Offline checks for the Tarnik AI Inference Engine user installation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tools import download_weights


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux user installation')
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.source = self.home / 'source tree'
        self.bin = self.home / '.local/bin'
        self.base = self.home / '.local/lib/tarnik'
        self.current = self.base / 'current'
        self.release = self.source / 'rust/target/release'
        self.release.mkdir(parents=True)
        self.env = dict(HOME=str(self.home), PATH=os.environ['PATH'], CUDA_VISIBLE_DEVICES='',
                        PYTHONDONTWRITEBYTECODE='1', QWEN4_NONINTERACTIVE='1')
        for name in ('VERSION', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'profiles/expert_profile_q4ep.bin',
                     'profiles/agent-venus-iq4-xs.toml', 'tools/install_runtime.py', 'tools/serve.py',
                     'tools/chat_ui.html', 'tools/download_weights.py', 'tools/scaffold.py'):
            target = self.source / name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(ROOT / name, target)
        self.installer = self.source / 'tools/install_runtime.py'
        manifest = (ROOT / 'VERSION').read_text().strip() + '\n'
        for name in ('tarnik', 'tarnik-server', 'tarnik_iq'):
            path = self.release / name
            path.write_text(f'#!/bin/sh\necho {name}\n')
            path.chmod(0o700)
            manifest += f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n'
        (self.release / '.tarnik-sm86').write_text(manifest)

    def invoke(self, *args, fail=False):
        result = subprocess.run(args, cwd=self.home, env=self.env, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)
        return result.stderr if fail else result.stdout

    def test_upgrade_and_rollback_without_source_or_data_migration(self):
        self.invoke(sys.executable, self.source / 'tools/scaffold.py', '--install-shim')
        old = (self.bin / 'qwen4').read_bytes()
        self.invoke(sys.executable, self.installer)
        original = self.current.resolve(strict=True)
        self.assertEqual((self.base / 'qwen4.before-install').read_bytes(), old)
        self.invoke(sys.executable, self.installer)
        self.assertEqual(self.current.resolve(), original)
        (self.source / 'tools/chat_ui.html').write_text('new chat')
        self.invoke(sys.executable, self.installer)
        updated = self.current.resolve()
        self.assertNotEqual(updated, original)
        self.assertEqual((self.base / 'previous').resolve(), original)
        self.source.rename(self.home / 'unavailable')
        for cmd in ('tarnik', 'qwen4', 'tarnik_iq'):
            self.assertEqual(self.invoke(self.bin / cmd).strip(), 'tarnik_iq' if cmd == 'tarnik_iq' else 'tarnik')
        self.invoke(sys.executable, self.current / 'tools/install_runtime.py', '--rollback')
        self.assertEqual(self.current.resolve(), original)
        self.assertEqual((self.base / 'previous').resolve(), updated)
        (updated / 'tarnik-server').write_bytes(b'bad')
        self.assertIn('Mismatched', self.invoke(sys.executable, self.current / 'tools/install_runtime.py', '--rollback', fail=True))
        self.assertEqual(self.current.resolve(), original)
        self.assertFalse((self.home / '.tarnik').exists())
        self.assertFalse((self.home / '.qwen4_fast').exists())

    def test_protect_unrelated_command_and_reject_bad_pair(self):
        self.bin.mkdir(parents=True)
        path = self.bin / 'qwen4'
        path.symlink_to('/nonexistent')
        self.assertIn('Refusing', self.invoke(sys.executable, self.installer, fail=True))
        self.assertTrue(path.is_symlink())
        path.unlink()
        (self.release / 'tarnik_iq').write_bytes(b'wrong')
        self.assertIn('Mismatched', self.invoke(sys.executable, self.installer, fail=True))
        self.assertFalse(os.path.lexists(self.current))
        self.assertFalse(os.path.lexists(self.bin / 'tarnik'))

    def test_doctor_paths_and_manifest(self):
        def doctor(*args):
            return self.invoke(sys.executable, self.source / 'tools/scaffold.py', 'doctor', *args)

        new = self.home / '.tarnik'
        legacy = self.home / '.qwen4_fast'
        self.assertIn(str(new / 'models'), doctor())
        legacy.mkdir()
        self.assertIn(str(legacy / 'models'), doctor())
        self.assertFalse(new.exists())
        new.mkdir()
        self.assertIn(str(legacy / 'models'), doctor())
        models = self.home / 'custom models'
        self.env['QWEN4_MODELS_DIR'] = str(self.home / 'env models')
        (legacy / 'state.json').write_text(json.dumps({'models_dir': str(self.home / 'saved')}))
        self.assertIn(self.env['QWEN4_MODELS_DIR'], doctor())
        sizes = dict.fromkeys(download_weights._track_core_markers('iq3_xxs'), 2048)
        for name, size in sizes.items():
            (models / name).parent.mkdir(parents=True, exist_ok=True)
            (models / name).write_bytes(b'x' * size)
        args = ('--models-dir', models)
        output = doctor(*args)
        for text in ('Harnesses assistant', 'No .complete.json', 'Core files present', 'Main Model Dir',
                     str(models / 'iq3_xxs'), 'qwen4_iq.q4iq', 'tarnik_iq'):
            self.assertIn(text, output)
        main = models / 'iq3_xxs/qwen4_iq.q4iq'
        real = self.home / 'weights/model.gguf'
        real.parent.mkdir()
        main.rename(real)
        main.symlink_to(real)
        manifest = main.parent / '.complete.json'
        manifest.write_text(json.dumps({'files': sizes}))
        output = doctor(*args)
        for text in (str(real.parent), real.name, str(main), 'File sizes match'):
            self.assertIn(text, output)
        real.write_bytes(b'x' * 2050)
        self.assertIn('sizes do not match', doctor(*args))
        real.unlink()
        output = doctor(*args)
        self.assertIn('Broken link', output)
        self.assertIn('Core files missing', output)
