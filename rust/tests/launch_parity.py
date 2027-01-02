"""Offline Linux launch differential. No real devices, weights, or worker processes."""
import contextlib
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import serve


def reference(root, args):
    out = io.StringIO()
    with patch.object(serve, "__file__", str(root / "tools/serve.py")), \
            patch.object(sys, "argv", ["serve.py", *args]), contextlib.redirect_stdout(out):
        serve.main()
    # Rust previews also report the API ID. These empty fixtures lack GGUF metadata.
    return {**json.loads(out.getvalue()), "model_id": "qwen4-35b-a3b"}


def main(binary, launcher=None):
    binary = str(Path(binary).resolve(strict=True))
    if launcher:
        launcher = str(Path(launcher).resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="test launch ") as tmp:
        root = Path(tmp).resolve()
        # Keep a local SM86 build marker out of the reference fixtures.
        binary = shutil.copy(binary, root / "tarnik-server")
        if launcher:
            launcher = shutil.copy(launcher, root / "tarnik")
        probe = root / "nvidia-smi"
        probe.write_text("""#!/bin/sh
case "$1" in
  --query-gpu=index,name,*) echo "0, Test Device, $TEST_MEM, $TEST_CC" ;;
  *) echo "0, $TEST_MEM, $TEST_CC" ;;
esac
""")
        probe.chmod(0o755)
        models = root / "models"
        for path in ["tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja",
                     "iq3_xxs/qwen4_iq.q4iq",
                     "ud_iq4_xs/qwen4_ud_iq4xs.q4iq", "nvfp4/qwen4_gpu.q4b",
                     "iq3_xxs/expert_profile_q4ep.bin", "custom trunk.gguf"]:
            (models / path).parent.mkdir(exist_ok=True, parents=True)
            (models / path).touch()
        args = ["--models-dir", str(models), "--dry-run", "--json"]
        targets = [[], ["--track", "metal"], ["--track", "nvfp4", "--fp4"],
                   ["--track", "ud_iq4_xs", "--kv", "int8", "--kv-resident", "0"],
                   ["--track", "iq3_xxs", "--pf-chunk", "4096", "--vram-reserve-mb", "1"],
                   ["--iq-model", str(models / "custom trunk.gguf"), "--max-seq", "16384"],
                   ["--engine-cmd", "opaque-private-argument --max-seq 1234"]]
        env = dict(HOME=str(root), PATH=str(root) + os.pathsep + os.defpath, QWEN4_API_KEY="private-key")
        checked = 0
        with patch.dict(os.environ, env, clear=True):
            devices = [(0, "8.0"), (8192, "8.6"), (12288, "8.6"), (24576, "8.9"),
                       (32768, "12.0"), (32768, "12.1")]
            for (mib, capability), markers, mode in itertools.product(devices,
                    [b"", b"GEN_S --prefix-cache-slots"], [[], ["--no-sampling", "--prefix-cache-slots", "0"]]):
                os.environ.update(TEST_MEM=str(mib), TEST_CC=capability)
                for name in ("qwen4_fast", "qwen4_fast_iq", "qwen4_fast_metal"):
                    (root / name).write_bytes(markers)
                for target in targets:
                    flags = args + target + mode
                    expected = reference(root, flags)
                    cmd = subprocess.run([binary, *flags], cwd=root, capture_output=True, text=True, timeout=10)
                    assert cmd.returncode == 0 and "private" not in cmd.stdout + cmd.stderr, cmd.stderr
                    actual = json.loads(cmd.stdout)
                    assert actual["schema_version"] == 1
                    if "--engine-cmd" in flags:
                        assert all(actual[f] is None for f in ("model", "ple", "draft", "kv", "argv"))
                    else:
                        assert actual["model"] and actual["ple"] and actual["draft"] and actual["kv"]
                    assert actual == expected, (mib, capability, markers, flags, actual, expected)
                    checked += 1
        print(f"{checked} launch previews matched")
        bad = [*args, "--engine-cmd", "private-worker --credential=value", "--max-seq", "bad"]
        for cmd in ([binary], [sys.executable, str(Path(serve.__file__).resolve())]):
            result = subprocess.run([*cmd, *bad], capture_output=True, text=True, timeout=10)
            assert result.returncode and not result.stdout and "private" not in result.stderr
            failure = json.loads(result.stderr)
            assert failure["schema_version"] == 1 and failure["error"]["option"] == "--max-seq", failure
        env.update(CUDA_VISIBLE_DEVICES="")
        if launcher:
            config_dir = root / '.config/tarnik'
            (config_dir / 'profiles').mkdir(parents=True)
            (config_dir / 'config.toml').write_text("max_seq = 2048\nmmproj = 'inherited.gguf'\n")
            script = root / 'legacy.sh'
            script.write_text("qwen4 serve --rust --model 'models/custom trunk.gguf' --pf-chunk 8192 "
                              "--ctx-size 16k --prefix-cache-slots 0 --no-vision --ple 'table a.gguf' "
                              "--draft 'draft.q4iq' --ple-io direct\n")
            def cli(*argv):
                output = subprocess.check_output([launcher, *argv], env=env, cwd=root, text=True, timeout=10)
                assert 'private' not in output
                return output
            (config_dir / 'profiles/demo.toml').write_text(cli('import', str(script)))
            assert cli('profiles').splitlines() == ['demo']
            preview = json.loads(cli('preview', '--json', '--profile', 'demo', '--ctx-size', '32k'))
            flags = ['--dry-run', '--json', '--no-config', '--model', str(models / 'custom trunk.gguf'),
                     '--pf-chunk', '8192', '--max-seq', '32768', '--prefix-cache-slots', '0',
                     '--ple', str(root / 'table a.gguf'), '--draft', str(root / 'draft.q4iq'), '--ple-io', 'direct']
            assert preview == json.loads(subprocess.check_output([binary, *flags], env=env, cwd=root, timeout=10))
            assert '--mmproj' not in preview['argv'] and preview['max_seq'] == 32768
            assert json.loads(cli('preview', '--json'))['max_seq'] == 2048
            direct = json.loads(subprocess.check_output([binary, *args], env=env, cwd=root, timeout=10))
            assert direct['max_seq'] == 65536 and '--mmproj' not in direct['argv']
            # TOML overrides the legacy environment, and an explicit flag overrides TOML.
            config = config_dir / 'config.toml'
            config.write_text("cors = 'https://app.invalid'\n")
            env['QWEN4_CORS_ORIGINS'] = 'invalid'
            cli('preview', '--json')
            config.write_text("cors = 'https://app.invalid/path'\n")
            del env['QWEN4_CORS_ORIGINS']
            cli('preview', '--json', '--cors', 'none')
            rejected = subprocess.run([launcher, 'preview'], env=env, cwd=root, capture_output=True, timeout=10)
            assert rejected.returncode and b'--cors' in rejected.stderr
            config.write_text("track = 'iq3_xxs'\nkv = 'int8'\nkv_resident = 0\nkv_swap_slots = 2\nkv_swap_mb = 256\n")
            preview = json.loads(cli('preview', '--json', '--kv-swap-mb', '512'))
            assert preview['argv'][-4:] == ['--kv-swap-slots', '2', '--kv-swap-mb', '512']
            print('CLI, profile import, isolation and server preview matched')
        # Configuration errors must precede model I/O, including with header validation.
        with patch.dict(os.environ, env, clear=True):
            for flag, value in (("--cors", "*"), ("--cors", "https://app.invalid/path"), ("--cors", "*,https://app.invalid"),
                                ("--cors", "http://user@host"), ("--cors", "https://app.invalid:65536"),
                                ("--kv-resident", "2"), ("--kv-resident", "68"),
                                ("--prefix-cache-slots", "33"), ("--prefix-cache-slots", "-2"),
                                ("--port", "65536"), ("--port", "-1"),
                                ("--max-seq", "0"), ("--max-seq", "2147483648")):
                flags = args + ["--track", "iq3_xxs", "--kv", "int8", flag, value]
                if value == "*":
                    flags += ["--api-key", ""]  # Override the fixture key with keyless mode.
                if flag == "--kv-resident":
                    flags += ["--max-seq", "65"]
                result = subprocess.run([binary, *flags, "--validate-models"], cwd=root,
                                        capture_output=True, text=True, timeout=10)
                assert result.returncode and not result.stdout and flag in result.stderr, result
                assert json.loads(result.stderr)["error"]["option"] == flag
                with contextlib.redirect_stderr(io.StringIO()):
                    try:
                        reference(root, flags)
                    except SystemExit as e:
                        assert e.code == 2
                    else:
                        raise AssertionError(flags)
            for track, option, extra in (
                ("metal", "--kv", ["--kv", "k8v4"]),
                ("nvfp4", "--kv", ["--kv", "k8v4"]),
                ("iq3_xxs", "--kv-resident", ["--kv", "k8v4", "--kv-resident", "4"]),
                ("iq3_xxs", "--kv-grow", ["--kv", "int8", "--kv-grow"]),
                ("iq3_xxs", "--kv-swap-mb", ["--kv-swap-mb", "512"]),
                ("iq3_xxs", "--kv-swap-slots", ["--kv", "int8", "--kv-resident", "4", "--kv-swap-slots", "1"]),
                ("iq3_xxs", "--kv-swap-slots", ["--kv", "int8", "--kv-resident", "0", "--prefix-cache-slots", "0",
                                                "--kv-swap-slots", "1"]),
            ):
                flags = args + ["--track", track, *extra]
                result = subprocess.run([binary, *flags], cwd=root, capture_output=True, text=True, timeout=10)
                assert result.returncode and not result.stdout, result
                assert json.loads(result.stderr)["error"]["option"] == option, result
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    try:
                        reference(root, flags)
                    except SystemExit as exc:
                        assert exc.code == 2 and json.loads(errors.getvalue())["error"]["option"] == option
                    else:
                        raise AssertionError(flags)
            for flags in (["--kv", "k8v4"], ["--kv", "int8", "--kv-resident", "0", "--kv-swap-slots", "2"],
                          ["--kv", "int8", "--kv-resident", "4096", "--kv-grow"]):
                preview_args = args + ["--track", "iq3_xxs", *flags]
                preview = json.loads(subprocess.check_output([binary, *preview_args], cwd=root, timeout=10))
                assert preview == reference(root, preview_args) and preview["kv"] == flags[1]
                if "--kv-grow" in flags:
                    assert preview["argv"][-1] == "--kv-grow"
                elif flags[1] == "int8":
                    assert preview["argv"][-4:] == ["--kv-swap-slots", "2", "--kv-swap-mb", "1024"]
            for track, slots in (("ud_iq4_xs", "32"), ("nvfp4", "33")):
                flags = args + ["--track", track, "--prefix-cache-slots", slots]
                if track != "nvfp4":
                    flags += ["--kv", "int8", "--max-seq", "65", "--kv-resident", "64"]
                preview = json.loads(subprocess.check_output([binary, *flags], cwd=root, timeout=10))
                assert preview == reference(root, flags) and preview["prefix_cache_slots"] == int(slots)
            # With an exact native command, use its defaults and the last setting.
            for name, options, seq, slots in (
                ("qwen4_fast", "", 262144, 0),
                ("qwen4_fast_metal.exe", "", 16384, 0),
                ("qwen4_fast_iq", "--max-seq 512 --max-seq 256 --prefix-cache-slots 3 --no-prefix-cache", 256, 0),
                ("tarnik_iq", "--max-seq 512 --max-seq 256 --prefix-cache-slots 3", 256, 3),
                ("qwen4_fast.exe", "--prefix-cache-slots 3 --prefix-cache-slots 33", 262144, 33),
                ("other", "--max-seq 512 --max-seq 256", 512, 0),
            ):
                command = f'"{root}/private dir/{name}" --serve-stdin {options}'
                flags = args + ["--engine-cmd", command]
                preview = json.loads(subprocess.check_output([binary, *flags], cwd=root, timeout=10))
                assert preview == reference(root, flags) and preview["argv"] is None
                assert (preview["max_seq"], preview["prefix_cache_slots"]) == (seq, slots)
        # An installed pair must work outside the project directory. Explicit
        # CLI paths and TOML profiles must still select an independent worker.
        paired = root / "rust/target/release"
        paired.mkdir(parents=True)
        server = shutil.copy(binary, paired / "tarnik-server")
        version = subprocess.check_output([server, "--version"], text=True).split()[-1]
        shutil.copy(launcher or binary, paired / "tarnik")
        (paired / "qwen4_fast_iq").write_bytes(b"GEN_S")
        stamp = version + "\n" + "".join(
            f"{hashlib.sha256((paired / name).read_bytes()).hexdigest()}  {name}\n"
            for name in ("tarnik", "tarnik-server", "qwen4_fast_iq"))
        (paired / ".tarnik-sm86").write_text(stamp)
        (root / "VERSION").write_text(version + "\n")
        (root / "rust/Cargo.toml").touch()
        (root / "tools").mkdir()
        scaffold = shutil.copy(Path(serve.__file__).with_name("scaffold.py"), root / "tools")
        (paired / "qwen4_fast_iq").chmod(0o700)
        if launcher:
            config.write_text("max_seq = 2048\n")
            shutil.copy(serve.__file__, root / "tools")
            cli_env = dict(env, QWEN4_PYTHON=sys.executable, QWEN4_NONINTERACTIVE="1")
            def invoke(program, *flags):
                return subprocess.check_output([program, *flags], cwd=models, env=cli_env,
                                               text=True, timeout=15)
            native = paired / "tarnik"
            invoke(native, "--install-shim")
            installed = root / ".local/bin/tarnik"
            old = root / ".local/bin/qwen4"
            for program in (native, installed, old):
                assert invoke(program, "--version").strip() == "tarnik " + version
                assert "tarnik connect" in invoke(program, "--help")
                assert "tarnik connect codex" in invoke(program, "connect", "codex")
                for sub in ("api", "chat", "opencode", "status", "stop", "doctor", "update"):
                    assert "usage: tarnik" in invoke(program, sub, "--help")
                assert "--port" in invoke(program, "serve", "--python", "--help")
                assert "demo" in invoke(program, "profiles").splitlines()
                assert "max_seq" in invoke(program, "import", script)
                assert invoke(program, "hardware").strip()
                for action in (["preview"], ["serve", "--dry-run"], ["serve", "--rust", "--dry-run"]):
                    defaults = json.loads(invoke(program, *action, "--json", "--models-dir", models))
                    assert defaults["max_seq"] == 2048
                    plan = json.loads(invoke(program, *action, "--track", "iq3_xxs", "--json",
                                             "--models-dir", models, "--profile", "demo", "--ctx-size", "32k"))
                    assert plan["max_seq"] == 32768 and Path(plan["argv"][0]) == paired / "qwen4_fast_iq"
            invoke(installed, "connect", "codex", "--write")
            assert (models / ".codex/config.toml").is_file()
            assert "[profiles.qwen4_fast]" in (root / ".codex/config.toml").read_text()
            print("Native tarnik, installed tarnik and qwen4 alias matched outside the project")
        config = root / "rollback.toml"
        config.write_text('engine_dir = "."\n')
        for command in ([server], [sys.executable, scaffold, "serve"]):
            for extra, expected in (([], paired), (["--engine-dir", str(root)], root),
                                    (["--config", str(config)], root),
                                    (["--config", str(config), "--engine-dir", str(paired)], paired)):
                preview = json.loads(subprocess.check_output([*command, *args, "--track", "iq3_xxs", *extra],
                                     cwd=models, env=env, timeout=10))
                assert Path(preview["argv"][0]) == expected / "qwen4_fast_iq", preview
        # A profile without engine_dir must not make the launcher run a worker
        # from the caller's working directory, with or without a paired build.
        config.write_text('max_seq = 16384\n')
        (models / "qwen4_fast_iq").touch()
        for expected in (paired, root):
            if expected == root:
                (paired / "qwen4_fast_iq").write_bytes(b"different worker")
                failed = subprocess.run([server, *args, "--track", "iq3_xxs"], cwd=models, env=env,
                                        capture_output=True, timeout=10)
                assert failed.returncode != 0 and not failed.stdout
                (paired / ".tarnik-sm86").unlink()
            preview = json.loads(subprocess.check_output(
                [sys.executable, scaffold, "serve", "--rust", *args, "--track", "iq3_xxs", "--config", config],
                cwd=models, env=env, timeout=10))
            assert Path(preview["argv"][0]) == expected / "qwen4_fast_iq", preview
            assert preview["max_seq"] == 16384
        for track in ("iq3_xxs", "nvfp4"):
            result = subprocess.run([binary, *args, "--validate-models", "--track", track],
                                    env=env, cwd=root, capture_output=True, text=True, timeout=10)
            assert result.returncode and not result.stdout
            assert "model validation failed: --model" in result.stderr, result.stderr


if __name__ == "__main__":
    main(*sys.argv[1:])
