# Tarnik modification: use the Unsloth F16 projector filename.
"""Exercise sample launchers with an isolated model directory and no engine."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


class LaunchPathsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        (self.tmp / "tools").mkdir()
        shutil.copy(self.root / "tools/launch_paths.sh", self.tmp / "tools")

    def test_shared_paths(self):
        models = self.tmp / "models"
        models.mkdir()
        shared = self.tmp / "Qwen4 shared"
        (models / "Qwen4-35B-A3B.root").write_text(f"{shared}\n")
        projector = shared / "Visual/mmproj-F16-Unsloth.gguf"
        projector.parent.mkdir(parents=True)
        projector.touch()
        env = dict(HOME=str(self.tmp), PATH=os.environ["PATH"], QWEN4_PYTHON="echo")
        for script in self.root.glob("run-*.sh"):
            with self.subTest(script=script.name):
                path = shutil.copy(script, self.tmp)
                out = subprocess.check_output(["bash", path], env=env, text=True)
                server, engine = out.split("--engine-cmd ", 1)
                server_args = shlex.split(server)
                args = shlex.split(engine)
                model_id = "swift-qwen4-35b-a3b" if "Swift" in script.name else "qwen4-35b-a3b"
                self.assertEqual(server_args.count("--model-id"), 1)
                self.assertEqual(server_args[server_args.index("--model-id") + 1], model_id)
                self.assertNotIn("--model-id", args)
                self.assertNotIn("--kv-resident", server_args)
                self.assertEqual(args.count("--kv-resident"), 1)
                self.assertEqual(args[args.index("--kv-resident") + 1], "65536")
                quant = "BF16" if "bf16" in script.name else "Q8_0" if "q80" in script.name else "IQ4_NL"
                self.assertEqual(args[args.index("--ple-gguf") + 1],
                                 str(shared / f"ngram/Qwen4-35B-A3B-ngram-{quant}.gguf"))
                self.assertEqual(args[args.index("--dflash") + 1], str(shared / "DFlash2/dflash2_q4.q4iq"))
                if "bf16" in script.name or "iq4nl-ram" in script.name:
                    self.assertEqual(args[args.index("--mmproj") + 1], str(projector))
                    self.assertIn("--vision-cpu", args)
                else:
                    self.assertNotIn("--mmproj", args)
                self.assertNotIn("--mtp", args)
                self.assertTrue(Path(args[args.index("--model") + 1]).is_relative_to(shared))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux source build")
    def test_paired_launch_and_explicit_python_fallback(self):
        directory = self.tmp / "rust/target/release"
        directory.mkdir(parents=True)
        programs = ("tarnik", "tarnik-server", "qwen4_fast_iq")
        for name in programs:
            (directory / name).symlink_to(shutil.which("echo"))
        (self.tmp / "VERSION").write_text("1.0.0")
        hashes = subprocess.check_output(["sha256sum", *programs], cwd=directory, text=True)
        (directory / ".tarnik-sm86").write_text("1.0.0\n" + hashes)
        env = dict(HOME=str(self.tmp), PATH=os.environ["PATH"])
        for script in self.root.glob("run-*.sh"):
            with self.subTest(script=script.name):
                path = shutil.copy(script, self.tmp)
                output = subprocess.check_output(["bash", path], env=env, text=True)
                self.assertIn("'./rust/target/release/qwen4_fast_iq'", output)
                self.assertNotIn("serve.py", output)
                output = subprocess.check_output(["bash", path], env=dict(env, QWEN4_PYTHON="echo"), text=True)
                self.assertIn("'./qwen4_fast_iq'", output)
                self.assertIn("serve.py", output)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux source build")
    def test_sm86_failed_build_preserves_pair_and_helper_forwards_options(self):
        helper = shutil.copy(self.root / "tools/tarnik-linux-sm86.sh", self.tmp / "tools")
        shutil.copy(self.root / "VERSION", self.tmp)
        (self.tmp / "rust").mkdir()
        (self.tmp / "rust/Cargo.lock").touch()
        cargo = self.tmp / "cargo"
        cargo.write_text("""#!/bin/bash
set -eu
stage=$CARGO_TARGET_DIR/release
mkdir -p "$stage"
for name in tarnik tarnik-server; do
    printf '#!/bin/bash\\n# %s\\necho "$_TARNIK_DEFAULT_PORT $*"\\n' "$BUILD" > "$stage/$name"
    chmod +x "$stage/$name"
done
""")
        cargo.chmod(0o700)
        (self.tmp / "tools/build_iq.sh").write_text("""set -eu
[[ $BUILD != cuda_error ]] || exit 9
printf '#!/bin/bash\\n# %s\\nexit 0\\n' "$BUILD" > "$2"
chmod +x "$2"
""")
        env = dict(PATH=str(self.tmp) + os.pathsep + os.environ["PATH"], BUILD="GEN_S")

        def run(*args):
            return subprocess.run(["bash", helper, *args], env=env, cwd=self.tmp,
                                  capture_output=True, text=True, timeout=10)

        result = run("build")
        self.assertEqual(result.returncode, 0, result.stderr)
        directory = self.tmp / "rust/target/release"
        original = {p: p.read_bytes() for p in directory.iterdir()}
        for failure in ("cuda_error", "no_sampling"):
            env["BUILD"] = failure
            self.assertNotEqual(run("build").returncode, 0)
            for path, data in original.items():
                self.assertEqual(path.read_bytes(), data)
        self.assertEqual(run("preview", "--config", "file.toml").stdout.strip(),
                         "18080 preview --config file.toml")
        env["QWEN4_PORT"] = "18900"
        self.assertEqual(run("serve", "--port", "9090", "--host=::1").stdout.strip(),
                         "18900 serve --port 9090 --host=::1")
        (directory / "tarnik-server").write_bytes(b"changed")
        self.assertNotEqual(subprocess.run(["bash", "tools/launch_paths.sh"], env=env,
                                          cwd=self.tmp, capture_output=True).returncode, 0)

    def test_model_overrides(self):
        with self.subTest(layout="legacy"):
            tmp = str(self.tmp)
            models = self.tmp / "test models"
            projector = models / "iq3_xxs" / "mmproj-F16-Unsloth.gguf"
            projector.parent.mkdir(parents=True)
            env = dict(HOME=tmp, PATH=os.environ["PATH"], QWEN4_PYTHON="echo",
                       QWEN4_MODELS_DIR=str(models), QWEN4_GGUF_DIR=tmp)
            for pattern in ("*-iq4nl-ram.sh", "*-q80-direct-kv64k.sh", "*-bf16-direct*.sh"):
                for script in self.root.glob("run-" + pattern):
                    path = shutil.copy(script, tmp)
                    for vision in (False, True):
                        if vision:
                            projector.touch()
                        out = subprocess.check_output(["bash", path], env=env, text=True)
                        args = shlex.split(out.split("--engine-cmd ", 1)[1])
                        if "q80" in script.name:
                            self.assertTrue(args[args.index("--ple-gguf") + 1].startswith(tmp + "/Qwen4-"))
                        elif vision or "bf16" in script.name:
                            self.assertEqual(args[args.index("--mmproj") + 1], str(projector))
                            self.assertIn("--vision-cpu", args)
                        else:
                            self.assertNotIn("--mmproj", args)
                    projector.unlink()
