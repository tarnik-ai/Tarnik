"""Build an exported Tarnik source tree without Git or a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class BuildVersionTest(unittest.TestCase):
    def test_exported_sources(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree / "tools").mkdir()
            for file in (root / "tools").glob("build*.sh"):
                shutil.copy(file, tree / "tools")
            shutil.copy(root / "VERSION", tree)
            env = dict(os.environ, NVCC="echo", QWEN4_FORK_OWNER="example")
            env.pop("GITHUB_SHA", None)
            env.pop("ARCH", None)
            version = (tree / "VERSION").read_text().strip()
            for args in ([], ["--blackwell"]):
                out = subprocess.check_output(
                    ["bash", "tools/build_iq.sh", *args], cwd=tree, env=env, text=True)
                self.assertIn(f'-DQWEN4_BUILD_VERSION="example-{version}-source"', out)
                self.assertNotIn("TARNIK_RUST_HOST", out)
                self.assertIn("-gencode=arch=compute_120a,code=sm_120a" if args else "-arch=sm_86", out)
            for cc in ("120f", "121a"):
                override = dict(env, ARCH=f"sm_{cc}")
                out = subprocess.check_output(["bash", "tools/build_iq.sh", "--blackwell"],
                                              cwd=tree, env=override, text=True)
                self.assertIn(f"-gencode=arch=compute_{cc},code=sm_{cc}", out)
                self.assertNotIn(f"-arch=sm_{cc}", out)
                iq = subprocess.check_output(["bash", "tools/build_iq.sh"],
                                             cwd=tree, env=override, text=True)
                self.assertIn(f"-arch=sm_{cc}", iq)
            cargo = tree / "cargo"
            cargo.write_text('#!/bin/sh\necho "cargo $*"\n')
            cargo.chmod(0o700)
            env.update(PATH=str(tree) + os.pathsep + env["PATH"], CARGO_TARGET_DIR="custom target")
            for args, name in [([], "qwen4_fast_iq"), (["--blackwell"], "qwen4_fast")]:
                out = subprocess.check_output(["bash", "tools/build_iq.sh", "--rust-host", *args],
                                              cwd=tree, env=env, text=True)
                self.assertIn("cargo build --release --locked", out)
                self.assertIn(f'example-{version}-source-rust-host"', out)
                self.assertIn("-DTARNIK_RUST_HOST", out)
                self.assertIn(f"-o custom target/release/{name} ", out)
                self.assertIn("custom target/release/libtarnik_host.a", out)
            # Tarnik modification: source archives have no verified dirty state.
            revision = "abcd1234" * 5
            out = subprocess.check_output(["bash", "tools/build_iq.sh"], cwd=tree,
                                          env=dict(env, GITHUB_SHA=revision), text=True)
            self.assertIn(f'-DTARNIK_GIT_COMMIT="{revision}"', out)
            self.assertNotIn("TARNIK_GIT_DIRTY", out)
            (tree / "VERSION").write_text("")
            result = subprocess.run(["bash", "tools/build_iq.sh"], cwd=tree, env=env,
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
