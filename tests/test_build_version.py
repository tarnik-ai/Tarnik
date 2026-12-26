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
            version = (tree / "VERSION").read_text().strip()
            for args in ([], ["--blackwell"]):
                out = subprocess.check_output(
                    ["bash", "tools/build_iq.sh", *args], cwd=tree, env=env, text=True)
                self.assertIn(f'-DQWEN4_BUILD_VERSION="example-{version}-source"', out)
            (tree / "VERSION").write_text("")
            result = subprocess.run(["bash", "tools/build_iq.sh"], cwd=tree, env=env,
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
