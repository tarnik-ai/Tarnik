# Tarnik modification: use the Unsloth F16 projector filename.
"""Exercise sample launchers with an isolated model directory and no engine."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


class LaunchPathsTest(unittest.TestCase):
    def test_model_overrides(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "test models"
            projector = models / "iq3_xxs" / "mmproj-F16-Unsloth.gguf"
            projector.parent.mkdir(parents=True)
            env = dict(HOME=tmp, PATH=os.environ["PATH"], QWEN4_PYTHON="echo",
                       QWEN4_MODELS_DIR=str(models), QWEN4_GGUF_DIR=tmp)
            for pattern in ("*-iq4nl-ram.sh", "*-q80-direct-kv64k.sh", "*-bf16-direct*.sh"):
                for script in root.glob("run-" + pattern):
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
