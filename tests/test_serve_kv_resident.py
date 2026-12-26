# Tarnik modifications: exercise IQ launch controls and side-effect-free previews.
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import serve

REPO = Path(__file__).resolve().parent.parent

class KvResidentTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        root = Path(self._td.name)
        self.repo = root / "repo"
        self.models = root / "models"
        self.repo.mkdir(parents=True)
        for n in ("qwen4_fast_iq", "qwen4_fast", "qwen4_fast_metal"):
            serve._exe(self.repo / n).write_bytes(b"bin")

    @patch.object(sys, "platform", "linux")
    def build(self, **kw):
        kw.setdefault("track", "iq3_xxs")
        kw.setdefault("kv_mode", "int8")
        with patch.object(serve, "detect_nvidia_gpu", return_value=("RTX 3090", 24576, (8, 6))):
            return serve.build_default_engine_cmd(repo_root=self.repo, models_dir=self.models,
                prec_flag="--fp6", max_seq=65536, expert_profile=None, **kw)

    @patch.object(serve, "detect_apple_silicon", return_value=("test", 24))
    def test_backend_kv_modes(self, _apple):
        for track in ("metal", "iq3_xxs", "ud_iq4_xs", "auto", "nvfp4"):
            for kv in ("bf16", "int4", "int8", "fp8"):
                with self.subTest(track=track, kv=kv):
                    if kv == ("int8" if track == "nvfp4" else "fp8"):
                        with self.assertRaisesRegex(ValueError, "--kv " + kv):
                            self.build(track=track, kv_mode=kv)
                    else:
                        cmd, desc = self.build(track=track, kv_mode=kv)
                        self.assertEqual(cmd[cmd.index("--kv") + 1], kv)
                        self.assertIn("kv=" + kv, desc)

    def test_iq_appends_and_default_unchanged(self):
        cmd, desc = self.build(kv_resident=16384)
        self.assertEqual(cmd[cmd.index("--kv-resident") + 1], "16384")
        self.assertIn("kv_resident=16384", desc)
        cmd, _ = self.build()
        self.assertNotIn("--kv-resident", cmd)
        self.assertNotIn("--kv-stream", cmd)

    def test_explicit_zero_forwarded_for_iq(self):
        for kv_mode in ("int8", "bf16"):
            with self.subTest(kv_mode=kv_mode):
                cmd, _ = self.build(kv_mode=kv_mode, kv_resident=0)
                self.assertEqual(cmd[cmd.index("--kv-resident") + 1], "0")

    def test_iq_launch_options(self):
        cmd, _ = self.build()
        for flag in ("--pf-chunk", "--vram-reserve-mb"):
            self.assertNotIn(flag, cmd)
        for size in (4096, 8192):
            cmd, _ = self.build(pf_chunk=size, vram_reserve_mb=0)
            self.assertEqual(cmd[cmd.index("--pf-chunk") + 1], str(size))
            self.assertEqual(cmd[cmd.index("--vram-reserve-mb") + 1], "0")
        for track in ("metal", "nvfp4"):
            for opts in (dict(pf_chunk=4096), dict(vram_reserve_mb=0)):
                with self.assertRaisesRegex(ValueError, "CUDA IQ"):
                    self.build(track=track, kv_mode="bf16", **opts)

    def test_dry_run_matches_worker_and_does_not_log_or_start(self):
        log = self.repo / "no.log"
        opts = ["serve.py", "--log-file", str(log), "--tokenizer", str(self.repo),
                "--api-key", "secret", "--models-dir", str(self.models), "--track", "iq3_xxs",
                "--pf-chunk", "8192", "--prefix-cache-slots", "3"]
        with patch.object(serve, "__file__", str(self.repo / "tools" / "serve.py")), \
                patch.object(sys, "platform", "linux"), patch.object(serve, "detect_nvidia_gpu", return_value=("", 0, (0, 0))), \
                patch.dict(os.environ, QWEN4_VRAM_RESERVE_MB="128"), \
                patch.object(sys, "stdout", io.StringIO()) as out, patch.object(sys, "stderr", io.StringIO()) as err, \
                patch.object(serve.ThreadingHTTPServer, "__init__", return_value=None) as http, \
                patch.object(serve.ThreadingHTTPServer, "server_close"), patch.object(serve, "EngineWorker") as worker, \
                patch.object(serve, "load_qwen4_tokenizer") as tok:
            serve._exe(self.repo / "qwen4_fast_iq").write_bytes(b"GEN_S --prefix-cache-slots")
            with patch.object(sys, "argv", opts + ["--dry-run", "--json"]):
                serve.main()
            http.assert_not_called()
            tok.assert_not_called()
            worker.assert_not_called()
            self.assertFalse(log.exists())
            self.assertNotIn("secret", out.getvalue() + err.getvalue())
            cmd = json.loads(out.getvalue())["argv"]
            self.assertIn("--allow-sampling", cmd)
            for flag, value in (("--prefix-cache-slots", "3"), ("--vram-reserve-mb", "128"), ("--pf-chunk", "8192")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            worker.side_effect = RuntimeError("stop")
            with patch.object(sys, "argv", opts), self.assertRaisesRegex(RuntimeError, "stop"):
                serve.main()
            self.assertEqual(worker.call_args.args[0], cmd)

    def test_dry_run_does_not_disclose_custom_worker(self):
        with patch.dict(os.environ, QWEN4_VRAM_RESERVE_MB=" "):
            r = self.run_cli("--dry-run", "--json", "--engine-cmd", "private-bin --token private-key",
                             "--tokenizer", str(self.repo))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("private-", r.stderr + r.stdout)
        self.assertIsNone(json.loads(r.stdout)["argv"])

    def test_cli_invalid_options(self):
        for args in (("--pf-chunk", "123"), ("--vram-reserve-mb", "-1"), ("--vram-reserve-mb", "2147483648"),
                     ("--engine-cmd", "custom", "--pf-chunk", "4096"),
                     ("--engine-cmd", "custom", "--vram-reserve-mb", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args).returncode, 2)
        with patch.dict(os.environ, QWEN4_VRAM_RESERVE_MB="1.0"):
            self.assertEqual(self.run_cli("--dry-run").returncode, 2)

    def test_cli_preserves_omitted_and_zero(self):
        base = ["serve.py", "--no-log-file", "--api-key", "test", "--models-dir", str(self.models),
                "--tokenizer", str(self.repo)]
        for args, expected in (([], None), (["--kv-resident", "0"], 0)):
            with self.subTest(args=args), patch.object(sys, "argv", base + args), \
                    patch.object(serve, "build_default_engine_cmd", side_effect=RuntimeError("stop")) as build:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    serve.main()
                self.assertEqual(build.call_args.kwargs["kv_resident"], expected)

    def test_builder_rejects_non_iq_and_non_int8(self):
        for kw in ({"track": "nvfp4"}, {"track": "metal"}, {"kv_mode": "bf16"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.build(kv_resident=16384, **kw)

    def run_cli(self, *args):
        with tempfile.TemporaryDirectory() as td:
            return subprocess.run([sys.executable, "-B", str(REPO / "tools/serve.py"),
                "--models-dir", td, "--tokenizer", str(Path(td) / "tok"), "--api-key", "test", *args],
                cwd=REPO, capture_output=True, text=True, timeout=60)

    def test_legacy_kv_stream_flags_rejected_even_zero(self):
        for args in (("--kv-stream",), ("--kv-stream-slots", "0"), ("--kv-stream-slots=0",), ("--kv-stream-slots", "8192")):
            with self.subTest(args=args):
                r = self.run_cli(*args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("--kv-resident N", r.stderr)

    def test_kv_resident_with_engine_cmd_rejected(self):
        for n in ("0", "16384"):
            r = self.run_cli("--kv-resident", n, "--engine-cmd", "./qwen4_fast_iq --serve-stdin")
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("inside --engine-cmd", r.stderr)

    def test_engine_cmd_kv_stream_known_iq_only(self):
        args = ["serve.py", "--no-log-file", "--api-key", "test", "--models-dir", str(self.models),
                "--tokenizer", str(self.repo), "--engine-cmd"]
        with patch.object(serve.ThreadingHTTPServer, "__init__", side_effect=RuntimeError("reached bind")), \
                patch.object(sys, "stderr", io.StringIO()) as err:
            with patch.object(sys, "argv", args + ["./qwen4_fast_iq --kv-stream --serve-stdin"]):
                with self.assertRaises(SystemExit) as caught:
                    serve.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--kv-resident N", err.getvalue())
            with patch.object(sys, "argv", args + ["./other_engine --kv-stream --serve-stdin"]):
                with self.assertRaisesRegex(RuntimeError, "reached bind"):
                    serve.main()

    def test_help_suppresses_legacy_flags(self):
        r = self.run_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("kv-stream", r.stdout)
        self.assertIn("default 65536 for INT8 windows >=65536, otherwise 0", " ".join(r.stdout.split()))
        self.assertIn("0 disables", r.stdout)

if __name__ == "__main__":
    unittest.main()
