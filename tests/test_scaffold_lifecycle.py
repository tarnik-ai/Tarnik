# Tarnik modifications: check Python and Rust serving, Windows JSON, consoles and shim paths.
"""Verify launcher state and ownership with mocked daemon I/O."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import scaffold


class ForegroundTests(unittest.TestCase):
    def test_unmarked_rust_health_is_not_treated_as_legacy_python(self):
        for header, expected in (("BaseHTTP/0.6 Python/3.12", "python"), ("", "unknown")):
            with self.subTest(header=header), patch.object(scaffold.urllib.request, "urlopen") as request:
                response = request.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = b'{"service":"qwen4_fast","pid":42}'
                response.headers = {"Server": header}
                _, data = scaffold.probe_qwen4_health("127.0.0.1", 8080)
                self.assertEqual(data.get("server", "python"), expected)

    def test_serve_delegates_help_and_errors_to_the_server(self):
        tools = Path(scaffold.__file__).parent
        for args, code in ((["--help"], 0), (["--port", "bad value"], 2), (["--dry-run", "--rust"], 2)):
            with self.subTest(args=args):
                direct = subprocess.run([sys.executable, tools / "serve.py", *args], capture_output=True, timeout=15)
                cli = subprocess.run([sys.executable, tools / "scaffold.py", "serve", "--python", *args], capture_output=True, timeout=15)
                self.assertEqual(cli.returncode, code, cli.stderr)
                self.assertEqual(cli.stdout, direct.stdout)
                self.assertEqual(cli.stderr, direct.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux source build")
    def test_sm86_default_requires_matching_build_and_allows_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = scaffold._rust_server(root)
            server.parent.mkdir(parents=True)
            server.touch(mode=0o700)
            (root / "VERSION").write_text("1.0.0")
            stamp = server.with_name(".tarnik-sm86")
            stamp.write_text("0.9.0")
            self.assertFalse(scaffold._sm86_default(root, "auto"))
            stamp.write_text("1.0.0")
            with self.assertRaisesRegex(scaffold.ConfigError, "qwen4_fast_iq"):
                scaffold._sm86_default(root, "auto")
            server.with_name("qwen4_fast_iq").touch(mode=0o700)
            self.assertFalse(scaffold._sm86_default(root, "nvfp4"))
            for flags, program in (([], str(server)), (["--python"], sys.executable)):
                with patch.object(scaffold, "__file__", str(root / "tools/scaffold.py")), \
                        patch.object(sys, "argv", ["qwen4", "serve", *flags, "--track=iq3_xxs"]), \
                        patch.object(os, "execv", side_effect=SystemExit) as start, self.assertRaises(SystemExit):
                    scaffold.main()
                self.assertEqual(start.call_args.args[0], program)
                if not flags:
                    self.assertNotIn("--engine-dir", start.call_args.args[1])

    def test_rust_serve_execs_local_release_and_preserves_arguments(self):
        root = Path(scaffold.__file__).resolve().parents[1]
        server = str(root / "rust" / "target" / "release" / "tarnik-server")
        flags = ["--engine-cmd", 'worker "my path" --engine-dir ignored', "--dry-run", "--json"]
        for override in ([], ["--engine-dir", "my engines"], ["--engine-dir=my engines"]):
            argv = ["qwen4", "serve", "--rust", *flags, *override]
            with self.subTest(override=override), patch.object(sys, "argv", argv), \
                    patch.object(scaffold, "os") as system, patch.object(scaffold, "_sm86_default", return_value=False):
                system.name = "posix"
                system.execv.side_effect = SystemExit(0)
                with self.assertRaises(SystemExit):
                    scaffold.main()
                default = [] if override else ["--engine-dir", str(root)]
                system.execv.assert_called_once_with(server, [server, *default, *flags, *override])

    def test_rust_serve_start_error_explains_build_and_rollback(self):
        with patch.object(sys, "argv", ["qwen4", "serve", "--rust", "--api-key", "private"]), \
                patch.object(scaffold, "os") as system:
            system.name = "posix"
            system.execv.side_effect = PermissionError("not executable")
            with self.assertRaises(scaffold.ConfigError) as err:
                scaffold.main()
            message = str(err.exception)
            for detail in ("not executable", "cargo build --manifest-path rust/Cargo.toml",
                           "tarnik-server", "--python"):
                self.assertIn(detail, message)
            self.assertNotIn("private", message)

    def test_windows_rust_serve_waits_for_shared_console_shutdown(self):
        root = Path(scaffold.__file__).resolve().parents[1]
        server = str(root / "rust" / "target" / "release" / "tarnik-server.exe")
        with patch.object(sys, "argv", ["qwen4", "serve", "--rust", "--port", "18080"]), \
                patch.object(scaffold, "os") as system, patch.object(subprocess, "Popen") as spawn, \
                patch.object(scaffold, "_sm86_default", return_value=False):
            system.name = "nt"
            spawn.return_value.wait.side_effect = [KeyboardInterrupt, 17]
            with self.assertRaises(SystemExit) as exit:
                scaffold.main()
            spawn.assert_called_once_with([server, "--engine-dir", str(root), "--port", "18080"])
            self.assertEqual(exit.exception.code, 17)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.state = self.root / "state.json"
        self.server = self.root / "server.json"
        self.health = {"service": "qwen4_fast", "pid": 42, "track": "nvfp4",
                       "models_dir": str(self.models), "precision": "fp6",
                       "host": "127.0.0.1", "max_seq": 262144}
        self.mock(patch.multiple(scaffold, STATE_DIR=self.root, STATE_FILE=self.state,
                                 SERVER_FILE=self.server, SERVER_LOG=self.root / "server.log"))
        self.mock(patch.object(Path, "home", return_value=self.root))
        self.probe = self.mock(patch.object(scaffold, "probe_qwen4_health"))
        self.spawn = self.mock(patch.object(scaffold.subprocess, "Popen"))
        self.proc = self.spawn.return_value
        self.proc.pid = 42
        self.proc.poll.return_value = None
        self.mock(patch.object(scaffold.time, "sleep"))

    def mock(self, patcher):
        obj = patcher.start()
        self.addCleanup(patcher.stop)
        return obj

    def start(self, **kwargs):
        args = dict(serve_script=self.root / "serve.py", models_dir=str(self.models),
                    track="nvfp4", prec_flag="--fp6", host="127.0.0.1", port=8080, api_key="")
        args.update(kwargs)
        return scaffold.start_or_reuse_daemon(**args)

    def run_main(self, *args):
        choices = {"harness": "api", "project": str(self.root / "project"), "phone": False}
        with patch.object(sys, "argv", ["qwen4", *args]), \
             patch.object(scaffold, "collect_choices_interactive", return_value=choices):
            scaffold.main()

    def test_powershell_choices_with_bom_are_applied(self):
        choices = self.root / "choices.json"
        choices.write_text('{"harness":"api","project":"from powershell"}', encoding="utf-8-sig")
        with patch.object(scaffold, "resolve_project_dir", return_value=self.root) as resolve, \
             patch.object(scaffold, "scaffold_project_files", return_value=[]):
            self.run_main("--apply-choices", str(choices), "--dry-run")
        self.assertEqual(resolve.call_args.args[0], "from powershell")

    def test_status_on_legacy_console(self):
        self.probe.return_value = ("qwen4_fast", self.health)
        with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as console, \
             contextlib.redirect_stdout(console), patch.object(scaffold, "probe_qwen4_telemetry", return_value={}):
            self.run_main("--status")
            console.flush()
            self.assertIn(b"daemon is RUNNING", console.buffer.getvalue())

    def test_stop_hint_points_to_installed_shim_even_when_another_command_shadows_it(self):
        home = self.root / "home with spaces"
        self.mock(patch.object(Path, "home", return_value=home))
        self.mock(patch.object(scaffold, "STATE_DIR", home / ".qwen4_fast"))
        shim = scaffold.install_qwen4_cli_shim(self.root, sys.executable)
        quoted = f'cmd /c "{shim}"' if os.name == "nt" else f"'{shim}'"
        for found, hint in ((None, quoted), (str(self.root / "other"), quoted), (str(shim), "qwen4")):
            with self.subTest(found=found), patch.object(scaffold.shutil, "which", return_value=found), \
                 patch.object(scaffold, "scaffold_project_files", return_value=[]), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                scaffold.launch_harness_session("api", self.root, 8080, self.health, False, "")
                self.assertIn(f"{hint} stop", output.getvalue())

    def test_warm_limits_warn_without_restart(self):
        self.probe.return_value = ("qwen4_fast", self.health)
        with contextlib.redirect_stderr(io.StringIO()) as warning:
            self.assertFalse(self.start(max_seq=8192, kv="fp8")[2])
        self.assertIn("max_seq=262144", warning.getvalue())
        self.assertIn("kv=unknown", warning.getvalue())
        self.spawn.assert_not_called()

    def test_reuses_only_matching_health(self):
        self.probe.return_value = ("qwen4_fast", self.health)
        self.assertEqual(self.start(models_dir=str(self.models / ".." / "models")), (8080, self.health, False))
        self.assertEqual(self.start(track="auto"), (8080, self.health, False))
        for update in ({"track": "iq3_xxs"}, {"models_dir": None}, {"models_dir": str(self.root)},
                       {"precision": "fp4"}, {"precision": None}, {"host": "0.0.0.0"}, {"pid": None}):
            with self.subTest(update=update):
                self.probe.return_value = ("qwen4_fast", {**self.health, **update})
                with self.assertRaisesRegex(SystemExit, "different or unknown"):
                    self.start()
        self.probe.return_value = ("qwen4_fast", {"pid": 42, "track": "nvfp4"})
        with self.assertRaisesRegex(SystemExit, "models_dir"):
            self.start()
        self.spawn.assert_not_called()
        self.assertFalse(self.server.exists())

    def test_daemon_reuse_requires_the_requested_server(self):
        rust = self.root / "tarnik-server"
        for requested, live in ((rust, self.health), (None, {**self.health, "server": "rust"})):
            self.probe.return_value = ("qwen4_fast", live)
            with self.assertRaisesRegex(SystemExit, "server implementation"):
                self.start(rust_server=requested)
        self.probe.return_value = ("qwen4_fast", {**self.health, "server": "rust"})
        self.assertFalse(self.start(rust_server=rust)[2])
        self.spawn.assert_not_called()
        self.assertFalse(self.server.exists())

    def test_rust_api_daemon_uses_the_release_and_existing_process_record(self):
        root = Path(scaffold.__file__).resolve().parents[1]
        server = self.root / "tarnik-server"
        server.touch(mode=0o700)
        self.probe.side_effect = [("free", {}), ("qwen4_fast", {**self.health, "server": "rust"})]
        with patch.object(scaffold, "_rust_server", return_value=server), \
             patch.object(scaffold, "install_qwen4_cli_shim"), patch.object(scaffold, "launch_harness_session"):
            self.run_main("api", "--rust", "--host", "localhost", "--models-dir", str(self.models), "--track", "nvfp4")
        self.assertEqual(self.spawn.call_args.args[0], [str(server), "--engine-dir", str(root),
                         "--models-dir", str(self.models), "--track", "nvfp4", "--host", "127.0.0.1",
                         "--port", "8080", "--fp6"])
        self.assertEqual(json.loads(self.server.read_text())["pid"], self.proc.pid)
        self.assertNotIn("rust", json.loads(self.state.read_text()))

    def test_sm86_daemon_selects_the_paired_worker_without_nvfp4_flags(self):
        health = {**self.health, "server": "rust", "track": "iq3_xxs", "precision": None}
        self.probe.side_effect = [("free", {}), ("qwen4_fast", health)]
        server = self.root / "tarnik-server"
        with patch.object(scaffold, "_sm86_default", return_value=True), \
             patch.object(scaffold, "_rust_server", return_value=server), \
             patch.object(scaffold, "install_qwen4_cli_shim"), patch.object(scaffold, "launch_harness_session"):
            self.run_main("api", "--models-dir", str(self.models), "--track", "iq3_xxs")
        cmd = self.spawn.call_args.args[0]
        self.assertEqual(cmd[:3], [str(server), "--engine-dir", str(server.parent)])
        self.assertNotIn("--fp6", cmd)

    def test_unbuilt_rust_does_not_start_setup_or_fall_back(self):
        with patch.object(sys, "argv", ["qwen4", "opencode", "--rust"]), \
             patch.object(scaffold, "_rust_server", return_value=self.root / "missing"), \
             patch.object(scaffold, "collect_choices_interactive") as choices, \
             self.assertRaisesRegex(scaffold.ConfigError, "cargo build"):
            scaffold.main()
        choices.assert_not_called()
        self.spawn.assert_not_called()
        self.assertFalse(self.server.exists() or self.state.exists())

    def test_iq_precision_irrelevant_and_lan_key_must_match(self):
        health = {**self.health, "track": "iq3_xxs", "precision": None, "host": "0.0.0.0"}
        self.probe.return_value = ("qwen4_fast", health)
        with self.assertRaisesRegex(SystemExit, "API key"):
            self.start(track="iq3_xxs", host="0.0.0.0", api_key="test-token")
        health["api_key_valid"] = True
        self.assertEqual(self.start(track="iq3_xxs", prec_flag="--fp4", host="0.0.0.0",
                                    api_key="test-token"), (8080, health, False))
        self.spawn.assert_not_called()

    def test_boot_records_only_child_that_owns_health(self):
        self.probe.side_effect = [("other", {}), ("free", {}), ("qwen4_fast", self.health)]
        port, _, started = self.start(max_seq=262144, kv="fp8")
        self.assertTrue(started)
        self.assertEqual(self.spawn.call_args.args[0][-4:], ["--max-seq", "262144", "--kv", "fp8"])
        self.assertEqual(port, 8081)
        record = json.loads(self.server.read_text())
        self.assertEqual(record["pid"], self.proc.pid)
        self.assertEqual(record["port"], 8081)
        self.assertEqual(record["models_dir"], str(self.models))
        self.assertEqual(record["track"], "nvfp4")
        self.assertEqual(record["precision"], "fp6")
        self.proc.wait.assert_not_called()

    @unittest.skipUnless(os.name != "nt", "Unix process group")
    def test_incompatible_health_during_boot_cleans_only_spawned_child(self):
        self.probe.side_effect = [("free", {}), ("qwen4_fast", {**self.health, "pid": 999})]
        with patch.object(scaffold.os, "killpg") as kill, self.assertRaisesRegex(SystemExit, "pid"):
            self.start()
        kill.assert_called_once_with(42, signal.SIGTERM)
        self.proc.wait.assert_called_once_with(timeout=10)
        self.assertFalse(self.server.exists())

    @unittest.skipUnless(os.name != "nt", "Unix process group")
    def test_timeout_cleans_owned_process_and_keeps_previous_record(self):
        self.server.write_text('{"pid":999}')
        self.probe.return_value = ("free", {})
        self.proc.wait.side_effect = [subprocess.TimeoutExpired("serve", 10), 0]
        with patch.object(scaffold.time, "monotonic", side_effect=[0, 241]), \
             patch.object(scaffold.os, "killpg") as kill, self.assertRaisesRegex(SystemExit, "Timed out"):
            self.start()
        self.assertEqual([call.args for call in kill.call_args_list], [(42, signal.SIGTERM), (42, signal.SIGKILL)])
        self.assertEqual(self.server.read_text(), '{"pid":999}')

    @unittest.skipUnless(os.name != "nt", "Unix process group")
    def test_cleanup_failure_records_owned_pid_without_overwriting_previous(self):
        self.server.write_text('{"pid":999}')
        self.probe.return_value = ("free", {})
        with patch.object(scaffold.time, "monotonic", side_effect=[0, 241]), \
             patch.object(scaffold.os, "killpg", side_effect=PermissionError("mock")), \
             self.assertRaisesRegex(SystemExit, "Timed out"):
            self.start()
        record = json.loads((self.root / "server-starting-42.json").read_text())
        self.assertEqual(record["pid"], 42)
        self.assertEqual(record["status"], "startup_failed")
        self.assertEqual(self.server.read_text(), '{"pid":999}')

    @unittest.skipUnless(os.name != "nt", "Unix process group")
    def test_interrupted_start_cleans_only_spawned_process(self):
        self.probe.side_effect = [("free", {}), KeyboardInterrupt]
        with patch.object(scaffold.os, "killpg") as kill, self.assertRaises(KeyboardInterrupt):
            self.start()
        kill.assert_called_once_with(42, signal.SIGTERM)
        self.assertFalse(self.server.exists())

    def test_windows_cleanup_uses_owned_pid(self):
        with patch.object(scaffold.os, "name", "nt"), patch.object(scaffold.subprocess, "run") as run:
            scaffold._cleanup_failed_launch(self.proc, {"pid": 42})
        self.assertEqual(run.call_args.args[0], ["taskkill", "/F", "/T", "/PID", "42"])
        self.proc.wait.assert_called_once_with(timeout=10)

    def test_failed_acceptance_does_not_persist_choices_or_install_shim(self):
        self.state.write_text('{"track":"iq3_xxs","custom":true}')
        self.probe.return_value = ("qwen4_fast", self.health)
        with patch.object(scaffold, "install_qwen4_cli_shim") as shim, \
             self.assertRaisesRegex(SystemExit, "track"):
            self.run_main("--models-dir", str(self.models), "--track", "iq3_xxs", "--phone")
        self.assertEqual(self.state.read_text(), '{"track":"iq3_xxs","custom":true}')
        shim.assert_not_called()
        self.spawn.assert_not_called()

    def test_main_persists_accepted_active_port_and_track(self):
        self.state.write_text('{"custom":true}')
        with patch.object(scaffold, "start_or_reuse_daemon", return_value=(8081, self.health, True)), \
             patch.object(scaffold, "install_qwen4_cli_shim"), patch.object(scaffold, "launch_harness_session") as launch:
            self.run_main("--models-dir", str(self.models), "--max-seq", "8192", "--kv", "fp8")
        state = json.loads(self.state.read_text())
        self.assertEqual((state["max_seq"], state["kv"]), (8192, "fp8"))
        self.assertEqual(state["port"], 8081)
        self.assertEqual(state["track"], "nvfp4")
        self.assertTrue(state["custom"])
        self.assertEqual(launch.call_args.kwargs["port"], 8081)

    def test_dry_run_scaffolds_project_without_global_writes(self):
        originals = {"state.json": b'{"keep":true}', ".claude.json": b'{}',
                     ".codex/config.toml": b'# original', ".pi/agent/models.json": b'{}',
                     ".hermes/config.yaml": b'model: old\n', ".local/bin/qwen4": b'custom'}
        for name, content in originals.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for harness in ("opencode", "claude", "codex", "pi", "hermes"):
            with self.subTest(harness=harness):
                project = self.root / harness
                choices = {"harness": harness, "project": str(project), "phone": True}
                with patch.object(sys, "argv", ["qwen4", "--dry-run"]), \
                     patch.object(scaffold, "collect_choices_interactive", return_value=choices) as collect, \
                     patch.object(scaffold.shutil, "which", return_value=None):
                    scaffold.main()
                self.assertFalse(collect.call_args.kwargs["allow_install_now"])
                self.assertTrue((project / "README.md").is_file())
                self.assertTrue((project / "AGENTS.md").is_file())
        self.assertIn("[model_providers.qwen4_fast]", (self.root / "codex/.codex/config.toml").read_text())
        for name, content in originals.items():
            self.assertEqual((self.root / name).read_bytes(), content)
        self.assertFalse(list(self.root.rglob("*.bak*")))
        self.probe.assert_not_called()
        self.spawn.assert_not_called()

    @unittest.skipUnless(os.name != "nt", "Unix symbolic link")
    def test_dry_run_refuses_config_link_outside_project(self):
        config = self.root / ".codex/config.toml"
        config.parent.mkdir()
        config.write_text("# original")
        project = self.root / "project"
        project.mkdir()
        (project / ".codex").symlink_to(config.parent, target_is_directory=True)
        with self.assertRaisesRegex(scaffold.ConfigError, "escapes project"):
            scaffold.write_harness_config(project, "codex", "http://localhost/v1", 65536, project_only=True)
        self.assertEqual(config.read_text(), "# original")
        self.assertFalse(list(config.parent.glob("*.bak*")))

    def test_existing_shim_is_backed_up_before_replacement(self):
        shim = self.root / ("bin/qwen4.cmd" if os.name == "nt" else ".local/bin/qwen4")
        shim.parent.mkdir(parents=True)
        shim.write_bytes(b"custom launcher")
        old_backup = shim.with_name(shim.name + ".bak")
        old_backup.write_bytes(b"previous backup")
        self.assertEqual(scaffold.install_qwen4_cli_shim(self.root, sys.executable), shim)
        self.assertEqual(old_backup.read_bytes(), b"previous backup")
        self.assertEqual(shim.with_name(shim.name + ".bak.1").read_bytes(), b"custom launcher")
        self.assertIn(b"scaffold.py", shim.read_bytes())
        scaffold.install_qwen4_cli_shim(self.root, sys.executable)
        self.assertEqual(len(list(shim.parent.glob(shim.name + ".bak*"))), 2)

    def test_shim_backup_failure_keeps_existing_file(self):
        shim = self.root / ("bin/qwen4.cmd" if os.name == "nt" else ".local/bin/qwen4")
        shim.parent.mkdir(parents=True)
        shim.write_bytes(b"custom launcher")
        with patch.object(scaffold.os, "link", side_effect=PermissionError("mock")), \
             self.assertRaisesRegex(scaffold.ConfigError, "Cannot install CLI shim"):
            scaffold.install_qwen4_cli_shim(self.root, sys.executable)
        self.assertEqual(shim.read_bytes(), b"custom launcher")
