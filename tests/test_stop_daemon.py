# Tarnik modifications: verify Windows process probes and Linux foreground server identity.
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools import scaffold


class WindowsProbeTests(unittest.TestCase):
    def test_waits_without_signalling_and_releases_handle(self):
        win = Mock(SYNCHRONIZE=0x100000, WAIT_TIMEOUT=258, WAIT_OBJECT_0=0)
        with patch.dict(sys.modules, _winapi=win), patch.object(scaffold, "os") as windows:
            windows.name = "nt"
            for result, alive in ((win.WAIT_TIMEOUT, True), (win.WAIT_OBJECT_0, False)):
                win.reset_mock()
                win.WaitForSingleObject.return_value = result
                self.assertIs(scaffold._is_pid_alive(123), alive)
                win.OpenProcess.assert_called_once_with(win.SYNCHRONIZE, False, 123)
                handle = win.OpenProcess.return_value
                win.WaitForSingleObject.assert_called_once_with(handle, 0)
                win.CloseHandle.assert_called_once_with(handle)
            windows.kill.assert_not_called()

    def test_unavailable_health_clears_only_confirmed_missing_process(self):
        win = Mock()
        with patch.dict(sys.modules, _winapi=win), patch.object(scaffold, "os") as windows, \
             patch.object(scaffold, "SERVER_FILE") as record, patch.object(scaffold, "_load_json", return_value={"pid": 123}), \
             patch.object(scaffold, "probe_qwen4_health", return_value=("free", {})), patch.object(scaffold.subprocess, "run") as run:
            windows.name = "nt"
            for code in (5, 87):
                error = OSError()
                error.winerror = code
                win.OpenProcess.side_effect = error
                self.assertEqual(scaffold.stop_daemon(), code == 87)
                self.assertEqual(record.unlink.called, code == 87)
            windows.kill.assert_not_called()
            run.assert_not_called()


@unittest.skipUnless(hasattr(os, "killpg"), "Unix killpg required")
class StopDaemonTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.server_file = Path(self._tmpdir.name) / "server.json"
        patcher = patch.object(scaffold, "SERVER_FILE", self.server_file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_server(self, data):
        self.server_file.write_text(json.dumps(data), encoding="utf-8")

    def run_stop_with_mocks(self, health, alive=True, getpgid=None, killpg_side_effect=None):
        self._write_server(self._server_data)
        out = io.StringIO()
        ctxs = [
            patch.object(scaffold, "probe_qwen4_health", return_value=health),
            patch.object(scaffold.os, "killpg", side_effect=killpg_side_effect) if killpg_side_effect else patch.object(scaffold.os, "killpg"),
            patch.object(scaffold.time, "sleep", lambda *_: None),
            patch.object(scaffold, "_is_pid_alive", side_effect=alive) if isinstance(alive, (list, tuple)) or callable(alive) else patch.object(scaffold, "_is_pid_alive", return_value=alive),
        ]
        if getpgid is not None:
            ctxs.append(patch.object(scaffold.os, "getpgid", return_value=getpgid))
        mocks = []
        for c in ctxs:
            mocks.append(c.start())
            self.addCleanup(c.stop)
        with contextlib.redirect_stdout(out):
            self.stopped = scaffold.stop_daemon()
        self.killpg_mock = mocks[1]
        return out.getvalue()

    def test_normal_stop_when_identity_pid_and_pgroup_match(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(
            ("qwen4_fast", {"pid": 1234}), alive=[True, False, False, False], getpgid=1234)
        self.killpg_mock.assert_called_once_with(1234, signal.SIGTERM)
        self.assertFalse(self.server_file.exists())
        self.assertIn("✓ Stopped", out)

    def test_surviving_process_is_not_reported_as_stopped(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("qwen4_fast", {"pid": 1234}), getpgid=1234)
        self.assertFalse(self.stopped)
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    def test_refuses_when_health_unavailable(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("free", {}), alive=True)
        self.killpg_mock.assert_not_called()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    def test_refuses_on_health_pid_mismatch_pid_reuse(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("qwen4_fast", {"pid": 9999}), alive=True, getpgid=1234)
        self.killpg_mock.assert_not_called()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    def test_refuses_health_only_pid_without_recorded_pid(self):
        self._server_data = {"port": 18080}
        out = self.run_stop_with_mocks(("qwen4_fast", {"pid": 5555}), alive=True, getpgid=5555)
        self.killpg_mock.assert_not_called()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    listener = ("import socket, signal\n"
                "with socket.create_server(('127.0.0.1', 0)) as sock:\n"
                "    print(sock.getsockname()[1], flush=True)\n"
                "    signal.pause()\n")

    @unittest.skipUnless(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
                         "Linux pidfd required")
    def test_stop_manual_server_in_shared_process_group(self):
        root = self.server_file.parent / "tools"
        root.mkdir()
        (root / "scaffold.py").write_bytes(Path(scaffold.__file__).read_bytes())
        (root / "serve.py").write_text(self.listener, encoding="utf-8")
        for args in (["./serve.py"], ["-u", "./serve.py"], ["./scaffold.py", "serve"]):
            with self.subTest(args=args):
                self._check_manual_stop(root, args)

    @unittest.skipUnless(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
                         "Linux pidfd required")
    def test_manual_rust_stop_requires_this_installations_executable(self):
        root = self.server_file.parent / "tools"
        root.mkdir()
        binary = scaffold._rust_server(root.parent)
        binary.parent.mkdir(parents=True)
        # A real executable gives /proc/<pid>/exe a distinct path without a Rust build.
        shutil.copy(sys.executable, binary)
        self._check_manual_stop(root, ["-c", self.listener], binary)

    def _check_manual_stop(self, root, args, binary=None):
        with subprocess.Popen([binary or sys.executable, *args], cwd=root,
                              stdout=subprocess.PIPE, text=True) as server:
            try:
                port = int(server.stdout.readline())
                health = ("qwen4_fast", {"pid": server.pid, "server": "rust" if binary else "python"})
                with patch.object(scaffold, "__file__", str(root / "scaffold.py")), \
                     patch.object(scaffold, "probe_qwen4_health", return_value=health), \
                     patch.object(scaffold.os, "killpg") as killpg:
                    if binary:
                        other = root / binary.name
                        shutil.copy(binary, other)
                        with patch.object(scaffold, "_rust_server", return_value=other):
                            self.assertFalse(scaffold.stop_daemon(allow_manual=True, port_override=port))
                    # Even the correct executable must own the port reported by /health.
                    with patch.object(sys, "argv", ["qwen4", "stop", "--port", "1"]):
                        with self.assertRaisesRegex(SystemExit, "1"):
                            scaffold.main()
                    self.assertIsNone(server.poll())
                    with patch.object(sys, "argv", ["qwen4", "stop", "--port", str(port)]):
                        scaffold.main()
                    killpg.assert_not_called()
                self.assertEqual(server.wait(timeout=2), -signal.SIGTERM)
            finally:
                server.terminate()

    def test_explicit_stop_rejects_unrelated_health_pid(self):
        health = ("qwen4_fast", {"pid": os.getpid()})
        with patch.object(scaffold, "probe_qwen4_health", return_value=health), \
             patch.object(sys, "argv", ["qwen4", "stop"]), \
             patch.object(scaffold.os, "killpg") as killpg, \
             patch.object(scaffold.signal, "pidfd_send_signal", create=True) as send:
            with self.assertRaisesRegex(SystemExit, "1"):
                scaffold.main()
            killpg.assert_not_called()
            send.assert_not_called()

    def test_refuses_when_not_process_group_leader(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("qwen4_fast", {"pid": 1234}), alive=True, getpgid=999)
        self.killpg_mock.assert_not_called()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    def test_signal_failure_preserves_state_and_no_success(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(
            ("qwen4_fast", {"pid": 1234}), alive=True, getpgid=1234,
            killpg_side_effect=ProcessLookupError("no such process"))
        self.killpg_mock.assert_called_once()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)
        self.assertIn("Warning", out)

    def test_stale_dead_pid_cleaned_when_health_free(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("free", {}), alive=False)
        self.killpg_mock.assert_not_called()
        self.assertFalse(self.server_file.exists())
        self.assertIn("No running", out)

    def test_refuses_dead_recorded_but_live_health_other_pid(self):
        self._server_data = {"pid": 1234, "port": 18080}
        out = self.run_stop_with_mocks(("qwen4_fast", {"pid": 9999}), alive=False, getpgid=9999)
        self.killpg_mock.assert_not_called()
        self.assertTrue(self.server_file.exists())
        self.assertNotIn("✓ Stopped", out)

    def test_no_recorded_pid_and_no_health_reports_not_running(self):
        self._server_data = {"port": 18080}
        out = self.run_stop_with_mocks(("free", {}), alive=False)
        self.killpg_mock.assert_not_called()
        self.assertIn("No running", out)


if __name__ == "__main__":
    unittest.main()
