"""Linux HTTP integration checks with a scripted, cancellable worker."""
import contextlib
import json
import os
import select
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_server_parity import CHAT, chat, decode, write_tokenizer


def fixture(path):
    assert "QWEN4_API_KEY" not in os.environ
    cancel = int(os.environ["QWEN4_CANCEL_FD"])
    with open(path, "a", buffering=1) as trace:
        print(os.getpid(), file=trace)
        if "--verbose" in sys.argv:
            sys.stderr.buffer.write(b"\xff" * 131072 + b"engine ready\n")
        if "--loading" in sys.argv:
            time.sleep(2)  # Model initialization has not reached the stdin loop.
            return
        print("CAPS cancel_id")
        print("READY")
        for line in sys.stdin:
            if line == "QUIT\n":
                print("quit", file=trace)
                if "--verbose" in sys.argv:
                    print("engine stopped", file=sys.stderr, end="")
                break
            _, rid, _, _, limit, _, ids = line.split()
            prompt = decode(map(int, ids.split(",")))
            print(prompt, file=trace)
            if prompt == "stuck":
                sys.stdin.read()
                return
            if prompt == "wait":
                assert select.select([cancel], [], [], 6)[0]
                assert rid.encode() in os.read(cancel, 4096).splitlines()
                print("CANCELLED", rid)
            elif prompt == "slow":
                burst = "T " + ",".join(["120"] * 128)
                for start in range(0, int(limit), 128):
                    if select.select([cancel], [], [], 0)[0] and rid.encode() in os.read(cancel, 4096).splitlines():
                        print("cancelled", start, file=trace)
                        print("CANCELLED", rid)
                        break
                    print(burst)
                    if start % 4096 == 0:
                        print("sent", start, file=trace)
                else:
                    print("overrun", file=trace)
                    print("DONE", limit, 1, 1, 1)
            else:
                print("T 111,107,248046")
                print("DONE 3 100 10 1")


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux cancellation descriptors")
class Lifecycle(unittest.TestCase):
    def launch(self, *, loading=False, flags=(), verbose=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        write_tokenizer(root)
        opener = root / "xdg-open"
        opener.write_text('#!/bin/sh\ntest -z "$QWEN4_API_KEY" && echo "$@" >> "$OPENED"\n')
        opener.chmod(0o700)
        self.trace = root / "trace"
        self.trace.touch()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--fixture", str(self.trace),
               "--max-seq", "1048576"]
        if loading:
            cmd.append("--loading")
        if verbose:
            cmd.append("--verbose")
        self.proc = subprocess.Popen(
            [os.environ["TARNIK_TEST_SERVER"], "--port", str(self.port), "--tokenizer", str(root),
             "--engine-cmd", shlex.join(cmd), *flags], stderr=subprocess.PIPE if verbose else None,
            stdin=subprocess.PIPE if "--shutdown-on-stdin-close" in flags else None,
            env={**{k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")},
                 "PATH": str(root), "DISPLAY": ":99", "OPENED": str(root / "opened"),
                 "QWEN4_API_KEY": "offline-fixture", "QWEN4_ENGINE_READ_TIMEOUT": "8"})
        self.addCleanup(self.stop)
        if verbose:
            self.proc.stderr.close()  # The parent log reader has gone away.
        self.wait_for(lambda: self.lines())
        self.worker = Path("/proc") / self.lines()[0]
        if not loading:
            self.wait_for(lambda: self.status()["active_requests"] == 0)

    def lines(self):
        return self.trace.read_text().splitlines()

    def wait_for(self, check):
        until = time.monotonic() + 5
        while time.monotonic() < until and self.proc.poll() is None:
            try:
                if check():
                    return
            except ConnectionRefusedError:
                pass
            time.sleep(0.01)
        self.fail(self.lines()[-8:])

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise

    def request(self, prompt, **kwargs):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=4)
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        self.addCleanup(conn.close)
        conn.request("POST", CHAT, json.dumps(chat(prompt, **kwargs)), {"Content-Type": "application/json"})
        return conn

    def status(self):
        with contextlib.closing(HTTPConnection("127.0.0.1", self.port, timeout=2)) as conn:
            conn.request("GET", "/v1/telemetry")
            return json.loads(conn.getresponse().read())

    def recovered(self):
        reply = json.loads(self.request("hi").getresponse().read())
        self.assertEqual(reply["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.status()["active_requests"], 0)
        self.assertEqual(self.lines()[-1], "hi")
        self.assertTrue(self.worker.is_dir())
        self.assertEqual(sum(s.isdecimal() for s in self.lines()), 1)

    def test_desktop_pipe_closure_reaps_owned_worker(self):
        self.launch(flags=("--shutdown-on-stdin-close",))
        self.recovered()
        self.proc.stdin.close()
        self.assertEqual(self.proc.wait(timeout=6), 0)
        self.assertFalse(self.worker.exists())
        self.assertEqual(self.lines()[-1], "quit")

    def test_open_uses_bound_address_once_without_credentials(self):
        self.launch(flags=("--open",))
        opened = self.trace.with_name("opened")
        self.wait_for(lambda: opened.exists() and opened.read_text())
        self.recovered()
        self.assertEqual(opened.read_text().splitlines(), [f"http://127.0.0.1:{self.port}"])

    def test_log_mirror_survives_a_closed_reader_and_drains_through_quit(self):
        with tempfile.TemporaryDirectory() as temp:
            logfile = Path(temp) / "serve log"
            logfile.write_bytes(b"prior\n")
            self.launch(flags=("--log-file", str(logfile)), verbose=True)
            self.recovered()
            self.stop()
            self.assertEqual(self.proc.returncode, 0)
            content = logfile.read_bytes()
            self.assertTrue(content.startswith(b"prior\n"))
            self.assertEqual(content.count(b"\xff"), 131072)
            self.assertIn(b"[serve] Tarnik AI Inference Engine listening", content)
            self.assertIn(b"engine ready", content)
            self.assertTrue(content.endswith(b"engine stopped"))
            self.assertNotIn(b"offline-fixture", content)
            # Tarnik logs the resolved worker arguments only in the startup configuration.
            lines = content.splitlines()
            config = json.loads(b"\n".join(line.removeprefix(b"[config] ").removesuffix(b" \\")
                                          for line in lines if line.startswith(b"[config] ")))
            self.assertTrue(config["api_key_set"])
            self.assertNotIn("api_key", config)
            self.assertIn("--fixture", config["launch_argv"])
            self.assertFalse(any(b"--fixture" in line for line in lines if not line.startswith(b"[config] ")))

    def test_client_never_reads_stream(self):
        self.launch()
        conn = self.request("slow", stream=True, max_tokens=524288)
        self.wait_for(lambda: "sent 4096" in self.lines())
        time.sleep(0.3)
        self.assertEqual(self.status()["active_requests"], 1)
        conn.close()
        self.wait_for(lambda: any(s.startswith("cancelled ") for s in self.lines()))
        self.assertNotIn("overrun", self.lines())
        self.recovered()

    def test_disconnect_while_queued(self):
        self.launch()
        waiting = self.request("wait")
        self.wait_for(lambda: "wait" in self.lines())
        queued = self.request("never")
        self.wait_for(lambda: self.status()["active_requests"] == 2)
        queued.close()
        self.wait_for(lambda: self.status()["active_requests"] == 1)
        waiting.close()
        self.recovered()
        self.assertNotIn("never", self.lines())

    def test_shutdown_before_worker_ready(self):
        self.launch(loading=True)
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertFalse(self.worker.exists())

    def test_shutdown_reaps_active_worker(self):
        self.launch()
        self.request("wait", stream=True)
        self.wait_for(lambda: "wait" in self.lines())
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertEqual(self.lines()[-1], "quit")
        self.assertFalse(self.worker.exists())

    def test_shutdown_while_worker_ignores_cancel(self):
        self.launch()
        self.request("stuck", stream=True)
        self.wait_for(lambda: "stuck" in self.lines())
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertFalse(self.worker.exists())

    def test_shutdown_while_stream_is_blocked(self):
        self.launch()
        self.request("slow", stream=True, max_tokens=524288)
        self.wait_for(lambda: "sent 4096" in self.lines())
        time.sleep(0.3)
        self.stop()
        self.assertEqual(self.proc.returncode, 0)
        self.assertFalse(self.worker.exists())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fixture"]:
        fixture(sys.argv[2])
    else:
        unittest.main()
