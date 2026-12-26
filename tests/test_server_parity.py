"""Offline HTTP + native-stdin contract for the Python server and its replacement.

    python3 -m unittest tests.test_server_parity
    TARNIK_TEST_SERVER=/path/to/binary python3 -m unittest tests.test_server_parity

The worker returns scripted token records, never model predictions or benchmarks.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import select
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from tools import serve

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
SPECIAL = {
    "<|im_end|>": serve.STOP_TOKEN_IM_END, "<|endoftext|>": serve.STOP_TOKEN_EOS,
    "<think>": serve.TOK_THINK_START, "</think>": serve.TOK_THINK_END,
    serve.TAG_TC_START: serve.TOK_TOOL_CALL_START, serve.TAG_TC_END: serve.TOK_TOOL_CALL_END,
}
TAGS = {value: key for key, value in SPECIAL.items()}
CALL = "<function=demo></function>"


def write_tokenizer(root):
    # One ASCII character per token, plus Qwen's exact special token IDs.
    vocab = {chr(i): i for i in range(128)}
    config = {
        "version": "1.0", "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": {**vocab, **SPECIAL}, "merges": []},
        "added_tokens": [dict(id=i, content=s, normalized=False, special=True,
                              single_word=False, lstrip=False, rstrip=False)
                         for s, i in SPECIAL.items()],
    }
    (root / "tokenizer.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "chat_template.jinja").write_text("{{ messages[-1].content }}", encoding="utf-8")


def decode(ids, **kwargs):
    return "".join(TAGS.get(i, chr(i)) for i in ids)


def reference():
    # Keep the stdlib CPU suite usable without optional tokenizer dependencies.
    try:
        import tokenizers
        import jinja2
    except ImportError:
        from tests.test_serve_validation import FakeTokenizer

        class ASCII(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return self.encode(messages[-1]["content"])

            decode = staticmethod(decode)

        serve.load_qwen4_tokenizer = lambda path: ASCII()
    serve.main()


def worker(trace):
    fd = os.environ.get("QWEN4_CANCEL_FD")
    print("version: parity-worker")
    if fd:
        print("CAPS cancel_id")
    print("READY")
    for line in sys.stdin:
        if line == "QUIT\n":
            break
        if fd:
            tag, request_id, line = line.split(" ", 2)
            assert tag == "REQ" and int(request_id) > 0
        cmd, mode, limit, stops, csv = line.split()
        assert cmd == "GEN" and set(map(int, stops.split(","))) == {serve.STOP_TOKEN_EOS, serve.STOP_TOKEN_IM_END}
        ids = [int(n) for n in csv.split(",")]
        prompt = decode(ids)
        print(json.dumps([os.getpid(), mode, int(limit), prompt]), file=trace, flush=True)
        if prompt == "cancel":
            if not fd or not select.select([int(fd)], [], [], 3)[0]:
                raise AssertionError("No cancellation on QWEN4_CANCEL_FD")
            if os.read(int(fd), 4096) != (request_id + "\n").encode():
                raise AssertionError("Wrong cancellation ID")
            print("CANCELLED", request_id)
            continue
        if prompt == "stall":
            print("T 111", end="", flush=True)  # timeout must include partial lines
            time.sleep(5)
            return
        if prompt == "crash":
            sys.exit(7)
        if prompt == "error":
            print("ERR missing_dflash")
            continue

        reply = [*map(ord, "ok"), serve.STOP_TOKEN_IM_END]
        if prompt == "think":
            reply = [ord("r"), ord("r"), serve.TOK_THINK_END, *reply]
        elif prompt == "tool":
            reply = [serve.TOK_TOOL_CALL_START, *map(ord, CALL),
                     serve.TOK_TOOL_CALL_END, serve.STOP_TOKEN_IM_END]
        elif prompt.startswith("echo"):
            reply = [*map(ord, prompt[4:]), serve.STOP_TOKEN_IM_END]
        reply = reply[:int(limit)]
        for batch in (reply[:1], reply[1:]):
            if batch:
                print("T", ",".join(map(str, batch)))
        print(f"DONE {len(reply)} 100 10 1 reused=0 prefilled={len(ids)}")


def chat(text, **kwargs):
    return {"messages": [{"role": "user", "content": text}], "reasoning_effort": "off", **kwargs}


class ServerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        write_tokenizer(root)
        cls.trace = root / "requests.jsonl"
        cls.trace.touch()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        module = [sys.executable, "-u", "-m", "tests.test_server_parity"]
        native = module + ["--serve-stdin", str(cls.trace)]
        binary = os.environ.get("TARNIK_TEST_SERVER")
        cmd = [binary] if binary else module + ["--reference", "--models-dir", str(root), "--no-log-file"]
        join = subprocess.list2cmdline if os.name == "nt" else shlex.join
        cmd.extend(["--host", "127.0.0.1", "--port", str(cls.port), "--tokenizer", str(root),
                    "--model-id", "parity", "--mode", "nospec", "--engine-cmd", join(native)])
        env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
        env["QWEN4_ENGINE_READ_TIMEOUT"] = "1.5"
        log = root / "server.log"
        with log.open("wb") as out:
            proc = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], env=env,
                                    stdout=out, stderr=subprocess.STDOUT)
        cls.addClassCleanup(cls.stop_server, proc)
        deadline = time.monotonic() + 10
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with closing(HTTPConnection("127.0.0.1", cls.port, timeout=1)) as conn:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.03)
        raise RuntimeError(log.read_text(errors="replace")[-2000:])

    @staticmethod
    def stop_server(proc):
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise

    def request(self, path, body=None, status=200):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read().decode()
            self.assertEqual(response.status, status, data)
            if path == "/metrics":
                return data
            if not (body and body.get("stream")):
                return json.loads(data)
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            events = [line[5:].strip() for line in data.splitlines() if line.startswith("data:")]
            if path == CHAT:
                self.assertEqual(events.pop(), "[DONE]")
            return [json.loads(event) for event in events]

    def commands(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def test_discovery(self):
        self.assertEqual(self.request("/version")["version"], "parity-worker")
        for path in ("/v1/models", "/models"):
            ids = [item["id"] for item in self.request(path)["data"]]
            self.assertEqual(ids, ["parity", serve.LEGACY_MODEL_ID])
        self.assertIn("llamacpp:requests_total ", self.request("/metrics"))

    def test_chat_sync_stream(self):
        result = self.request(CHAT, chat("hello", model=serve.LEGACY_MODEL_ID, max_tokens=10))
        self.assertEqual(result["model"], serve.LEGACY_MODEL_ID)
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        self.assertEqual(result["usage"]["total_tokens"], 8)
        events = self.request(CHAT, chat("hello", stream=True, stream_options={"include_usage": True}))
        choices = [event["choices"][0] for event in events]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "ok")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"], result["usage"])

    def test_responses_sync_stream_and_limit(self):
        for limit, expected, status in [(1, "o", "incomplete"), (12, "ok", "completed")]:
            body = dict(input="hi", reasoning={"effort": "none"}, max_output_tokens=limit, max_tokens=7)
            result = self.request(RESPONSES, body)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["output_text"], expected)
            self.assertEqual(self.commands()[-1][2], limit)
            events = self.request(RESPONSES, dict(body, stream=True))
            self.assertEqual(events[0]["type"], "response.created")
            self.assertEqual(events[-1]["type"], "response." + status)
            self.assertEqual(events[-1]["response"]["usage"], result["usage"])
            text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
            self.assertEqual(text, expected)

    def test_thinking_limits_on_wire(self):
        for options, expected in [({}, 32256), (dict(max_tokens=512), 342),
                                  (dict(max_tokens=16384, thinking_budget=8192), 8192),
                                  (dict(max_tokens=32768, reasoning={"max_tokens": 16384}), 16384)]:
            body = dict(messages=[{"role": "user", "content": "think"}], **options)
            result = self.request(CHAT, body)
            self.assertEqual(result["choices"][0]["message"]["reasoning_content"], "rr")
            self.assertEqual(self.commands()[-1][1:], ["nospec", expected, "think"])
        body = chat("think", reasoning_effort="high", thinking_budget=2, max_tokens=8)
        result = self.request(CHAT, body)
        self.assertEqual([row[2:] for row in self.commands()[-2:]], [[2, "think"], [5, "thinkrr</think>"]])
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        self.assertEqual(result["usage"]["completion_tokens"], 6)

    def test_tool_gate(self):
        fn = {"name": "demo", "parameters": {"type": "object", "properties": {}}}
        body = chat("tool", tools=[{"type": "function", "function": fn}])
        choice = self.request(CHAT, body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "demo")
        events = self.request(CHAT, dict(body, stream=True))
        calls = [call for e in events for call in e["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual([c["function"]["name"] for c in calls], ["demo"])
        response = dict(input="tool", reasoning_effort="off", tools=[dict(fn, type="function")])
        item = self.request(RESPONSES, response)["output"][0]
        self.assertEqual((item["type"], item["name"]), ("function_call", "demo"))
        events = self.request(RESPONSES, dict(response, stream=True))
        self.assertIn("response.function_call_arguments.done", [e["type"] for e in events])
        fn["name"] = "other"
        choice = self.request(CHAT, body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], serve.TAG_TC_START + CALL + serve.TAG_TC_END)

    def test_invalid_requests_do_not_reach_worker(self):
        before = self.commands()
        for path, body in [(CHAT, chat("hi", max_tokens=0)), (CHAT, {"messages": []}),
                           (RESPONSES, {"input": "hi", "max_output_tokens": True})]:
            result = self.request(path, body, 400)
            self.assertEqual(result["error"]["type"], "invalid_request_error")
        self.assertEqual(self.commands(), before)

    def test_worker_errors_and_recovery(self):
        for text, code in [("error", 400), ("crash", 500), ("stall", 500)]:
            with self.subTest(text=text):
                error = self.request(CHAT, chat(text), code)["error"]
                self.assertEqual(error["type"], "invalid_request_error" if code == 400 else "server_error")
                self.assertEqual(self.request(CHAT, chat("hi"))["choices"][0]["message"]["content"], "ok")
                first, second = self.commands()[-2:]
                self.assertEqual(first[0] == second[0], code == 400)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux cancellation pipe")
    def test_disconnect_before_first_token(self):
        before = len(self.commands())
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("POST", CHAT, json.dumps(chat("cancel")), {"Content-Type": "application/json"})
            deadline = time.monotonic() + 2
            while len(self.commands()) == before and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.commands()), before + 1)
            self.assertEqual(self.commands()[-1][-1], "cancel")
        self.assertEqual(self.request(CHAT, chat("hi"))["choices"][0]["message"]["content"], "ok")
        first, second = self.commands()[-2:]
        self.assertEqual(first[0], second[0], "cancellation must drain the original worker")

    def test_parallel_replies_are_isolated(self):
        def echo(i):
            return self.request(CHAT, chat(f"echo{i}"))["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(echo, range(4))), ["0", "1", "2", "3"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve-stdin"]:
        with open(sys.argv[2], "a", encoding="utf-8") as trace:
            worker(trace)
    elif sys.argv[1:2] == ["--reference"]:
        del sys.argv[1]
        reference()
    else:
        unittest.main()
