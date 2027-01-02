"""Offline HTTP + native-stdin contract for the Python server and its replacement.

    python3 -m unittest tests.test_server_parity
    TARNIK_TEST_SERVER=/path/to/binary python3 -m unittest tests.test_server_parity

The worker returns scripted token records, never model predictions or benchmarks.
Tarnik modification: exercise IQ worker telemetry and legacy discovery on both servers.
Tarnik modification: verify effective IQ configuration, device and model binding.
Tarnik modification: test browser preflight and authentication on both servers.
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
MESSAGES = "/v1/messages"
COUNT = MESSAGES + "/count_tokens"
SPECIAL = {
    "<|im_end|>": serve.STOP_TOKEN_IM_END, "<|endoftext|>": serve.STOP_TOKEN_EOS,
    "<think>": serve.TOK_THINK_START, "</think>": serve.TOK_THINK_END,
    serve.TAG_TC_START: serve.TOK_TOOL_CALL_START, serve.TAG_TC_END: serve.TOK_TOOL_CALL_END,
}
TAGS = {value: key for key, value in SPECIAL.items()}
TOOL_ID = 123456789012345678901
CALL = f"<function=demo><parameter=id>{TOOL_ID}</parameter></function>"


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
    if "--mmproj" in sys.argv:
        print("TARNIK_IQ_V1 rust", "a" * 40, "true IQ3_XXS int8 65536 8192 2 cpu 1 8.6", "b" * 32)
        print("TARNIK_IQ_CONFIG_V1 dflash2 192 1 ram")
    elif "--bad-runtime" in sys.argv:
        print("TARNIK_IQ_V1 cpp - - - int4 0 512 99 off 0 8.6", "b" * 32, "/private/file")
    elif "--no-prefix-cache" in sys.argv:
        print("TARNIK_IQ_V1 cpp - - - int4 0 512 0 off 0 8.6", "c" * 32)
        print("TARNIK_IQ_CONFIG_V1 off 128 0 /private/file")
    caps = ["cancel_id"] if fd else []
    if "--allow-sampling" in sys.argv:
        caps.extend(["sample_penalties", "sample_history", "sample_rng_resume"])
    print("CAPS", *caps)
    print("READY")
    for line in sys.stdin:
        if line == "QUIT\n":
            break
        if fd:
            tag, request_id, line = line.split(" ", 2)
            assert tag == "REQ" and int(request_id) > 0
        cmd, mode, limit, *opts, stops, csv = line.split()
        assert cmd in {"GEN", "GEN_S", "GEN_SP", "GEN_SPC", "GEN_SPCR"}
        assert set(map(int, stops.split(","))) == {serve.STOP_TOKEN_EOS, serve.STOP_TOKEN_IM_END}
        ids = [int(n) for n in csv.split(",")]
        prompt = decode(ids)
        row = [os.getpid(), mode, int(limit), prompt]
        if cmd != "GEN":
            row.append([cmd, *opts])
        print(json.dumps(row), file=trace, flush=True)
        if prompt in ("cancel", "partial-cancel"):
            if prompt == "partial-cancel":
                print("T 111,107", flush=True)
            # A prior early stop can leave an older cancellation in the pipe.
            while fd and select.select([int(fd)], [], [], 3)[0]:
                cancelled = os.read(int(fd), 4096).splitlines()
                if not cancelled:
                    raise AssertionError("Cancellation pipe closed")
                if request_id.encode() in cancelled:
                    break
            else:
                raise AssertionError("No cancellation on QWEN4_CANCEL_FD")
            print("CANCELLED", request_id)
            continue
        if prompt == "live-speed":
            print("T 111", flush=True)
            time.sleep(0.06)
            print("T 107,107,107", flush=True)
            time.sleep(0.5)
            print("DONE 4 100 10 1")
            continue
        if prompt == "stall":
            print("T 111", end="", flush=True)  # timeout must include partial lines
            time.sleep(5)
            return
        if prompt == "crash":
            sys.exit(7)
        if prompt in ("error", "late-error"):
            if prompt == "late-error":
                print("T 111")
            print("ERR missing_dflash")
            continue

        reply = [*map(ord, "ok"), serve.STOP_TOKEN_IM_END]
        if prompt in ("think", "untimed"):
            reply = [ord("r"), ord("r"), serve.TOK_THINK_END, *reply]
        elif prompt in ("spaced", "blank"):
            text = "\nplan \n" if prompt == "spaced" else " \n"
            reply = [*map(ord, text), serve.TOK_THINK_END, ord("\n"), *reply]
        elif prompt == "late-think":
            reply = [ord("a"), serve.TOK_THINK_START, ord("b"), serve.TOK_THINK_END, ord("\n"), *reply]
        elif prompt == "think-tool":
            reply = [ord("a"), serve.TOK_TOOL_CALL_START, *map(ord, CALL), serve.TOK_TOOL_CALL_END, *reply]
        elif prompt == "natural":
            reply = [serve.TOK_THINK_END, ord("o")]
        elif prompt == "natural</think>o":
            reply = [ord("k"), serve.STOP_TOKEN_IM_END]
        elif prompt == "loop":
            reply = [ord("x")] * 98
        elif prompt in ("burst-close", "burst-eos"):
            tail = [serve.TOK_THINK_END, *reply] if prompt == "burst-close" else [serve.STOP_TOKEN_IM_END]
            reply = [ord("x")] * 96 + tail
        elif prompt == "eos":
            reply = [ord("!"), serve.STOP_TOKEN_EOS]
        elif prompt in ("stop-tool", "bad-tool"):
            prefix = list(map(ord, "okSTOP" if prompt == "stop-tool" else "okpre"))
            if prompt == "bad-tool":
                prefix.extend([serve.TOK_TOOL_CALL_START, ord("?"), serve.TOK_TOOL_CALL_END])
            reply = prefix + [serve.TOK_TOOL_CALL_START, *map(ord, CALL), serve.TOK_TOOL_CALL_END]
        elif prompt == "tool":
            reply = [serve.TOK_TOOL_CALL_START, *map(ord, CALL),
                     serve.TOK_TOOL_CALL_END, serve.STOP_TOKEN_IM_END]
        elif prompt == "blocks":
            reply = [serve.TOK_TOOL_CALL_START, *map(ord, CALL), serve.TOK_TOOL_CALL_END] * 2
            reply.extend([serve.TOK_TOOL_CALL_START, ord("?"), serve.TOK_TOOL_CALL_END, serve.STOP_TOKEN_IM_END])
        elif prompt.startswith("echo"):
            reply = [*map(ord, prompt[4:]), serve.STOP_TOKEN_IM_END]
        reply = reply[:int(limit)]
        cut = 96 if prompt == "loop" else 2 if prompt.startswith("echo") else 1
        # A speculative worker emits the first token alone, then whole committed batches.
        width = 4 if prompt.startswith("burst-") else max(1, len(reply))
        for offset in (0, *range(cut, len(reply), width)):
            batch = reply[offset:offset + width] if offset else reply[:cut]
            if batch:
                # The first token in a resumed-sampling trace consumes no draw.
                mask = "".join("1" if offset + i else "0" for i in range(len(batch)))
                print("TR " + mask if cmd == "GEN_SPCR" else "T", ",".join(map(str, batch)))
        if prompt == "legacy-rate":
            print(f"DONE {len(reply)} 100 50 1")
            continue
        if prompt == "untimed":
            print(f"DONE {len(reply)} 100 0 1")
            continue
        ms = 20 if "</think>" in prompt else 10
        cached = 3 if prompt == "cached" else 0
        print(f"DONE {len(reply)} 100 10 1 reused={cached} prefilled={len(ids)-cached} prefill_ms={ms} decode_ms={ms}")


def chat(text, **kwargs):
    return {"messages": [{"role": "user", "content": text}], "reasoning_effort": "off", **kwargs}


class _ServerCase(unittest.TestCase):
    api_key = "parity-fixture"
    cors_env = None
    options = ()
    worker_args = ()
    model_id = "parity"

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
        native = module + ["--serve-stdin", str(cls.trace), *cls.worker_args]
        binary = os.environ.get("TARNIK_TEST_SERVER")
        cmd = [binary] if binary else module + ["--reference", "--models-dir", str(root), "--no-log-file"]
        join = subprocess.list2cmdline if os.name == "nt" else shlex.join
        cmd.extend(["--host", "127.0.0.1", "--port", str(cls.port), "--tokenizer", str(root),
                    "--model-id", cls.model_id, "--mode", "nospec", "--engine-cmd", join(native),
                    "--api-key", cls.api_key, *cls.options])
        env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
        if cls.cors_env is not None:
            env["QWEN4_CORS_ORIGINS"] = cls.cors_env
        env["QWEN4_ENGINE_READ_TIMEOUT"] = "1.5"
        if sys.platform.startswith("linux"):
            cls.probes = root / "gpu-queries"
            smi = root / "nvidia-smi"
            smi.write_text("""#!/bin/sh
case "$1" in
  --query-gpu=index,name,memory.total,*) echo '0, Fixture, 12288, 8.6' ;;
  --query-gpu=index,name,memory.used,*) echo '0, Fixture, 333, 12288, 42, 58' ;;
  *) echo '0, 32768, 12.0, Other, 1, 2, 3, 32767, N/A, N/A, 600.0, GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
     echo '1, 12288, 8.6, Fixture, 333, 42, 58.75, 11955, 42.25, N/A, 600.0, GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb, 3, 8, 4, 16' ;;
esac
echo "$1" >> "$TEST_GPU_QUERIES"
""")
            smi.chmod(0o700)
            env.update(PATH=str(root) + os.pathsep + env["PATH"], TEST_GPU_QUERIES=str(cls.probes),
                       CUDA_VISIBLE_DEVICES="0")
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

    def request(self, path, body=None, status=200, headers=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            if body is None:
                conn.request("GET", path, headers=headers or {})
            else:
                payload = body if isinstance(body, bytes) else json.dumps(body)
                conn.request("POST", path, payload, {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            data = response.read().decode()
            self.assertEqual(response.status, status, data)
            if path == "/metrics":
                return data
            if status != 200 or not isinstance(body, dict) or not body.get("stream"):
                return json.loads(data)
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            events = [line[5:].strip() for line in data.splitlines() if line.startswith("data:")]
            done = events and events[-1] == "[DONE]"
            if done:
                events.pop()
            events = [json.loads(event) for event in events]
            self.assertTrue(events)
            if path == CHAT:
                self.assertEqual(done, "error" not in events[-1])
            else:
                names = [line[6:].strip() for line in data.splitlines() if line.startswith("event:")]
                self.assertEqual(names, [e["type"] for e in events])
            return events

    def commands(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def preflight(self, origin, expected):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("OPTIONS", CHAT, headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                  "Access-Control-Request-Headers": "authorization,content-type"})
            res = conn.getresponse()
            self.assertEqual(res.status, 204 if expected else 403)
            self.assertEqual(res.getheader("Access-Control-Allow-Origin"), expected)
            if expected:
                self.assertIn("POST", res.getheader("Access-Control-Allow-Methods"))
                self.assertIn("Authorization", res.getheader("Access-Control-Allow-Headers"))
                self.assertIn("Origin", res.getheader("Vary"))


class KeylessBrowser(_ServerCase):
    api_key = ""

    def test_same_origin_only(self):
        same = f"http://127.0.0.1:{self.port}"
        for origin in ("https://external.invalid", "http://127.0.0.1:1", f"http://localhost:{self.port}",
                       f"https://127.0.0.1:{self.port}", "null"):
            with self.subTest(origin=origin):
                self.preflight(origin, None)
                self.request(CHAT, chat("blocked"), 403, {"Origin": origin, "x-api-key": "bogus"})
                self.assertNotIn("model", self.request("/health", headers={"Origin": origin}))
        self.request(CHAT, chat("blocked"), 403, {"Sec-Fetch-Site": "cross-site"})
        self.assertFalse(self.commands())
        self.request(CHAT, chat("same"), headers={"Origin": same})
        self.request("/v1/models")


class DisabledBrowser(_ServerCase):
    cors_env = "*"
    options = ("--cors", "none")

    def test_disabled_even_with_key(self):
        origin = "http://localhost:1"
        self.preflight(origin, None)
        self.request(CHAT, chat("blocked"), 403, {"Origin": origin, "x-api-key": self.api_key})
        self.assertFalse(self.commands())


class ListedBrowser(_ServerCase):
    cors_env = "*"
    options = ("--cors", "https://one.invalid/, https://two.invalid:8443")

    def test_matching_and_precedence(self):
        for origin in ("https://one.invalid", "https://two.invalid:8443"):
            self.preflight(origin, origin)
            self.request("/v1/models", status=401, headers={"Origin": origin})
            self.request("/v1/models", headers={"Origin": origin, "x-api-key": self.api_key})
        for origin in ("http://one.invalid", "https://two.invalid", "https://one.invalid.evil", "http://localhost:1"):
            self.preflight(origin, None)
            self.request(CHAT, chat("blocked"), 403, {"Origin": origin, "x-api-key": self.api_key})
        self.assertFalse(self.commands())


class WildcardBrowser(_ServerCase):
    cors_env = "*"

    def test_cross_origin_never_inherits_loopback_auth(self):
        origin = "https://external.invalid"
        self.preflight(origin, "*")
        for invalid in ("null", "file://local", "https://user@host", "https://host/path", "https://host:65536"):
            self.preflight(invalid, None)
        for path in ("/health", "/v1/models", "/metrics", "/v1/telemetry"):
            self.request(path, status=401, headers={"Origin": origin})
        for auth in ({}, {"x-api-key": "wrong"}):
            self.request(CHAT, chat("blocked"), 401, {"Origin": origin, **auth})
        self.assertFalse(self.commands())
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("POST", CHAT, json.dumps(chat("allowed")), {
                "Origin": origin, "Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(res.getheader("Access-Control-Allow-Origin"), "*")
            self.assertNotIn("Access-Control-Allow-Credentials", res.headers)
            self.assertTrue(json.loads(res.read())["choices"])
        self.assertEqual(len(self.commands()), 1)


class UnguardedThinking(_ServerCase):
    options = ("--no-thinking-loop-guard", "--thinking-answer-reserve", "0")

    def test_single_stage_natural_close(self):
        for path in (CHAT, RESPONSES, MESSAGES):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    body = {"input": "think"} if path == RESPONSES else chat("think")
                    body.update(reasoning_effort="high", thinking_budget=0, max_tokens=16, stream=stream)
                    if stream and path == CHAT:
                        body["stream_options"] = {"include_usage": True}
                    before = len(self.commands())
                    reply = self.request(path, body)
                    self.assertEqual([r[2:] for r in self.commands()[before:]], [[16, "think"]])
                    last = self.request("/v1/telemetry")
                    self.assertEqual(last["last_think_end_reason"], "natural")
                    self.assertEqual(last["last_phase1_limit"], 16)
                    self.assertIs(last["last_think_forced_close"], False)
                    if path != MESSAGES:
                        if stream:
                            reply = reply[-1] if path == CHAT else reply[-1]["response"]
                        self.assertEqual(reply["timings"]["think_end_reason"], "natural")


class LoopEdges(_ServerCase):
    options = ("--thinking-answer-reserve", "0")

    def test_loop_budget_edges(self):
        for limit, expected in ((95, 95), (96, 96), (97, 96), (98, 98)):
            before = len(self.commands())
            result = self.request(CHAT, chat("loop", reasoning_effort="high", max_tokens=limit))
            self.assertEqual(result["usage"]["completion_tokens"], expected)
            self.assertEqual([row[2] for row in self.commands()[before:]], [limit] + ([1] if limit == 98 else []))
            if limit >= 96:
                timing = result["timings"]
                self.assertEqual(timing["think_end_reason"], "loop_guard")
                self.assertIs(timing["think_loop_guard_hit"], True)
                self.assertIs(timing["think_forced_close"], limit == 98)
                self.assertIs(timing["think_budget_exhausted"], False)


class ServerParity(_ServerCase):
    def test_discovery(self):
        self.assertEqual(self.request("/version")["version"], "parity-worker")
        row = self.request("/v1/telemetry")
        self.assertEqual(row["model_id"], "parity")
        self.assertEqual(row["model_aliases"], [serve.LEGACY_MODEL_ID])
        self.assertEqual(row["build_info"], self.request("/props")["build_info"])
        self.assertNotIn("prefix_cache_enabled", row)
        self.assertNotIn("host_runtime", row)
        self.assertNotIn("binary_sha256", row)
        self.request("/v1/telemetry", status=401, headers={"Host": "external.invalid"})
        self.request("/v1/telemetry", status=403, headers={"Origin": "https://external.invalid"})
        for path in ("/v1/models", "/models"):
            ids = [item["id"] for item in self.request(path)["data"]]
            self.assertEqual(ids, ["parity", serve.LEGACY_MODEL_ID])
        self.assertIn("llamacpp:requests_total ", self.request("/metrics"))

    def test_local_host_origin_and_api_key(self):
        before = self.commands()
        self.preflight("http://localhost:1", "http://localhost:1")
        self.request(CHAT, chat("blocked"), 401, {"Origin": "http://localhost:1"})
        for headers, code in [
            ({"Host": "external.invalid"}, 401),
            ({"Host": f"localhost:{self.port - 1}"}, 401),
            ({"Host": "external.invalid", "Authorization": "Bearer wrong"}, 401),
            ({"Origin": "https://external.invalid", "x-api-key": "parity-fixture"}, 403),
        ]:
            with self.subTest(headers=headers):
                error = self.request(CHAT, chat("blocked"), code, headers)["error"]
                self.assertEqual(error["type"], "authentication_error" if code == 401 else "forbidden_error")
        self.assertEqual(self.commands(), before)
        for headers in [{"Host": f"localhost:{self.port}"},
                        {"Host": "external.invalid", "Authorization": "Bearer parity-fixture"},
                        {"Host": "external.invalid", "x-api-key": "parity-fixture"}]:
            self.assertEqual(self.request("/v1/models", headers=headers)["data"][0]["id"], "parity")

    def test_search_offline_validation(self):
        before = self.commands()
        self.assertIn("search", self.request("/health")["features"])
        for path in ("/v1/search", "/search"):
            for body, code in [(b"{", 400), ([], 400), ({"query": "  "}, 400), (b" " * 65537, 413)]:
                with self.subTest(path=path, status=code):
                    self.assertEqual(self.request(path, body, code)["error"]["type"], "invalid_request_error")
            self.request(path, {}, 401, {"Host": "external.invalid"})
        self.assertEqual(self.commands(), before)

    def test_context_errors_before_generation(self):
        before = self.commands()
        text = "x" * (65536 - 16)
        for path in (CHAT, RESPONSES, MESSAGES):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    body = {"input": text} if path == RESPONSES else chat(text)
                    result = self.request(path, dict(body, max_tokens=1, stream=stream), 400)
                    self.assertEqual(result["error"]["code"], "context_length_exceeded")
                    if path == MESSAGES:
                        self.assertEqual(result["type"], "error")
                    else:
                        self.assertEqual(result["error"]["param"], "input" if path == RESPONSES else "messages")
        self.assertEqual(self.commands(), before)

    def test_messages_count_sync_and_stream(self):
        body = chat([{"type": "text", "text": "hello"}], thinking={"type": "disabled"}, max_tokens=8)
        before = self.commands()
        count = self.request(COUNT, body)["input_tokens"]
        self.assertEqual(count, 5)
        self.assertEqual(self.commands(), before)
        result = self.request(MESSAGES, body)
        self.assertEqual(result["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(result["stop_reason"], "end_turn")
        self.assertEqual((result["usage"]["input_tokens"], result["usage"]["output_tokens"]), (count, 3))
        events = self.request(MESSAGES, dict(body, stream=True))
        names = [e["type"] for e in events if e["type"] != "content_block_delta"]
        self.assertEqual(names, ["message_start", "content_block_start", "content_block_stop",
                                 "message_delta", "message_stop"])
        self.assertEqual(events[0]["message"]["usage"]["input_tokens"], count)
        self.assertEqual(events[-2]["delta"]["stop_reason"], "end_turn")
        self.assertEqual(events[-2]["usage"]["output_tokens"], 3)
        self.assertEqual("".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta"), "ok")

    def test_split_stop_and_unmatched_prefix(self):
        for prompt, expected, reason in [("echoaSTOPtail", "a", "stop_sequence"), ("echoaSTO", "aSTO", "end_turn")]:
            with self.subTest(prompt=prompt):
                body = chat(prompt, stop=["STOP"])
                choice = self.request(CHAT, body)["choices"][0]
                self.assertEqual((choice["message"]["content"], choice["finish_reason"]), (expected, "stop"))
                chunks = self.request(CHAT, dict(body, stream=True))
                self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in chunks), expected)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
                body = chat(prompt, stop_sequences=["STOP"], max_tokens=32)
                result = self.request(MESSAGES, body)
                self.assertEqual(result["content"], [{"type": "text", "text": expected}])
                self.assertEqual(result["stop_reason"], reason)
                events = self.request(MESSAGES, dict(body, stream=True))
                self.assertEqual("".join(e.get("delta", {}).get("text", "") for e in events), expected)
                self.assertEqual(events[-2]["delta"]["stop_reason"], reason)
                self.assertEqual(events[-2]["delta"]["stop_sequence"], "STOP" if reason == "stop_sequence" else None)

    def test_eos_at_limit_is_not_truncation(self):
        result = self.request(CHAT, chat("eos", max_tokens=2))["choices"][0]
        self.assertEqual((result["message"]["content"], result["finish_reason"]), ("!", "stop"))
        events = self.request(RESPONSES, dict(input="eos", reasoning_effort="off", max_output_tokens=2, stream=True))
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(events[-1]["response"]["output_text"], "!")
        self.assertEqual(self.request(MESSAGES, chat("eos", max_tokens=2))["stop_reason"], "end_turn")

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

    def test_chat_reasoning_whitespace(self):
        body = chat("spaced", reasoning_effort="high", max_tokens=128)
        msg = self.request(CHAT, body)["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("plan", "ok"))
        deltas = self.request(CHAT, dict(body, stream=True))
        self.assertEqual("".join(e["choices"][0]["delta"].get("reasoning_content", "")
                                 for e in deltas), "\nplan \n")
        body = chat("blank", reasoning_effort="high", max_tokens=128)
        msg = self.request(CHAT, body)["choices"][0]["message"]
        self.assertNotIn("reasoning_content", msg)
        self.assertEqual(msg["content"], "\nok")
        self.assertEqual(self.request(CHAT, dict(body, stop=["!"]))["choices"][0]["message"]["content"], "ok")
        msg = self.request(CHAT, chat("late-think"))["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), ("b", "a\nok"))

    def test_messages_group_thinking_only_in_sync_replies(self):
        result = self.request(MESSAGES, chat("late-think", max_tokens=128))
        self.assertEqual(result["content"], [{"type": "thinking", "thinking": "b"},
                                            {"type": "text", "text": "aok"}])
        self.assertEqual((result["stop_reason"], result["usage"]["output_tokens"]), ("end_turn", 8))
        schema = {"type": "object", "properties": {"id": {"type": "integer"}}}
        body = chat("think-tool", reasoning_effort="high", max_tokens=256,
                    tools=[dict(name="demo", input_schema=schema)])
        result = self.request(MESSAGES, body)
        thought, tool = result["content"]
        self.assertEqual(thought, {"type": "thinking", "thinking": "aok"})
        self.assertEqual((tool["type"], tool["name"], tool["input"]), ("tool_use", "demo", {"id": TOOL_ID}))
        self.assertEqual((result["stop_reason"], result["usage"]["output_tokens"]), ("tool_use", len(CALL) + 6))
        events = self.request(MESSAGES, dict(body, stream=True))
        self.assertEqual([e["content_block"]["type"] for e in events if e["type"] == "content_block_start"],
                         ["thinking", "tool_use", "thinking"])

    def test_budget_aliases_reach_worker(self):
        for options, expected in [({"reasoning_budget_tokens": 7}, 7),
                                  ({"chat_template_kwargs": {"reasoning_budget_tokens": 8}}, 8),
                                  ({"reasoning_budget_tokens": 9, "thinking_budget": 6}, 6)]:
            self.request(CHAT, chat("think", reasoning_effort="high", max_tokens=40, **options))
            self.assertEqual(self.commands()[-1][2], expected)

    def test_stop_precedes_tool_in_same_record(self):
        for prompt, stop in (("stop-tool", "STOP"), ("bad-tool", "pre<to")):
            body = chat(prompt, stop=[stop], tools=[{"type":"function", "function":{"name":"demo"}}])
            choice = self.request(CHAT, body)["choices"][0]
            self.assertEqual((choice["finish_reason"], choice["message"]["content"]), ("stop", "ok"))
            chunks = self.request(CHAT, dict(body, stream=True))
            deltas = [e["choices"][0]["delta"] for e in chunks if e.get("choices")]
            self.assertFalse(any(d.get("tool_calls") for d in deltas))
            self.assertEqual("".join(d.get("content", "") for d in deltas), "ok")

    def test_live_speed_counts_worker_tokens_and_clears(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(self.request, CHAT, chat("live-speed"))
            while not job.done():
                current = self.request("/v1/telemetry")
                if current.get("live_tokens") == 4:
                    self.assertGreater(current["live_decode_tps"], 0)
                    break
                time.sleep(0.01)
            else:
                self.fail("no live token sample")
            job.result()
        self.assertNotIn("live_tokens", self.request("/v1/telemetry"))

    def test_cache_accounting_and_responses_order(self):
        result = self.request(CHAT, chat("cached"))
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
        self.assertEqual((result["timings"]["cache_n"], result["timings"]["prompt_n"]), (3, 3))
        body = dict(input="late-think", reasoning={"effort":"none"}, max_output_tokens=6)
        result = self.request(RESPONSES, body)
        end = self.request(RESPONSES, dict(body, stream=True))[-1]["response"]
        self.assertEqual(result["status"], "incomplete")
        for item in (result, end):
            self.assertEqual([event["type"] for event in item["output"]], ["message", "reasoning", "message"])

    def test_messages_last_three_tokens(self):
        body = chat("echo" + "z" * (65536 - 19 - 4), max_tokens=20, thinking={"type":"disabled"})
        self.assertEqual(self.request(MESSAGES, body)["stop_reason"], "max_tokens")
        self.assertEqual(self.commands()[-1][2], 3)
        self.assertEqual(self.request(MESSAGES, dict(body, stream=True))[-2]["delta"]["stop_reason"], "max_tokens")

    def test_thinking_limits_on_wire(self):
        for options, expected in [({}, 32256), (dict(max_tokens=512), 342),
                                  (dict(max_tokens=16384, thinking_budget=8192), 8192),
                                  (dict(max_tokens=16384, thinking_budget=1 << 70), 14336),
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
        timings = result["timings"]
        self.assertEqual([p["end"] for p in timings["phase_details"]], ["limit", "eos"])
        self.assertEqual((timings["timed_tokens"], timings["untimed_tokens"], timings["injected_tokens"]), (5, 0, 1))
        self.assertEqual((timings["prompt_n"], timings["prompt_ms"], timings["reprefill_ms"]), (5, 10, 20))
        self.assertEqual(timings["predicted_ms"], 30)
        self.assertEqual(timings["timing_scope"], "full")
        self.assertEqual(timings["timing_coverage_pct"], 100)
        self.assertEqual(timings["full_decode_tokens_per_second"], 100)
        self.assertNotIn("partial_decode_tokens_per_second", timings)
        self.assertEqual(timings["think_end_reason"], "budget_exhausted")
        self.assertIs(timings["think_budget_exhausted"], True)
        self.assertIs(timings["think_loop_guard_hit"], False)
        self.assertAlmostEqual(timings["decode_tokens_per_second"], 100)  # 1 + 2 steps in 30 ms

    def test_budget_exhaustion_does_not_require_room_for_a_close(self):
        result = self.request(CHAT, chat('think', reasoning_effort='high', max_tokens=1, thinking_budget=1))
        timing = result['timings']
        self.assertEqual(result['usage']['completion_tokens'], 1)
        self.assertEqual(timing['timing_scope'], 'unavailable')
        self.assertEqual(timing['think_end_reason'], 'budget_exhausted')
        self.assertIs(timing['think_budget_exhausted'], True)
        self.assertIs(timing['think_forced_close'], False)

    def test_natural_close_and_eos_at_budget_boundary(self):
        before = len(self.commands())
        body = chat("natural", reasoning_effort="high", thinking_budget=2, max_tokens=8,
                    stream=True, stream_options={"include_usage": True})
        events = self.request(CHAT, body)
        self.assertEqual([r[2:] for r in self.commands()[before:]], [[2, "natural"], [6, "natural</think>o"]])
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events), "ok")
        self.assertEqual(events[-1]["timings"]["injected_tokens"], 0)
        self.assertEqual(events[-1]["timings"]["think_end_reason"], "natural")
        self.assertIs(events[-1]["timings"]["think_budget_exhausted"], False)
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 4)
        before = len(self.commands())
        body = dict(input="think", reasoning={"effort": "high", "max_tokens": 6}, max_output_tokens=16)
        result = self.request(RESPONSES, body)
        self.assertEqual([r[2:] for r in self.commands()[before:]], [[6, "think"]])
        self.assertEqual((result["status"], result["output_text"]), ("completed", "ok"))

    def test_loop_guard_excludes_discarded_tokens(self):
        # The worker sends 96 repeating tokens, then two more before DONE.
        body = chat("loop", reasoning_effort="high", max_tokens=162)
        result = self.request(CHAT, body)
        phases = self.commands()[-2:]
        self.assertEqual([r[2:] for r in phases], [[98, "loop"], [65, "loop" + "x" * 96 + "</think>"]])
        self.assertEqual(phases[0][0], phases[1][0])
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")
        self.assertEqual(result["usage"]["completion_tokens"], 100)
        timings = result["timings"]
        self.assertFalse(timings["timing_complete"])
        self.assertEqual((timings["timed_tokens"], timings["untimed_tokens"], timings["injected_tokens"]), (3, 96, 1))
        first = timings["phase_details"][0]
        self.assertEqual((first["end"], first["tokens"], first["native_tokens"]), ("loop_guard", 96, 98))

    def test_partial_timing_on_all_final_events(self):
        for path in (CHAT, RESPONSES, MESSAGES):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    body = {"input": "loop"} if path == RESPONSES else chat("loop")
                    body.update(reasoning_effort="high", max_tokens=162, stream=stream)
                    if stream and path == CHAT:
                        body["stream_options"] = {"include_usage": True}
                    result = self.request(path, body)
                    if stream:
                        result = result[-2 if path == MESSAGES else -1]
                        if path == RESPONSES:
                            result = result["response"]
                    if path == MESSAGES:
                        self.assertNotIn("timings", result)
                        continue
                    t = result["timings"]
                    self.assertEqual((t["timing_scope"], t["timing_coverage_pct"]), ("partial", 3.0))
                    self.assertEqual(t["partial_decode_tokens_per_second"], 100)
                    self.assertEqual(t["partial_spec_avg_accept"], 1)
                    self.assertNotIn("full_decode_tokens_per_second", t)
                    self.assertNotIn("predicted_ms", t)
                    self.assertEqual(t["think_end_reason"], "loop_guard")
                    self.assertEqual(t["phase1_limit"], 98)
                    if path == CHAT:
                        self.assertEqual(t["decode_tokens_per_second"], 100)
                        self.assertEqual(t["spec_avg_accept"], 1)

    def test_timing_telemetry_and_matched_counters(self):
        def metrics():
            return {k: float(v) for k, v in (line.split() for line in self.request('/metrics').splitlines()
                                             if line.startswith('tarnik_'))}

        before = metrics()
        self.request(CHAT, chat('loop', reasoning_effort='high', max_tokens=162))
        for path in ('/v1/telemetry', '/metrics.json'):
            row = self.request(path)
            self.assertEqual(row['last_timing_scope'], 'partial')
            self.assertEqual(row['last_think_end_reason'], 'loop_guard')
            self.assertEqual(row['last_partial_decode_tps'], row['last_decode_tps'])
            self.assertEqual(row['last_partial_avg_accept'], row['last_avg_accept'])
            self.assertEqual([row['last_' + k + '_tokens'] for k in ('timed', 'untimed', 'injected')], [3, 96, 1])
            self.assertNotIn('last_full_decode_tps', row)
        after = metrics()
        self.assertEqual(after['tarnik_timed_decode_steps_total'] - before['tarnik_timed_decode_steps_total'], 2)
        self.assertAlmostEqual(after['tarnik_timed_decode_seconds_total'] - before['tarnik_timed_decode_seconds_total'], .02)
        self.assertAlmostEqual(after['tarnik_last_decode_timing_coverage_ratio'], 3 / 99)
        self.assertEqual(after['tarnik_last_partial_decode_tokens_per_second'], 100)
        self.assertEqual(after['tarnik_last_thinking_loop_guard_hit'], 1)
        self.assertEqual(after['tarnik_last_thinking_budget_exhausted'], 0)
        self.assertNotIn('tarnik_last_full_decode_tokens_per_second', after)
        result = self.request(RESPONSES, dict(input='legacy-rate', reasoning_effort='off'))
        self.assertEqual(result['timings'], {})
        full = self.request('/v1/telemetry')
        self.assertEqual(full['last_timing_scope'], 'full')
        self.assertEqual(full['last_full_decode_tps'], 50)
        self.assertNotIn('last_partial_decode_tps', full)
        self.assertNotIn('last_think_end_reason', full)
        self.assertEqual(metrics()['tarnik_last_full_decode_tokens_per_second'], 50)
        self.assertNotIn('tarnik_last_partial_decode_tokens_per_second', metrics())
        t = self.request(CHAT, chat('untimed'))['timings']
        self.assertEqual(t['timing_scope'], 'unavailable')
        self.assertNotIn('full_decode_tokens_per_second', t)
        self.assertNotIn('partial_decode_tokens_per_second', t)
        self.assertNotIn('tarnik_last_full_decode_tokens_per_second', metrics())

    def test_natural_close_or_eos_in_loop_threshold_batch(self):
        # The same native T line carries repeat 96 and </think> or EOS.
        for prompt, count in (("burst-close", 100), ("burst-eos", 97)):
            for path in (CHAT, RESPONSES, MESSAGES):
                for stream in (False, True):
                    with self.subTest(prompt=prompt, path=path, stream=stream):
                        body = {"input": prompt} if path == RESPONSES else chat(prompt)
                        body.update(mode="dflash2", reasoning_effort="high", max_tokens=512, stream=stream)
                        if stream and path == CHAT:
                            body["stream_options"] = {"include_usage": True}
                        before = len(self.commands())
                        result = self.request(path, body)
                        self.assertEqual([r[1:] for r in self.commands()[before:]], [["dflash2", 342, prompt]])
                        if stream:
                            result = result[-2 if path == MESSAGES else -1]
                            if path == RESPONSES:
                                result = result["response"]
                        key = "completion_tokens" if path == CHAT else "output_tokens"
                        self.assertEqual(result["usage"][key], count)

    def test_tool_gate(self):
        schema = {"type": "object", "properties": {"id": {"type": "integer"}}}
        fn = {"name": "demo", "parameters": schema}
        body = chat("tool", tools=[{"type": "function", "function": fn}])
        choice = self.request(CHAT, body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(call["name"], "demo")
        self.assertEqual(json.loads(call["arguments"]), {"id": TOOL_ID})
        events = self.request(CHAT, dict(body, stream=True))
        calls = [call for e in events for call in e["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual([c["function"]["name"] for c in calls], ["demo"])
        response = dict(input="tool", reasoning_effort="off", tools=[dict(fn, type="function")])
        item = self.request(RESPONSES, response)["output"][0]
        self.assertEqual((item["type"], item["name"]), ("function_call", "demo"))
        self.assertEqual(json.loads(item["arguments"]), {"id": TOOL_ID})
        events = self.request(RESPONSES, dict(response, stream=True))
        self.assertIn("response.function_call_arguments.done", [e["type"] for e in events])
        messages = chat("tool", tools=[dict(name="demo", input_schema=fn["parameters"])])
        result = self.request(MESSAGES, messages)
        self.assertEqual(result["stop_reason"], "tool_use")
        self.assertEqual(result["content"][0]["name"], "demo")
        self.assertEqual(result["content"][0]["input"], {"id": TOOL_ID})
        events = self.request(MESSAGES, dict(messages, stream=True))
        self.assertEqual(events[1]["content_block"]["type"], "tool_use")
        args = "".join(e.get("delta", {}).get("partial_json", "") for e in events)
        self.assertEqual(json.loads(args), {"id": TOOL_ID})
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        fn["name"] = "other"
        choice = self.request(CHAT, body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], serve.TAG_TC_START + CALL + serve.TAG_TC_END)

    def test_overflow_in_structured_tool_history(self):
        args = {"nested": [1, {"id": "overflow"}]}
        first = {"role": "user", "content": "hi"}
        call = {"id": "a", "type": "function", "function": {"name": "demo", "arguments": args}}
        history = [first, {"role": "assistant", "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "a", "content": "ok"}]
        items = [first, {"type": "function_call", "name": "demo", "call_id": "a", "arguments": args},
                 {"type": "function_call_output", "call_id": "a", "output": "ok"}]
        messages = [first, {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "demo", "input": args}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "ok"}]}]
        before = self.commands()
        for path, body in ((CHAT, {"messages": history}), (RESPONSES, {"input": items}),
                           (MESSAGES, {"messages": messages}), (COUNT, {"messages": messages})):
            with self.subTest(path=path):
                payload = json.dumps(body).replace('"overflow"', "1e600").encode()
                self.request(path, payload, 400)
        self.assertEqual(self.commands(), before)

    def test_nonfinite_budgets_do_not_reach_worker(self):
        before = self.commands()
        for path in (CHAT, RESPONSES, MESSAGES, COUNT):
            for name in ("thinking_budget", "thinking_token_budget", "reasoning_budget_tokens",
                         "reasoning.max_tokens", "thinking.budget_tokens",
                         "chat_template_kwargs.thinking_budget", "chat_template_kwargs.reasoning_budget_tokens"):
                body = {"input": "hi"} if path == RESPONSES else chat("hi")
                parent, _, key = name.rpartition(".")
                (body.setdefault(parent, {}) if parent else body)[key] = "overflow"
                payload = json.dumps(body).replace('"overflow"', "1e600").encode()
                with self.subTest(path=path, name=name):
                    result = self.request(path, payload, 400)
                    self.assertIn("finite", result["error"]["message"])
        self.assertEqual(self.commands(), before)

    def test_invalid_requests_do_not_reach_worker(self):
        before = self.commands()
        media = {"type": "image_url", "image_url": "https://example.invalid/image"}
        for path, body in [(CHAT, chat("hi", max_tokens=0)), (CHAT, {"messages": []}),
                           (CHAT, b"{"), (CHAT, chat("hi", stream=True, stream_options=[])),
                           (CHAT, chat("hi", top_k=1 << 31)), (CHAT, chat("hi", temperature=True)),
                           (CHAT, chat("hi", tools=[{"function": {}}])), (CHAT, chat([media])),
                           (RESPONSES, {"input": "hi", "max_output_tokens": True}),
                           (RESPONSES, {"input": [{"type": "function_call_output", "output": [media]}]}),
                           (MESSAGES, chat("hi", stop_sequences=[""])), (MESSAGES, chat([media])),
                           (COUNT, chat("hi", system=[media])), (COUNT, chat("hi", system=3))]:
            with self.subTest(path=path, body=body):
                result = self.request(path, body, 400)
                self.assertEqual(result["error"]["type"], "invalid_request_error")
                if path in (MESSAGES, COUNT):
                    self.assertEqual(result["type"], "error")
        self.assertEqual(self.commands(), before)

    def test_stream_error_is_terminal_without_success_marker(self):
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path=path):
                body = dict(input="late-error", reasoning_effort="off") if path == RESPONSES else chat("late-error")
                events = self.request(path, dict(body, stream=True))
                self.assertEqual(events[-1]["error"]["type"], "api_error" if path == MESSAGES else "server_error")
                self.assertFalse(any(e.get("type") in ("message_stop", "response.completed") for e in events))
                self.assertFalse(any(c.get("finish_reason") for e in events for c in e.get("choices", [])))
                self.assertEqual(self.request(CHAT, chat("hi"))["choices"][0]["message"]["content"], "ok")
                first, second = self.commands()[-2:]
                self.assertEqual(first[0], second[0])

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
        for path, body in [(CHAT, chat("cancel")), (CHAT, chat("cancel", stream=True)),
                           (MESSAGES, chat("cancel", stream=True)),
                           (RESPONSES, dict(input="cancel", stream=True))]:
            with self.subTest(path=path, stream=body.get("stream")):
                self.check_disconnect(path, body)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux cancellation pipe")
    def test_disconnect_after_tokens(self):
        for path, body in [(CHAT, chat("partial-cancel", stream=True)),
                           (MESSAGES, chat("partial-cancel", stream=True)),
                           (RESPONSES, dict(input="partial-cancel", stream=True))]:
            with self.subTest(path=path):
                self.check_disconnect(path, body, partial=True)

    def check_disconnect(self, path, body, partial=False):
        def predicted():
            return next(float(line.split()[1]) for line in self.request("/metrics").splitlines()
                        if line.startswith("llamacpp:tokens_predicted_total "))

        previous = predicted()
        before = len(self.commands())
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            deadline = time.monotonic() + 2
            while len(self.commands()) == before and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.commands()), before + 1)
            self.assertEqual(self.commands()[-1][-1], "partial-cancel" if partial else "cancel")
            if body.get("stream"):
                with closing(conn.getresponse()) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers.get_content_type(), "text/event-stream")
                    self.assertTrue(response.readline())
                    if partial:
                        while time.monotonic() < deadline:
                            if self.request("/v1/telemetry").get("live_tokens") == 2:
                                break
                            time.sleep(0.01)
                        else:
                            self.fail("worker did not emit both tokens")
        if partial:
            stats = self.request("/v1/telemetry")
            while stats["active_requests"] and time.monotonic() < deadline:
                time.sleep(0.01)
                stats = self.request("/v1/telemetry")
            self.assertEqual(stats["active_requests"], 0)
            self.assertEqual(predicted() - previous, 2)
            self.assertEqual(stats["last_stop_reason"], "client_disconnect")
            self.assertEqual(stats["last_completion_tokens"], 2)
            self.assertFalse(stats["last_timing_complete"])
        self.assertEqual(self.request(CHAT, chat("hi"))["choices"][0]["message"]["content"], "ok")
        first, second = self.commands()[-2:]
        self.assertEqual(first[0], second[0], "cancellation must drain the original worker")

    def test_parallel_replies_are_isolated(self):
        def echo(i):
            return self.request(CHAT, chat(f"echo{i}"))["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(echo, range(4))), ["0", "1", "2", "3"])


class ToolDiagnostics(_ServerCase):
    def records(self, path, body):
        log = self.trace.with_name("server.log")
        offset = log.stat().st_size
        self.request(path, body)
        for _ in range(100):
            lines = log.read_bytes()[offset:].decode().splitlines()
            if any(line.startswith("[gen]") and " tools=" in line for line in lines):
                return [line for line in lines if line.startswith(("[warn]", "[gen]"))]
            time.sleep(0.01)
        self.fail(lines)

    def test_phase_warnings_exclude_deliberately_discarded_tokens(self):
        for prompt, cap, budget, close, hit in (("untimed", 8, 2, 1, 1), ("natural", 8, 2, 0, 1),
                                                ("loop", 162, 0, 1, 0)):
            with self.subTest(prompt=prompt):
                records = self.records(CHAT, chat(prompt, reasoning_effort="high", max_tokens=cap,
                                                  thinking_budget=budget))
                self.assertEqual([r for r in records if r.startswith("[warn] phase_stats_missing")],
                                 ["[warn] phase_stats_missing phases=1/2 tokens=2"] if prompt == "untimed" else [])
                self.assertIn(f"[gen] thinking-budget think_budget_hit={close} phase1_hit_max_new={hit} "
                              f"budget={budget or 98} room={cap} ", "\n".join(records))
                self.assertIn(f"timing_complete={int(prompt == 'natural')}", records[-1])
                reason = {'natural': 'natural', 'loop': 'loop_guard', 'untimed': 'budget_exhausted'}[prompt]
                budget_line = next(line for line in records if line.startswith('[gen] thinking-budget'))
                self.assertIn(f'think_end_reason={reason} ', budget_line)
                self.assertIn(f'think_budget_exhausted={int(prompt == "untimed")}', budget_line)
                self.assertIn(f'think_loop_guard_hit={int(prompt == "loop")}', budget_line)
                self.assertIn(f'think_end_reason={reason}', records[-1])
                if prompt != 'natural':
                    self.assertIn('decode=n/a tok/s accept=n/a decode_partial=100.0 tok/s accept_partial=1.00x', records[-1])
                    self.assertIn('timing_scope=partial', records[-1])

    def test_one_warning_per_kind_then_generation_counts(self):
        raw = len(serve.TAG_TC_START + CALL + serve.TAG_TC_END)
        bad = len(serve.TAG_TC_START + "?" + serve.TAG_TC_END)
        for path in (CHAT, RESPONSES, MESSAGES):
            for stream in (False, True):
                for name in (None, "demo", "other"):
                    with self.subTest(path=path, stream=stream, name=name):
                        body = chat("blocks") if path != RESPONSES else {"input": "blocks", "reasoning_effort": "off"}
                        if name:
                            tool = {"name": name, "parameters": {"type": "object"}}
                            body["tools"] = [{CHAT: {"type": "function", "function": tool},
                                             RESPONSES: dict(tool, type="function"),
                                             MESSAGES: dict(name=name, input_schema=tool["parameters"])}[path]]
                        lines = self.records(path, dict(body, stream=stream, max_tokens=512))
                        text = bad if name == "demo" else 2 * raw + bad
                        expected = []
                        if not name:
                            expected.append(("tool_call_text_without_tools", 3, text))
                        if name == "other":
                            expected.append(("tool_call_undeclared_fn", 2, 2 * raw))
                        if name:
                            expected.append(("tool_call_parse_failed", 1, bad))
                        self.assertEqual(len(lines), 1 + len(expected), lines)
                        for line, (kind, count, chars) in zip(lines, expected):
                            self.assertRegex(line, rf"^\[warn\] {kind} req=\S+ count={count} text_chars={chars}$")
                        self.assertIn(f" tools={int(bool(name))} text_chars={text} tool_calls={2 if name == 'demo' else 0}"
                                      f" tool_parse_failed={int(bool(name))} tc_text_no_tools={0 if name else 3}"
                                      f" tc_undeclared_fn={2 if name == 'other' else 0}", lines[-1])
                        self.assertNotIn(CALL, "".join(lines))


class UnknownRuntime(_ServerCase):
    worker_args = ("--bad-runtime",)

    def test_invalid_record_is_not_forwarded(self):
        row = self.request("/v1/telemetry")
        self.assertNotIn("vision_enabled", row)
        self.assertNotIn("/private/file", json.dumps(row))


class DisabledRuntime(_ServerCase):
    worker_args = ("--no-prefix-cache",)

    def test_disabled_and_unmatched(self):
        row = self.request("/v1/telemetry")
        self.assertIs(row["prefix_cache_enabled"], False)
        self.assertEqual(row["prefix_cache_slots"], 0)
        self.assertIs(row["vision_enabled"], False)
        self.assertIsNone(row["vision_device"])
        self.assertIsNone(row["git_dirty"])
        self.assertIsNone(row["quantization"])
        self.assertIsNone(row["engine_build"])
        self.assertNotIn("ple_io", row)
        self.assertNotIn("vram_reserve_mib", row)
        self.assertNotIn("pcie", row)
        if sys.platform.startswith("linux"):
            self.assertIsNone(row["gpu_vram_total_mb"])


class VisionDiscovery(_ServerCase):
    worker_args = ("--mmproj", "fixture.gguf", "--prefix-cache-slots", "4")

    def test_effective_settings(self):
        row = self.request("/v1/telemetry")
        expected = {"server_runtime": "rust" if os.getenv("TARNIK_TEST_SERVER") else "python",
                    "engine_name": "Tarnik", "host_runtime": "rust", "engine_build": "a" * 40,
                    "git_commit": "a" * 40, "git_dirty": True, "quantization": "IQ3_XXS",
                    "kv_type": "int8", "kv_resident_tokens": 65536, "prefill_chunk_size": 8192,
                    "dflash_enabled": True, "speculative_mode": "nospec", "vision_enabled": True,
                    "vision_device": "cpu", "prefix_cache_slots": 2, "prefix_cache_enabled": True}
        for key, value in expected.items():
            self.assertEqual(row[key], value, key)
            self.assertIs(type(row[key]), type(value), key)
        for private in ("fixture.gguf", "GPU-bbbbbbbb", "b" * 32, sys.executable):
            self.assertNotIn(private, json.dumps(row))

    @unittest.skipUnless(os.getenv("TARNIK_TEST_SERVER"), "Rust telemetry extension")
    def test_instance_binding_and_budget(self):
        mapping = self.request("/api/v1/models")["models"]
        self.assertEqual([m["key"] for m in mapping], ["parity", serve.LEGACY_MODEL_ID])
        self.request(CHAT, chat("hi", thinking_budget=8))
        for m in mapping:
            row = self.request("/v1/telemetry?model=" + m["key"])
            self.assertEqual([i["id"] for i in m["loaded_instances"]], [row["model_id"]])
            self.assertEqual(row["model"], "parity")
            self.assertEqual(row["model_aliases"], [serve.LEGACY_MODEL_ID])
            self.assertIs(row["dflash_enabled"], True)
            self.assertEqual(row["spec"], "off")
            self.assertIsNone(row["drafter"])
            self.assertIs(row["expert_profile"], True)
            self.assertEqual(row["ple_io"], "ram")
            self.assertEqual(row["vram_reserve_mib"], 192)
            self.assertEqual(row["reasoning_budget_tokens"], 0)
            self.assertEqual(row["gpu_count"], 1)
            if sys.platform.startswith("linux"):
                self.assertEqual(row["pcie"], "Gen3 x8 (max Gen4 x16)")
                self.assertEqual(row["pcie_gb_s"], 7.88)
        for query, status in [("model=other", 404), ("model=", 400),
                              ("model=parity&model=other", 400), ("model=parity&model_id=other", 400)]:
            error = self.request("/v1/telemetry?" + query, status=status)
            self.assertEqual(set(error), {"error"})

    @unittest.skipUnless(sys.platform.startswith("linux") and os.getenv("TARNIK_TEST_SERVER"),
                         "Linux Rust worker digest and mock GPU")
    def test_original_telemetry_contract(self):
        self.request(CHAT, chat("hi"))
        row = self.request("/v1/telemetry")
        # 3a4885a after a completed request. These three readings can be unavailable.
        nullable = {"sampling_candidate_limit", "gpu_power_limit_w", "last_timing_complete"}
        fields = {
            str: ("status service model backend track mode default_reasoning_effort last_finish_reason "
                  "last_stop_reason last_response_id server_runtime model_id build_info engine_version "
                  "gpu_compute_capability gpu_driver_version gpu_name memory_type speculative_mode "
                  "engine_name host_runtime engine_build git_commit quantization kv_type vision_device "
                  "binary_sha256 engine_binary_sha256"),
            int: ("max_seq sampling_candidate_limit default_top_k pid requests_total active_requests "
                  "last_prompt_tokens last_completion_tokens gpu_index gpu_vram_free_mb vram_used_mb "
                  "vram_total_mb gpu_vram_used_mb gpu_vram_total_mb gpu_util_pct gpu_temp_c "
                  "kv_resident_tokens prefill_chunk_size prefix_cache_slots"),
            float: ("default_temp default_top_p uptime_sec gpu_power_w gpu_power_limit_w last_prefill_tps "
                  "last_decode_tps last_avg_accept"),
            bool: ("sampling_enabled last_timing_complete git_dirty prefix_cache_enabled vision_enabled "
                  "dflash_enabled"),
            list: "model_aliases",
        }
        for kind, names in fields.items():
            for name in names.split():
                if row[name] is not None or name not in nullable:
                    self.assertIs(type(row[name]), kind, name)

    @unittest.skipUnless(os.getenv("TARNIK_TEST_SERVER"), "Rust telemetry extension")
    def test_shared_alias_is_local_to_each_server(self):
        class Other(_ServerCase):
            model_id = "other"
            worker_args = ("--no-prefix-cache",)

        self.addCleanup(Other.doClassCleanups)
        Other.setUpClass()
        other = Other()
        path = "/v1/telemetry?model=" + serve.LEGACY_MODEL_ID
        first, second = self.request(path), other.request(path)
        self.assertEqual((first["model_id"], first["kv_type"]), ("parity", "int8"))
        self.assertEqual((second["model_id"], second["kv_type"]), ("other", "int4"))
        self.assertNotIn("expert_profile", second)
        self.assertNotIn("pcie", second)
        other.request("/v1/telemetry?model=parity", status=404)

    def test_worker_vision_flag(self):
        self.assertTrue(self.request("/health")["vision"])
        self.assertIn("vision", self.request("/v1/health")["features"])
        self.assertTrue(self.request("/v1/props")["modalities"]["vision"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "mock Linux nvidia-smi")
    def test_cached_telemetry_aliases(self):
        for path in ("/v1/status", "/metrics.json", "/v1/telemetry", "/get_server_info",
                     "/telemetry", "/api/inference/status", "/api/usage/token", "/server_info"):
            row = self.request(path)
            for key, expected in {"gpu_name": "Fixture", "vram_total_mb": 12288, "vram_used_mb": 333,
                                  "gpu_vram_used_mb": 333, "gpu_vram_total_mb": 12288,
                                  "gpu_index": 1, "gpu_compute_capability": "8.6", "gpu_vram_free_mb": 11955,
                                  "gpu_power_w": 42.25, "gpu_power_limit_w": None, "gpu_driver_version": "600.0",
                                  "gpu_util_pct": 42, "gpu_temp_c": 58, "memory_type": "vram"}.items():
                self.assertEqual(row[key], expected, (key, path))
                self.assertIs(type(row[key]), type(expected), (key, path))
        self.assertEqual(self.probes.read_text().count("memory.used"), 1)


class SamplingParity(_ServerCase):
    options = ("--allow-sampling",)

    def test_sampled_resume_preserves_history_seed_and_draws(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                body = chat("think", reasoning_effort="high", thinking_budget=2, max_tokens=8,
                            top_p=0.8, top_k=4, seed=-1, presence_penalty=0.5, frequency_penalty=-0.25,
                            repetition_penalty=1.1, min_p=0.05)
                if explicit:
                    body["temperature"] = 0.9
                self.assertEqual(self.request(CHAT, body)["choices"][0]["message"]["content"], "ok")
                first, second = self.commands()[-2:]
                self.assertEqual(second[3], "thinkrr</think>")
                for row, temp, history, draws in [(first, 1, 0, 0), (second, 0.7, 3, 1)]:
                    cmd, t, p, k, seed, *penalties, suffix, offset = row[4]
                    self.assertEqual(cmd, "GEN_SPCR")
                    self.assertEqual((float(t), float(p), int(k)), (0.9 if explicit else temp, 0.8, 4))
                    self.assertEqual(int(seed), (1 << 64) - 1)
                    self.assertEqual(list(map(float, penalties)), [0.5, -0.25, 1.1, 0.05])
                    self.assertEqual((int(suffix), int(offset)), (history, draws))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve-stdin"]:
        with open(sys.argv[2], "a", encoding="utf-8") as trace:
            worker(trace)
    elif sys.argv[1:2] == ["--reference"]:
        del sys.argv[1]
        reference()
    else:
        unittest.main()
