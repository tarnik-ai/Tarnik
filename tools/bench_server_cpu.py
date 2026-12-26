"""Linux loopback HTTP/SSE benchmark for service overhead, without model weights.

Run python -m tools.bench_server_cpu --tokenizer DIR >reference.json
and repeat with --server /path/to/release-binary >candidate.json.
Add --agent-worker PATH to replay seven turns through tests/tool_stream_fixture.cpp.
The worker replays deterministic token records at pipe speed. No inference,
GPU, prefix-cache performance or model throughput is measured.
"""
import argparse
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import random
import shlex
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time


def digest(data):
    return sha256(data).hexdigest()


def tokens(alphabet):
    return random.Random(402).choices(alphabet, k=32768)


def fixture(trace, vocab):
    # One native T record per token. Precompute before READY so worker-side
    # generation time and Python string formatting stay outside request latency.
    data = bytearray()
    offsets = [0]
    for token in tokens(list(map(int, vocab.split(",")))):
        data.extend(f"T {token}\n".encode())
        offsets.append(len(data))
    with open(trace, "a", encoding="utf-8") as log:
        print("version: cpu-http-fixture\nREADY", flush=True)
        for line in sys.stdin.buffer:
            if line.strip() == b"QUIT":
                return
            cmd, mode, count, stops, ids = line.split()
            n = int(count)
            if cmd != b"GEN" or mode != b"nospec" or not 0 < n < len(offsets):
                raise ValueError("unexpected native command or limit")
            phase = [n, ids.count(b",") + 1, digest(ids)]
            print(json.dumps(phase), file=log, flush=True)
            sys.stdout.buffer.write(data[:offsets[n]])
            print(f"DONE {n} 0 0 1", flush=True)


def workloads():
    short = [{"role": "user", "content": "Summarize the test results in one paragraph."}]
    turns = []
    for i in range(32):
        turns.append({"role": "user", "content": f"问题 {i}" + " hello" * 240})
        turns.append({"role": "assistant", "content": f"Answer {i}" + " world" * 240})
    plain = {"max_tokens": 64, "reasoning_effort": "off"}
    followup = [{"role": "user", "content": "Summarize the next steps in three points."}]
    yield "short", [short], plain, 0
    yield "long_input", [[{"role": "user", "content": "hello " * 32768}]], plain, 0
    yield "repeated_history", [turns + short], plain, 0
    yield "changed_suffix", [turns + short, turns + followup], plain, 0
    yield "budget_8k", [short], {"max_tokens": 16384, "thinking_budget": 8192}, 8192
    yield "budget_16k", [short], {"max_tokens": 32768, "reasoning": {"max_tokens": 16384}}, 16384
    yield "defaults", [short], {}, 32768 - 512


def expected(tok, note, sequence, messages, options, budget):
    # Compute the two prompt hashes outside timed sections, independent of
    # the listener. Phase two must include all reasoning and the forced close.
    request = json.dumps(dict(messages=messages, stream=True, stream_options={"include_usage": True},
                              temperature=0, **options), ensure_ascii=False).encode()
    template = {"reasoning_effort": "high"} if budget else {"enable_thinking": False}
    ids = tok.apply_chat_template(messages=messages, **template)
    total = options.get("max_tokens", 32768)
    phases = []

    def phase(n, prompt):
        phases.append([n, len(prompt), digest(",".join(map(str, prompt)).encode())])

    phase(budget or total, ids)
    injected = []
    if budget:
        injected = tok.encode("\n\n" + note) + [tok.convert_tokens_to_ids("</think>")]
        phase(total - budget - len(injected), ids + sequence[:budget] + injected)
    thought = tok.decode(sequence[:budget] + injected[:-1])
    answer = tok.decode(sequence[:phases[-1][0]])
    contract = dict(request_sha256=digest(request), phases=phases,
                    prompt_tokens=len(ids), completion_tokens=total, injected_tokens=len(injected),
                    reasoning_sha256=digest(thought.encode()), content_sha256=digest(answer.encode()))
    return request, contract


LOOKUP = [{"type": "function", "function": {
    "name": "lookup", "description": "Return an offline report page.",
    "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
}}]


def conversation():
    return [dict(role="system", content="Use one lookup at a time. Never fabricate data."),
            dict(role="user", content="汇总 6 个离线批次。Read the six report pages in order, then report completion.")]


def add_result(history, call, page, thought):
    history.append(dict(role="assistant", content="", reasoning_content=thought, tool_calls=[call]))
    history.append(dict(role="tool", tool_call_id=call["id"], content=page))


def tool_plan(tok, normalize):
    """Construct full, uncached prompts before timing. The worker checks every delta against them."""
    rng = random.Random(20261227)
    history, turns, script = conversation(), [], []
    for i in range(7):
        options, limit = [({"max_tokens": 16384, "thinking_budget": 8192}, 8192),
                          ({"max_tokens": 32768, "reasoning": {"max_tokens": 16384}}, 16384),
                          ({}, 32768 - 512)][i % 3]
        text = tok.apply_chat_template(normalize(history), tools=LOOKUP, reasoning_effort="high", tokenize=False)
        prompt = tok.encode(text)
        thought = f"Check the next page. Step {i + 1}."
        content = "All six pages received." if i == 6 else ""
        tool = f"<tool_call><function=lookup><parameter=id>{i+1}</parameter></function></tool_call>"
        reply = tok.encode(thought + "</think>\n" + (content or tool) + "<|im_end|>")
        line = f"{limit} {','.join(map(str, prompt))} {','.join(map(str, reply))}\n"
        script.append(line)
        contract = dict(prompt_tokens=len(prompt), completion_tokens=len(reply), options=options,
                        phase_limit=limit, script_sha256=digest(line.encode()), reasoning=thought, content=content)
        page = None
        if not content:
            page = "\n".join(f"report {i+1} row {j}: {rng.choice(['pass', 'pending'])} "
                             f"{rng.randrange(100, 500)} samples" for j in range(330))
            call = dict(id=f"call_{i}", type="function",
                        function=dict(name="lookup", arguments=json.dumps({"id": i + 1})))
            add_result(history, call, page, thought)
        turns.append((page, contract))
    return "".join(script), turns


def tool_session(proc, port, turns, trace, read_stream, session):
    history, timings = conversation(), []
    start = time.monotonic()
    for i, (page, expected_turn) in enumerate(turns):
        body = dict(messages=history, tools=LOOKUP, temperature=0, stream=True,
                    stream_options={"include_usage": True}, **expected_turn["options"])
        event = post(port, json.dumps(body, ensure_ascii=False).encode(), read_stream)
        for key in ("prompt_tokens", "completion_tokens", "reasoning", "content"):
            if event[key] != expected_turn[key]:
                raise ValueError(f"turn {i + 1}: {key} differs from script")
        if page is None:
            if event["tool_calls"] or event["finish_reason"] != "stop":
                raise ValueError("expected final stop without a tool call")
        else:
            call, = event["tool_calls"]
            if (event["finish_reason"] != "tool_calls" or call["type"] != "function" or not call["id"]
                    or call["function"]["name"] != "lookup"
                    or json.loads(call["function"]["arguments"]) != {"id": i + 1}):
                raise ValueError(f"turn {i + 1}: unexpected tool call")
            add_result(history, call, page, event["reasoning"])
        timings.append(dict(ttft_ms=event["ttft_s"] * 1000, total_ms=event["wall_sec"] * 1000))
    total = (time.monotonic() - start) * 1000
    records = trace.readlines()
    if len(records) != len(timings):
        raise ValueError("expected one worker command per tool turn")
    for i, (row, timing) in enumerate(zip(records, timings), session * len(turns)):
        index, cmd, size = row.split()
        if int(index) != i or cmd != ("GEN_D" if i else "GEN"):
            raise ValueError(f"turn {i + 1}: unexpected worker restart or missing delta")
        timing["wire_bytes"] = int(size)
    return dict(total_ms=total, first_ttft_ms=timings[0]["ttft_ms"], last_ttft_ms=timings[-1]["ttft_ms"],
                turns=timings, **memory(proc.pid))


def memory(pid):
    fields = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            fields[name] = int(value.split()[0])
    return {"rss_kib": fields["VmRSS"], "high_water_kib": fields["VmHWM"]}


def ready(proc, port):
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with closing(HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
                conn.request("GET", "/health")
                if conn.getresponse().status == 200:
                    return
        except OSError:
            time.sleep(0.01)
    raise RuntimeError("HTTP listener did not become ready")


def post(port, request, read_stream):
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", request, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError(f"unexpected HTTP response {response.status}: {response.read(512)!r}")
        return read_stream(response, start)


def measure(proc, port, request, contract, trace, read_stream):
    event = post(port, request, read_stream)
    phases = [json.loads(line) for line in trace.readlines()]
    if phases != contract["phases"]:
        raise ValueError(f"native phase mismatch: {phases} vs {contract['phases']}")
    if event["finish_reason"] != "length" or event["tool_calls"]:
        raise ValueError(f"unexpected completion: {event['finish_reason']}")
    for key in ("prompt_tokens", "completion_tokens"):
        if event[key] != contract[key]:
            raise ValueError(f"{key} mismatch: {event[key]} vs {contract[key]}")
    for key in ("reasoning", "content"):
        if digest(event[key].encode()) != contract[key + "_sha256"]:
            raise ValueError(f"SSE {key} disagrees with the scripted output")
    return dict(ttft_ms=round(event["ttft_s"] * 1000, 4),
                total_ms=round(event["wall_sec"] * 1000, 4), **memory(proc.pid))


def run(args, server, script, variants, read_stream):
    with tempfile.TemporaryDirectory(prefix="tarnik-http-") as temp:
        root = Path(temp)
        trace = root / "phases.jsonl"
        trace.touch()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if args.agent_worker:
            plan = root / "turns.txt"
            plan.write_text(script, encoding="ascii")
            worker = [str(args.agent_worker), str(plan), str(trace)]
        else:
            worker = [sys.executable, "-u", str(Path(__file__).resolve()), "--fixture", str(trace), script]
        cmd = [str(server)] if args.server else [sys.executable, "-u", str(server),
                                                 "--models-dir", temp, "--no-log-file"]
        cmd += ["--host", "127.0.0.1", "--port", str(port), "--tokenizer", str(args.tokenizer),
                "--model-id", "cpu-fixture", "--mode", "nospec", "--engine-cmd", shlex.join(worker)]
        if args.agent_worker:
            cmd += ["--no-sampling", "--prefix-cache-slots", "0"]
        env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
        env.update(TOKENIZERS_PARALLELISM="false", TOKIO_WORKER_THREADS="2",
                   HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        with (root / "server.log").open("wb") as log, trace.open() as records:
            started = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                ready(proc, port)
                ready_ms = round((time.monotonic() - started) * 1000, 4)
                idle = memory(proc.pid)
                if args.agent_worker:
                    runs = [tool_session(proc, port, variants, records, read_stream, i)
                            for i in range(1 + args.warm)]
                else:
                    runs = [measure(proc, port, *variants[i % len(variants)], records, read_stream)
                            for i in range(1 + args.warm)]
                return dict(ready_ms=ready_ms, idle=idle, cold=runs[0], warm=runs[1:])
            except Exception:
                print((root / "server.log").read_text(errors="replace")[-1500:], file=sys.stderr)
                raise
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise


def summary(rows):
    def stats(key):
        values = [row[key] for row in rows]
        mid = median(values)
        return dict(median=mid, mad=round(median(abs(v - mid) for v in values), 4),
                    minimum=min(values), maximum=max(values))

    return dict(n=len(rows), **{key: stats(key) for key in rows[0] if key != "turns"})


def plans(args, tok, serve):
    if args.agent_worker:
        yield "tool_session", *tool_plan(tok, serve.normalize_messages_for_qwen4)
        return
    words = """red green blue black yellow brown silver alpha beta gamma delta apple orange river
        sea sky cloud leaf tree wind rain stone earth food water fire book page work number data
        time code file open next first last north south east west low high day light sun moon home
        car train field desk room plant life child play team school music word line text test case"""
    alphabet = [ids[0] for word in words.split() if len(ids := tok.encode(" " + word)) == 1]
    sequence = tokens(alphabet) if len(alphabet) >= 32 else []
    if not sequence or tok.encode(tok.decode(sequence)) != sequence:
        raise ValueError("fixture needs round-tripping single-word tokens")
    for name, histories, options, budget in workloads():
        variants = [expected(tok, serve.DEFAULT_THINK_BUDGET_NOTE, sequence, messages, options, budget)
                    for messages in histories]
        yield name, ",".join(map(str, alphabet)), variants


def main():
    from tools import eval_stream, serve
    import tokenizers

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--server", type=Path, help="Rust service executable, omit for Python")
    ap.add_argument("--agent-worker", type=Path, help="run only the multi-turn tool replay with this CPU fixture")
    ap.add_argument("--rounds", type=int, default=3, help="fresh processes per workload")
    ap.add_argument("--warm", type=int, default=3, help="repeats after first generation")
    args = ap.parse_args()
    if not sys.platform.startswith("linux") or min(args.rounds, args.warm) < 1:
        ap.error("Linux and positive --rounds and --warm required")
    args.tokenizer = args.tokenizer.resolve()
    server = (args.server or Path(serve.__file__)).resolve()
    tok = serve.LightweightQwen4Tokenizer(args.tokenizer)
    files = [Path(__file__), Path(serve.__file__), Path(eval_stream.__file__), args.tokenizer / "tokenizer.json",
             args.tokenizer / "chat_template.jinja"]
    if args.agent_worker:
        args.agent_worker = args.agent_worker.resolve()
        files.append(args.agent_worker)
    report = dict(scope="loopback HTTP + tokenizer + scripted stdin, no inference",
                  server="rust" if args.server else "python", binary_sha256=digest(server.read_bytes()),
                  hashes={p.name: digest(p.read_bytes()) for p in files},
                  python=sys.version.split()[0], tokenizers=tokenizers.__version__,
                  cpus=sorted(os.sched_getaffinity(0)), cases={})
    for name, script, variants in plans(args, tok, serve):
        rounds = [run(args, server, script, variants, eval_stream.read_chat_stream)
                  for _ in range(args.rounds)]
        cold = summary([row["cold"] for row in rounds])
        warm = summary([sample for row in rounds for sample in row["warm"]])
        report["cases"][name] = dict(contracts=[c for _, c in variants], cold=cold, warm=warm, rounds=rounds)
        print(name, "warm median total ms", warm["total_ms"]["median"], file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fixture"]:
        fixture(*sys.argv[2:])
    else:
        main()
