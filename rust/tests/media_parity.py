"""Compare actual Chat -> IMG/IMG2 and GEN traffic on both local servers.

Linux, Python with Pillow, tokenizers and Jinja2, FFmpeg with the fd protocol.
Only generated media and a local Qwen tokenizer are used. No model or GPU.
"""
from base64 import b64decode, b64encode
from contextlib import closing
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile


def fixture(trace):
    with open(trace, "ab", buffering=0) as out:
        print("READY", flush=True)
        for line in sys.stdin.buffer:
            if line == b"QUIT\n":
                break
            out.write(line)
            if line.startswith(b"GEN "):
                print("T 0,248046\nDONE 2 100 10 1", flush=True)


def cases(root):
    from PIL import Image

    text = {"type": "text", "text": "What changed? 看图片。"}
    photo = Image.frombytes("RGB", (128, 64), bytes(i * 13 % 256 for i in range(128 * 64 * 3)))

    def media(name, fmt, data):
        url = f"data:{name}/{fmt};base64," + b64encode(data).decode()
        return {"type": name + "_url", name + "_url": {"url": url}}

    def image(fmt, source=photo):
        buf = io.BytesIO()
        source.save(buf, format=fmt, lossless=True)
        return media("image", fmt.lower(), buf.getvalue())

    png = image("PNG")
    yield "resized PNG", [image("PNG", photo.resize((73, 51))), text], 200
    yield "interleaved", [png, text, image("WEBP"), text, png], 200
    yield "JPEG", [text, image("JPEG")], 200
    path = root / "test.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10",
                    "-t", "1.5", "-threads", "1", "-c:v", "mpeg4", path], check=True, timeout=15)
    clip = media("video", "mp4", path.read_bytes())
    yield "paired video frames", [text, clip, png], 200
    yield "malformed inline data", [media("image", "png", b"bad")], 400
    yield "remote image", [{"type": "image_url", "image_url": {"url": "https://example.invalid"}}], 400
    yield "after errors", [png, text], 200
    url = png["image_url"]["url"]
    yield "responses", [{"type": "input_image", "image_url": url}, dict(text, type="input_text")], 200
    yield "messages", [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                       "data": url.split(",", 1)[1]}}, text], 200


def run(root, tokenizer, inputs, server=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools import serve
    from tools.bench_server_cpu import ready

    trace = root / ("rust" if server else "python")
    worker = shlex.join([sys.executable, "-u", str(Path(__file__).resolve()),
                         "--fixture", str(trace), "--mmproj", "synthetic.gguf"])
    cmd = [server] if server else [sys.executable, serve.__file__, "--models-dir", root, "--no-log-file"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd.extend(["--host", "127.0.0.1", "--port", str(port), "--tokenizer", tokenizer,
                "--mode", "nospec", "--engine-cmd", worker])
    env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN4_")}
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    result = {}
    with subprocess.Popen(cmd, cwd=root, env=env) as proc:
        try:
            ready(proc, port)
            with trace.open("rb") as handle:
                for name, parts, status in inputs:
                    body = dict(messages=[dict(role="user", content=parts)], reasoning_effort="off", max_tokens=8)
                    path = "/v1/chat/completions"
                    if name == "responses":
                        path = "/v1/responses"
                        body["input"] = body.pop("messages")
                    if name == "messages":
                        path = "/v1/messages"
                        body["thinking"] = {"type": "disabled"}
                        with closing(HTTPConnection("127.0.0.1", port, timeout=20)) as conn:
                            conn.request("POST", path + "/count_tokens", json.dumps(body), {"Content-Type": "application/json"})
                            count = json.loads(conn.getresponse().read())["input_tokens"]
                        assert not handle.readlines()
                    with closing(HTTPConnection("127.0.0.1", port, timeout=20)) as conn:
                        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        reply = json.loads(response.read())
                    assert response.status == status, (name, response.status, reply.get("error"))
                    records = handle.readlines()
                    if status == 400:
                        assert not records
                        result[name] = reply["error"], []
                        continue
                    assert len(records) >= 2 and records[-1].startswith(b"GEN ")
                    if "video" in name:
                        assert any(s.startswith(b"IMG2 ") for s in records)
                    if name in ("messages", "responses"):
                        assert records[0].startswith(b"IMG ")
                        assert reply["usage"]["input_tokens"] == len(records[-1].split()[-1].split(b","))
                        if name == "messages":
                            assert count == reply["usage"]["input_tokens"]
                        with closing(HTTPConnection("127.0.0.1", port, timeout=20)) as conn:
                            conn.request("POST", path, json.dumps(dict(body, stream=True)),
                                         {"Content-Type": "application/json"})
                            response = conn.getresponse()
                            assert response.status == 200 and response.headers.get_content_type() == "text/event-stream"
                            events = [json.loads(line[5:]) for line in response.read().splitlines()
                                      if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
                        assert handle.readlines() == records
                        kinds = [event["type"] for event in events]
                        if name == "messages":
                            assert kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"]
                            assert events[0]["message"]["usage"]["input_tokens"] == count
                            assert events[-2]["usage"]["output_tokens"] == reply["usage"]["output_tokens"]
                        else:
                            assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
                            assert events[-1]["response"]["usage"] == reply["usage"]
                        result[name] = (reply["usage"], kinds), records
                    else:
                        result[name] = (reply["choices"][0]["message"], reply["usage"]), records
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
    return result


def main():
    server = Path(os.environ["TARNIK_TEST_SERVER"]).resolve(strict=True)
    tokenizer = Path(os.environ["TARNIK_TOKENIZER_DIR"]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        inputs = list(cases(root))
        reference = run(root, tokenizer, inputs)
        actual = run(root, tokenizer, inputs, server)
    for name, (reply, records) in reference.items():
        got, wire = actual[name]
        assert got == reply, (name, got, reply)
        if name == "JPEG":
            # The JPEG backends round differently. Compare the complete header,
            # prompt and usage exactly, then bound RGB error on this fixed image.
            assert records[1:] == wire[1:] and records[0].rsplit(b" ", 1)[0] == wire[0].rsplit(b" ", 1)[0]
            rgb = (b64decode(r[0].rsplit(b" ", 1)[1]) for r in (records, wire))
            diffs = [abs(x - y) for x, y in zip(*rgb, strict=True)]
            print(f"JPEG channel errors max {max(diffs)}, mean {sum(diffs)/len(diffs):.6f}")
            assert max(diffs) <= 3 and sum(diffs) <= 0.2 * len(diffs)
        else:
            assert records == wire, name
        print(name, "passed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fixture"]:
        fixture(sys.argv[2])
    else:
        main()
