#!/usr/bin/env python3
# Tarnik modification: disable model repository code execution by default.
"""
Teacher-forced full-vocabulary KL divergence, perplexity and Top-1/Top-5 agreement.
Modified by Tarnik Community for validated mixed FP16/FP32 Q4LG comparisons.

Subcommands:
  1. `build-corpus`   : Tokenize a deterministic multi-domain coding/agent/reasoning corpus -> .ids + .meta.json
  2. `dump-bf16-ref`  : Compute exact uncompressed BF16 reference logits from Qwen/Qwen4-35B-A3B (PyTorch) -> .q4lg
  3. `compare`        : Compare .q4lg files using KL(P_reference || P_candidate) in float64
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

Q4LG_MAGIC = 0x474C3451  # "Q4LG"
VOCAB_SIZE = 248320

# Deterministic real-world coding, multi-turn tool-calling, SWE diff, and science reasoning traces
CORPUS_SEQS = [
    # 1. Python algorithmic coding + reasoning
    (
        "coding_algo",
        "<|im_start|>user\nImplement a thread-safe LRU cache in Python with O(1) get/put, TTL expiration, and unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<|thought|>\nLet's design a thread-safe LRU cache with O(1) get and put plus optional TTL per key. "
        "Using a doubly linked list plus a dictionary gives strict O(1) updates, and a threading.RLock guards every mutation. "
        "We should lazily expire keys on get() and also evict expired entries when capacity is reached before dropping the LRU tail.\n</|thought|>\n"
        "```python\nimport threading\nimport time\nfrom dataclasses import dataclass\nfrom typing import Any, Dict, Optional\n\n"
        "@dataclass\nclass _Node:\n    key: Any\n    val: Any\n    expires_at: Optional[float]\n    prev: Optional['_Node'] = None\n    next: Optional['_Node'] = None\n\n"
        "class TTLLRUCache:\n    def __init__(self, capacity: int, default_ttl: Optional[float] = None):\n"
        "        if capacity <= 0:\n            raise ValueError('capacity must be > 0')\n"
        "        self.capacity = capacity\n        self.default_ttl = default_ttl\n        self._map: Dict[Any, _Node] = {}\n"
        "        self._lock = threading.RLock()\n        self._head = _Node(None, None, None)\n        self._tail = _Node(None, None, None)\n"
        "        self._head.next = self._tail\n        self._tail.prev = self._head\n\n"
        "    def _remove(self, node: _Node) -> None:\n        node.prev.next = node.next\n        node.next.prev = node.prev\n\n"
        "    def _add_front(self, node: _Node) -> None:\n        node.next = self._head.next\n        node.prev = self._head\n"
        "        self._head.next.prev = node\n        self._head.next = node\n\n"
        "    def get(self, key: Any, default: Any = None) -> Any:\n        now = time.monotonic()\n        with self._lock:\n"
        "            node = self._map.get(key)\n            if node is None:\n                return default\n"
        "            if node.expires_at is not None and node.expires_at <= now:\n                self._remove(node)\n                del self._map[key]\n                return default\n"
        "            self._remove(node)\n            self._add_front(node)\n            return node.val\n\n"
        "    def put(self, key: Any, val: Any, ttl: Optional[float] = None) -> None:\n        eff_ttl = self.default_ttl if ttl is None else ttl\n"
        "        exp = (time.monotonic() + eff_ttl) if eff_ttl is not None else None\n        with self._lock:\n"
        "            if key in self._map:\n                node = self._map[key]\n                node.val = val\n                node.expires_at = exp\n"
        "                self._remove(node)\n                self._add_front(node)\n                return\n"
        "            if len(self._map) >= self.capacity:\n                lru = self._tail.prev\n                self._remove(lru)\n                del self._map[lru.key]\n"
        "            node = _Node(key, val, exp)\n            self._map[key] = node\n            self._add_front(node)\n```\n<|im_end|>\n"
    ),
    # 2. Multi-turn OpenCode / Qwen4 XML tool-calling trajectory
    (
        "agent_toolcall",
        "<|im_start|>system\nYou are an autonomous coding agent. Use the provided tools carefully.\n"
        "# Tools\n<tools>\n<function>\n<name>read_file</name>\n<description>Read a file slice.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n<parameter><name>start</name><type>integer</type></parameter>\n</parameters>\n</function>\n"
        "<function>\n<name>edit_file</name>\n<description>Replace target text in file.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n<parameter><name>target</name><type>string</type></parameter>\n"
        "<parameter><name>replacement</name><type>string</type></parameter>\n</parameters>\n</function>\n"
        "<function>\n<name>run_tests</name>\n<description>Run pytest on a path.</description>\n"
        "<parameters>\n<parameter><name>path</name><type>string</type></parameter>\n</parameters>\n</function>\n</tools><|im_end|>\n"
        "<|im_start|>user\nFix the off-by-one pagination bug in api/pagination.py and verify with pytest.<|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n<function=read_file>\n<parameter=path>api/pagination.py</parameter>\n<parameter=start>1</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\ndef paginate(items, page, per_page):\n    start = page * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end <= len(items)}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nTwo bugs are visible: `page` is 1-indexed so `start = (page - 1) * per_page`, and `has_next` should be `end < len(items)` so an exact multiple does not claim an empty trailing page.\n"
        "<tool_call>\n<function=edit_file>\n<parameter=path>api/pagination.py</parameter>\n"
        "<parameter=target>    start = page * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end <= len(items)}</parameter>\n"
        "<parameter=replacement>    if page < 1:\n        raise ValueError('page must be >= 1')\n    start = (page - 1) * per_page\n    end = start + per_page\n    return {'items': items[start:end], 'has_next': end < len(items)}</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>Edited api/pagination.py successfully.</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n<function=run_tests>\n<parameter=path>tests/test_pagination.py</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>12 passed in 0.14s</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nFixed both pagination bugs in `api/pagination.py` (1-indexed page offset + strict `end < len(items)` check) and verified all 12 tests pass.<|im_end|>\n"
    ),
    # 3. Systems / CUDA C++ engineering trace
    (
        "cuda_systems",
        "<|im_start|>user\nExplain why coalesced 16x32 tile-major packing improves INT8 Tensor Core GEMV throughput on Ampere and Blackwell GPUs, and write a clean warp-level dot reduction.<|im_end|>\n"
        "<|im_start|>assistant\nIn row-major GGML block layouts, adjacent threads in a warp access strided rows separated by `row_bytes`, which fragments 128-byte L2 cache lines and forces extra memory transactions per mma.sync instruction. "
        "By repacking dense weights once at load time into 16-row by 32-column tile-major slabs aligned to 16 bytes, all 32 lanes in a warp fetch contiguous 128-bit `uint4` words in a single coalesced sector load while keeping the exact dequantization scale and zero-point bits unchanged (zero quantization drift).\n"
        "```cpp\n__device__ __forceinline__ float warp_reduce_sum(float v) {\n"
        "    #pragma unroll\n    for (int off = 16; off > 0; off >>= 1) {\n"
        "        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);\n    }\n    return v;\n}\n"
        "__global__ void fused_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* y, int D, float eps) {\n"
        "    int b = blockIdx.x;\n    float ss = 0.0f;\n"
        "    for (int i = threadIdx.x; i < D; i += blockDim.x) {\n"
        "        float v = __bfloat162float(x[(size_t)b * D + i]);\n        ss += v * v;\n    }\n"
        "    ss = warp_reduce_sum(ss);\n    __shared__ float smem[8];\n"
        "    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;\n    __syncthreads();\n"
        "    if (threadIdx.x < 32) {\n"
        "        float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;\n"
        "        v = warp_reduce_sum(v);\n        if (threadIdx.x == 0) smem[0] = rsqrtf(v / (float)D + eps);\n    }\n"
        "    __syncthreads();\n    float inv = smem[0];\n"
        "    for (int i = threadIdx.x; i < D; i += blockDim.x) {\n"
        "        float v = __bfloat162float(x[(size_t)b * D + i]);\n"
        "        y[(size_t)b * D + i] = __float2bfloat16(v * inv * w[i]);\n    }\n}\n```\n<|im_end|>\n"
    ),
    # 4. Graduate physics & chemistry reasoning trace (GPQA-style)
    (
        "science_reasoning",
        "<|im_start|>user\nA quantum particle of mass m is confined to a 1D infinite square well of width L. At t=0 it is prepared in the normalized superposition psi(x,0) = (1/sqrt(2))*(phi_1(x) + phi_2(x)). Compute the expectation value <x>(t) and determine the oscillation frequency.<|im_end|>\n"
        "<|im_start|>assistant\nFor the infinite square well on [0, L], the stationary eigenstates are phi_n(x) = sqrt(2/L) * sin(n*pi*x/L) with energies E_n = n^2 * pi^2 * hbar^2 / (2 * m * L^2). "
        "At time t, psi(x,t) = (1/sqrt(2)) * (phi_1(x) * exp(-i*E_1*t/hbar) + phi_2(x) * exp(-i*E_2*t/hbar)). "
        "The diagonal matrix elements <phi_1|x|phi_1> = <phi_2|x|phi_2> = L/2 by symmetry around the midpoint L/2. "
        "The off-diagonal dipole matrix element is <phi_1|x|phi_2> = (2/L) * integral_0^L x * sin(pi*x/L) * sin(2*pi*x/L) dx. "
        "Using sin(A)*sin(B) = 0.5*(cos(A-B) - cos(A+B)) and integrating by parts gives <phi_1|x|phi_2> = -16*L / (9*pi^2). "
        "Therefore <x>(t) = L/2 - (16*L / (9*pi^2)) * cos(omega * t), where the angular oscillation frequency is omega = (E_2 - E_1)/hbar = 3 * pi^2 * hbar / (2 * m * L^2), "
        "and the linear frequency is f = omega / (2*pi) = 3 * pi * hbar / (4 * m * L^2) = 3 * h / (8 * m * L^2).<|im_end|>\n"
    ),
]


def cmd_build_corpus(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_ids = tok.encode("assistant", add_special_tokens=False)
    asst_tok_id = asst_ids[0] if asst_ids else 74455

    # Track A: Assistant-response-only spans from multi-domain coding/agent/CUDA/science chats
    # (masks OUT user/system prompt tokens where post-trained chat models had 0 SFT/RL loss!)
    meta = []
    out_ids = Path(args.out_ids)
    out_meta = Path(args.out_ids).with_suffix(".meta.json")
    out_ids.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with open(out_ids, "w", encoding="utf-8") as f:
        for name, text in CORPUS_SEQS:
            ids = tok.encode(text, add_special_tokens=False)
            # Mark positions i where ids[i] predicts ids[i+1] inside an assistant turn
            eval_pos = []
            in_asst = False
            for i in range(len(ids) - 1):
                if i >= 2 and ids[i - 2] == im_start_id and ids[i - 1] == asst_tok_id:
                    in_asst = True
                if ids[i] == im_end_id:
                    in_asst = False
                if in_asst:
                    eval_pos.append(i)
            f.write(",".join(str(x) for x in ids) + "\n")
            meta.append({
                "name": name,
                "track": "assistant_chat",
                "n_tokens": len(ids),
                "ids": ids,
                "eval_positions": eval_pos,
            })
            total += len(ids)

        # Track B: Standard WikiText-2-raw test chunks (8 x 512 = 4,096 tokens, llama.cpp/Unsloth parity!)
        if args.wikitext2:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq
            wp = hf_hub_download(
                "Salesforce/wikitext",
                "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
            tbl = pq.read_table(wp)
            text_all = "\n".join(p for p in tbl["text"].to_pylist() if p and p.strip())
            wt_ids = tok.encode(text_all, add_special_tokens=False)
            chunk_len = 512
            n_chunks = min(args.wt_chunks, len(wt_ids) // chunk_len)
            for ci in range(n_chunks):
                chunk = wt_ids[ci * chunk_len : (ci + 1) * chunk_len]
                f.write(",".join(str(x) for x in chunk) + "\n")
                meta.append({
                    "name": f"wikitext2_{ci}",
                    "track": "wikitext2_raw",
                    "n_tokens": len(chunk),
                    "ids": chunk,
                    "eval_positions": list(range(len(chunk) - 1)),
                })
                total += len(chunk)

    out_meta.write_text(json.dumps({"total_tokens": total, "sequences": meta}, indent=2) + "\n")
    asst_n = sum(len(s["eval_positions"]) for s in meta if s["track"] == "assistant_chat")
    wt_n = sum(len(s["eval_positions"]) for s in meta if s["track"] == "wikitext2_raw")
    print(f"Built KLD corpus: {len(meta)} seqs, {total} tokens (assistant_chat={asst_n}, wikitext2_raw={wt_n}) -> {out_ids}")


def cmd_dump_bf16_ref(args):
    import torch
    from transformers import AutoModelForCausalLM

    meta = json.loads(Path(args.meta).read_text())
    seqs = meta["sequences"]
    total = int(meta["total_tokens"])
    print(f"Loading BF16 reference model {args.model}...", flush=True)
    t0 = time.perf_counter()
    try:
        import transformers.integrations.moe as _tmoe
        _tmoe._DEVICE_STRATEGIES["cuda"] = lambda _dev: (4.8e12, False)
    except Exception:
        pass
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
        use_kernels=False,
    )
    if hasattr(model, "set_experts_implementation"):
        try:
            model.set_experts_implementation("eager")
        except Exception:
            pass
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.1f}s", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<4I", Q4LG_MAGIC, total, VOCAB_SIZE, 16))
        with torch.no_grad():
            for s in seqs:
                ids = torch.tensor([s["ids"]], dtype=torch.long, device=model.device)
                logits = model(input_ids=ids).logits[0]  # [N, V]
                arr = logits.to(torch.float16).cpu().numpy()
                assert arr.shape == (len(s["ids"]), VOCAB_SIZE), f"Shape mismatch: {arr.shape}"
                f.write(arr.tobytes())
                print(f"  dumped {s['name']} ({len(s['ids'])} tok)", flush=True)
    print(f"Wrote BF16 reference logits -> {out_p} ({out_p.stat().st_size / 1e9:.2f} GB)")


def _open_q4lg(stack, path):
    f = stack.enter_context(path.open("rb"))
    header = f.read(16)
    if len(header) != 16:
        raise ValueError(f"{path}: incomplete Q4LG header")
    magic, n, vocab, bits = struct.unpack("<4I", header)
    if magic != Q4LG_MAGIC or not n or vocab not in (VOCAB_SIZE, 262144) or bits not in (16, 32):
        raise ValueError(f"{path}: invalid Q4LG header ({magic:#x}, {n}, {vocab}, {bits})")
    dtype = np.dtype("<f2" if bits == 16 else "<f4")
    if os.fstat(f.fileno()).st_size != 16 + n * vocab * dtype.itemsize:
        raise ValueError(f"{path}: Q4LG file size does not match header")
    return f, dtype, n, vocab


def _targets(meta, n, vocab):
    if not isinstance(meta, dict) or not isinstance(meta.get("sequences"), list):
        raise ValueError("metadata requires a sequences list")
    total = meta.get("total_tokens", n)
    if type(total) is not int or total != n:
        raise ValueError("total_tokens does not match Q4LG rows")
    declared = meta.get("vocab_size", vocab)
    if type(declared) is not int or declared != vocab:
        raise ValueError("metadata vocab_size does not match Q4LG header")
    targets = np.full(n, -1, dtype=np.int64)
    tracks = {}
    offset = 0
    for seq in meta["sequences"]:
        if not isinstance(seq, dict) or not isinstance(seq.get("ids"), list) or not seq["ids"]:
            raise ValueError("each sequence needs a nonempty ids list")
        ids = seq["ids"]
        count = seq.get("n_tokens", len(ids))
        if type(count) is not int or count != len(ids) or offset + count > n:
            raise ValueError("sequence n_tokens or total length mismatch")
        if any(type(token) is not int or not 0 <= token < vocab for token in ids):
            raise ValueError("invalid token ID in metadata")
        track = seq.get("track", "all")
        if not isinstance(track, str) or not track.strip():
            raise ValueError("invalid evaluation track")
        rows = tracks.setdefault(track, [])
        if "eval_positions" in seq and not isinstance(seq["eval_positions"], list):
            raise ValueError("expected a list of eval_positions")
        for i in seq.get("eval_positions", range(count - 1)):
            if type(i) is not int or not 0 <= i < count - 1 or targets[offset + i] != -1:
                raise ValueError("invalid or repeated next-token evaluation position")
            rows.append(offset + i)
            targets[offset + i] = ids[i + 1]
        offset += count
    if offset != n:
        raise ValueError("metadata token count does not match Q4LG rows")
    if not tracks or not all(tracks.values()):
        raise ValueError("no evaluation positions for one or more tracks")
    return targets, tracks


def _read_row(f, dtype, vocab, index):
    row = np.fromfile(f, dtype=dtype, count=vocab)
    if row.size != vocab or not np.isfinite(row).all():
        raise ValueError(f"{f.name}: incomplete or non-finite logits at row {index}")
    return row.astype(np.float64)


def _log_softmax(row):
    shifted = row - row.max()
    return shifted - np.log(np.exp(shifted).sum())


def _kld(ref, cand, log_p, log_q, p):
    # KL = sum(q - p - p*log(q/p)). Each term is nonnegative. Preserve
    # small changes before subtracting the much larger log normalizers.
    d = cand - ref
    if np.ptp(d) < 0.5:
        d -= d.max()
        d -= np.log1p(np.sum(p * np.expm1(d)))
    else:
        d = log_q - log_p
    terms = np.exp(log_q) - p * (1.0 + d)
    small = np.abs(d) < 1e-3
    x = d[small]
    # expm1(x) - x with no subtraction of nearly equal numbers.
    terms[small] = p[small] * x * x * (0.5 + x * (1 / 6 + x / 24))
    return terms.sum()


def _eval_track(name, rows, ref_nll, scores):
    ref_ppl = math.exp(float(ref_nll[rows].mean()))
    print(f"\n=== Track: {name} ({len(rows)} evaluated positions | reference PPL = {ref_ppl:.4f}) ===", flush=True)
    out = {"track": name, "n_positions": len(rows), "ref_ppl": ref_ppl, "quants": []}
    for label, dtype, values in scores:
        kl, nll, top1, top5 = values[rows].T
        ppl = math.exp(float(nll.mean()))
        rec = {
            "label": label,
            "dtype": dtype.name,
            "mean_kld": float(kl.mean()),
            "median_kld": float(np.median(kl)),
            "p99_kld": float(np.percentile(kl, 99)),
            "ppl": ppl,
            "delta_ppl": ppl - ref_ppl,
            "top1_match_pct": round(100.0 * int(top1.sum()) / len(rows), 2),
            "top5_match_pct": round(100.0 * int(top5.sum()) / len(rows), 2),
        }
        out["quants"].append(rec)
        print(
            f"  {label:24s} | mean KLD = {rec['mean_kld']:.8g} (med={rec['median_kld']:.8g}, p99={rec['p99_kld']:.8g}) "
            f"| PPL = {rec['ppl']:.4f} ({rec['delta_ppl']:+.4f}) "
            f"| Top1 = {rec['top1_match_pct']:.2f}% | Top5 = {rec['top5_match_pct']:.2f}%",
            flush=True,
        )
    return out


def _compare(args):
    ref_path = Path(args.ref)
    meta_path = Path(args.meta)
    candidates = {}
    for spec in args.cand:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        if not label.strip() or not path or label in candidates:
            raise ValueError("expected a unique, nonempty label and candidate file")
        if ref_path.samefile(path):
            raise ValueError(f"candidate '{label}' is the reference file itself, KLD self-comparison is invalid")
        candidates[label] = Path(path)
    if args.out:
        out = Path(args.out).resolve()
        if out.exists() and any(out.samefile(path) for path in (ref_path, meta_path, *candidates.values())):
            raise ValueError("--out must not overwrite an input file")

    with ExitStack() as stack:
        ref, ref_type, n, vocab = _open_q4lg(stack, ref_path)
        targets, tracks = _targets(json.loads(meta_path.read_text(encoding="utf-8")), n, vocab)
        files = []
        scores = []
        for label, path in candidates.items():
            f, dtype, n_c, v_c = _open_q4lg(stack, path)
            if (n_c, v_c) != (n, vocab):
                raise ValueError(f"{label}: candidate shape does not match reference")
            files.append(f)
            scores.append((label, dtype, np.empty((n, 4))))
        # Stream all rows once, including masked rows for the finite check.
        # Keep only the scalar metrics used by per-track and combined summaries.
        ref_nll = np.empty(n)
        for i, target in enumerate(targets):
            row = _read_row(ref, ref_type, vocab, i)
            if target >= 0:
                log_p = _log_softmax(row)
                p = np.exp(log_p)
                ref_nll[i] = -log_p[target]
                best = np.argmax(row)
            for f, (_, dtype, values) in zip(files, scores):
                cand = _read_row(f, dtype, vocab, i)
                if target >= 0:
                    log_q = _log_softmax(cand)
                    kl = _kld(row, cand, log_p, log_q, p)
                    # Break ties by lowest ID, consistent with argmax.
                    rank = np.count_nonzero(cand > cand[best]) + np.count_nonzero(cand[:best] == cand[best])
                    values[i] = kl, -log_q[target], rank == 0, rank < 5

    model = getattr(args, "ref_model", None) or ref_path.name
    print(f"Reference: {model} ({ref_type.name}, vocab={vocab})")
    results = {
        "ref_model": model,
        "ref_dtype": ref_type.name,
        "vocab_size": vocab,
        "tracks": {name: _eval_track(name, rows, ref_nll, scores) for name, rows in tracks.items()},
        "combined": _eval_track("combined_masked", np.flatnonzero(targets >= 0), ref_nll, scores),
    }
    if args.out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nSaved KLD summary -> {out}")


def cmd_compare(args):
    try:
        _compare(args)
    except OverflowError:
        raise SystemExit("FAIL: perplexity outside the finite float64 range") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-corpus")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out-ids", required=True)
    b.add_argument("--wikitext2", action="store_true")
    b.add_argument("--wt-chunks", type=int, default=8)

    d = sub.add_parser("dump-bf16-ref")
    d.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    d.add_argument("--meta", required=True)
    d.add_argument("--out", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--meta", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--ref-model", help="Reference source label (default: reference filename)")
    c.add_argument("--cand", nargs="+", required=True, help="label=path.q4lg entries")
    c.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "build-corpus":
        cmd_build_corpus(args)
    elif args.cmd == "dump-bf16-ref":
        cmd_dump_bf16_ref(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
