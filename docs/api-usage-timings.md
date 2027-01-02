# API usage / timings: per-request cache and timing truth

Every completion response reports **per-request** measurements from the engine.
The fields follow the two conventions clients already read: OpenAI's
`prompt_tokens_details.cached_tokens` and llama.cpp server's `timings`
(`cache_n`, `prompt_ms`, ...). Nothing here is estimated from wall time or from
evidence counts; the numbers come from the engine's own bookkeeping for that
request.

## Fields

Where a field goes depends on the API's own spec name for cached prompt tokens:

| API | Cached prompt tokens | Timing block |
|---|---|---|
| `/v1/chat/completions` | `usage.prompt_tokens_details.cached_tokens` | `timings` |
| `/v1/responses` | `usage.input_tokens_details.cached_tokens` | `timings` |
| `/v1/messages` (Anthropic) | `usage.cache_read_input_tokens` | usage only |

`timings` (llama.cpp names, kept alongside the existing
`prefill_tokens_per_second` / `decode_tokens_per_second` / `spec_avg_accept`):

| Key | Meaning |
|---|---|
| `cache_n` | prompt tokens served from the prefix cache (reused) |
| `prompt_n` | prompt tokens actually prefilled |
| `prompt_ms` | engine-side prefill time for this request, milliseconds |
| `predicted_ms` | engine-side decode time for this request, milliseconds |

Invariants:

- `cache_n + prompt_n == usage.prompt_tokens` (`prompt_tokens` is the whole
  prompt; cached tokens are a subset, never added on top, so `total_tokens`
  stays prompt + completion).
- `prompt_ms` uses the same denominator as `prefill_tokens_per_second`
  (`prefill_ms = (prefill_s - vision_encode_s) * 1000`), so
  `prompt_ms * prefill_tokens_per_second / 1000 ≈ prompt_n`. On text-only
  requests the vision term is zero.
- Both are measured **inside the engine for that request**, after the server's
  single engine lock is acquired. Time a request spends queued behind other
  requests is not included: `prompt_ms` is engine performance, so it does not
  drift when concurrency changes.
- The server runs one request at a time against one engine, so each `DONE` line
  and each response's numbers belong to exactly one request.

## Absent vs zero

- A field **is omitted** when the engine did not report it (older binary, or a
  third-party `--engine-cmd`). Clients should fall back to their own estimate
  in that case.
- A field **is 0** when the engine reported an honest zero: a cache miss, or
  `--no-prefix-cache` (the engine reports `reused=0`).

## Multi-phase replies

A reply that takes two engine generations (a thinking budget forced a close, or
the fork's B4 think-resume) does **not** add the phases up for the token counts.
Phase 2 re-prefills the same prompt plus phase-1 output, so summing would count
the prompt twice and could push `cache_n` above `usage.prompt_tokens` (measured:
`cache_n=57344` against a 28925-token prompt).

Instead:

* `cache_n`, `prompt_n` and `prompt_ms` describe the HTTP request's prompt, i.e.
  phase 1. `cache_n + prompt_n == usage.prompt_tokens` and
  `cached_tokens <= prompt_tokens` hold again.
* `predicted_ms` sums the engine decode times when all stages report them. `reprefill_ms` covers subsequent prefill work. Decode throughput counts the tokens after each stage's first token and divides by the corresponding measured decode time. Legacy engines can supply a rate instead of milliseconds.
* For a split or interrupted reply, `phases` counts generations. Each entry in `phase_details` contains `tokens`, `end` (eos, limit, loop_guard or engine_stop), `timed` and available engine durations in milliseconds.
* `timing_complete` indicates whether all generations have decode timing coverage. A loop guard can close generation before DONE. Newer Linux CUDA engines provide optional native cancellation timing during the drain. The server uses it for normal phase rates only when the native token count equals the exposed phase count. When they differ, `phase_details` preserves the native work separately as `native_tokens`, `native_prefill_ms` and `native_decode_ms`, where reported. That phase remains untimed for reply-level rates. Older engines can omit cancellation statistics entirely. `timed_tokens + untimed_tokens + injected_tokens` equals the output count for a completed budgeted request. Injected tokens are the forced thinking closure and optional note.
* When a loop ends with at most one token left, usage still counts all emitted tokens. Chat reports length, Messages reports max_tokens, and Responses reports incomplete. A single-stage response from a legacy four-column `DONE` with no additional diagnostics keeps an empty Responses `timings` object.

## Decode coverage

For Chat and Responses, read `timings` on the synchronous reply or final stream event. Messages keeps its usage-only format. A missing `timing_scope` on an older server means the scope is unknown. In particular, `timing_complete: false` rules out a full speed measurement.

- `full` means all generated stages are covered and at least one decode step was measured. Use `full_decode_tokens_per_second` and, when available, `full_spec_avg_accept` for comparisons.
- `partial` means only some stages contributed to `partial_decode_tokens_per_second` and `partial_spec_avg_accept`. Logs show `decode=n/a tok/s accept=n/a` followed by `decode_partial` and `accept_partial`.
- `unavailable` means there are no usable decode steps. Both sets of scoped rates are omitted. A single token produced by prefill alone has no decode speed.

The legacy Chat fields `decode_tokens_per_second` and `spec_avg_accept` retain their previous values, including partial measurements. Check `timing_scope` before using them. `timing_coverage_pct` is 100 times `timed_tokens / (timed_tokens + untimed_tokens)`, rounded to one decimal place and omitted when the denominator is zero. This is a fraction of generated tokens. It excludes injected tokens and does not estimate elapsed time. For instance, 656 timed tokens, 13,640 untimed tokens and 18 injected tokens give 4.6% coverage. Decode steps exclude the first token of each stage. `predicted_ms` is never extrapolated from a partial measurement.

## Thinking diagnostics

`phase1_limit` is the effective first generation cap after reserving space for an answer. The optional `think_end_reason` reports the observed transition.

- `budget_exhausted` means the model was still thinking at its configured budget limit. There may be too little space left to insert the closing tokens.
- `answer_reserve` means the server closed thinking at a lower cap to leave room for an answer, including when the configured budget exceeded the available room.
- `loop_guard` means the repeating-thought detector fired. A guard can leave too little room for a forced close. Its native timings can still be complete.
- `natural` means the model closed thinking on its own, including at a stage boundary.

`think_budget_exhausted`, `think_loop_guard_hit` and `think_forced_close` distinguish the cause from the insertion of closing tokens. The reason can be absent when thinking is disabled or its ending was not observed. In logs, legacy `think_budget_hit` still means a forced close was inserted. `phase1_hit_max_new` only reports whether the first generation reached its cap. Neither alone establishes budget exhaustion. These diagnostics do not change `finish_reason`, usage or generated text.

## Engine protocol

The server reads the values from the engine's `DONE` line. The first four fields
are unchanged (`DONE <completion_tokens> <prefill_tps> <decode_tps> <avg_accept>`);
newer engines append `key=value` tokens:

```
DONE 128 4983.2 131.0 4.800 reused=4096 prefilled=512 prefill_ms=102.7 decode_ms=977.1
```

An engine that prints only the four positional fields keeps working: the keys
are simply absent, and the server omits the corresponding response fields.

## Request length field on /v1/responses

`max_output_tokens` is the spec name. `max_tokens` is accepted as a
compatibility alias so clients written for the chat API work unchanged; when
both are present the spec field wins, and the alias is validated the same way
(a zero, negative or non-integer value is a 400, never "use the default").

## Truncation and the reasoning item on /v1/responses

A reply cut off by the length limit used to look like a finished one:
`status: "completed"` with `output_text: ""` and nothing else. Both halves are
fixed.

**Status.** When generation stopped because it hit `max_output_tokens` (or the
context limit), the response is now:

```json
{ "status": "incomplete",
  "incomplete_details": {"reason": "max_output_tokens"} }
```

`/v1/chat/completions` already reported `finish_reason: "length"` and
`/v1/messages` already reported `stop_reason: "max_tokens"`; this brings
`/v1/responses` in line. Streaming Responses sends the `response.incomplete`
event instead of `response.completed`, with the same payload shape.

**Reasoning item.** The model thinks inside `<think>…</think>` before answering.
That text is no longer dropped: the response carries a `reasoning` item with the
same text as a summary.

```json
"output": [
  {"id": "rs_…", "type": "reasoning", "status": "completed",
   "summary": [{"type": "summary_text", "text": "…the thinking…"}]},
  {"id": "msg_…", "type": "message", "role": "assistant", "status": "completed",
   "content": [{"type": "output_text", "text": "1, 2, 3, 4, 5", "annotations": []}]}
]
```

Consequences worth knowing:

- A reply truncated **inside** the think block has no visible text, so the
  message item is omitted: `output` is the reasoning item alone, and
  `output_text` is `""`. That is a truthful "ran out of budget while thinking",
  not a silent empty answer.
- Streaming Responses identifies each reasoning, message and function-call item by its output index. Consumers should use the index and item ID when assembling deltas and consult the final snapshot for completion status.
- Reasoning items are always emitted. Consumers must ignore item types they do
  not handle (standard Responses API behaviour); nothing is configurable here,
  matching the chat API's existing `reasoning_content` and the Messages API's
  `thinking` blocks.
