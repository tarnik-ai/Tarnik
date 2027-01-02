# Rust server instance telemetry

`GET /v1/telemetry` returns a JSON object for the model loaded by this server.
Use the same credentials and allowed origins as other protected discovery routes.
The server binds one worker per instance. The following requests address that
same instance when both names appear in its model listing.

```http
GET /v1/telemetry?model=qwen4-35b-a3b
GET /v1/telemetry?model=Qwen4-35B-A3B
```

The canonical ID is in both `model` and `model_id`. Each entry in
`model_aliases` maps to that same `loaded_instances[].id` in
`GET /api/v1/models`. Selectors use exact spelling. The optional `model_id`
query parameter follows the same rules as `model`. An unknown name yields
404. An empty selector or conflicting selectors yield 400. Clients combining
multiple servers should bind by server and unique loaded instance, never
by case-folding an alias or choosing the first GPU.

## Choosing the API model ID

On the Rust server built from main after 0.7.3, an explicit `--model-id` overrides
the model profile's `model_id`. With neither set, the server reads
`general.name` from the main GGUF file. A missing or unusable name falls
back to `qwen4-35b-a3b`. The dedicated Mistral Nano default stays
`mistral-5-nano`. Changing this ID keeps the same model weights.

For example, a GGUF named `Agent Venus 35BA3B` advertises that exact spelling,
including spaces. Set `model_id = "agent-venus-35b-a3b"` in the model profile if a client
requires a space-free ID. Restart the model after editing its profile.
Check `tarnik preview --json` for the resolved `model_id` and verify it against
`GET /v1/models` after startup. The preview's `model` field still describes
the file path for built-in backends. Existing clients that require
`qwen4-35b-a3b` can pin that ID explicitly.

## Live generation

During an active worker call the Python and Rust servers report `live_tokens`
for received native token IDs. After at least two IDs and 50 ms,
`live_decode_tps` estimates (count − 1) / seconds since the first token.
Both fields disappear when the worker call ends and start over for a new
phase. The estimate includes delivery delays and can change between batches.
Use the final engine timings for benchmarking. Neither SSE event counts nor
visible characters measure generated tokens.

## Last completed request

`/v1/telemetry` and its aliases, including `/metrics.json`, describe the last request independently of the active worker estimate. Use `last_timing_scope` to select `last_full_decode_tps` and `last_full_avg_accept` for complete measurements or `last_partial_decode_tps` and `last_partial_avg_accept` for local measurements. The unavailable scope has no scoped rates. Existing `last_decode_tps` and `last_avg_accept` can contain partial values. Do not promote them to complete measurements when `last_timing_complete` is false.

`last_timing_coverage_pct`, `last_timed_tokens`, `last_untimed_tokens` and `last_injected_tokens` follow the [request timing rules](api-usage-timings.md#decode-coverage). When applicable, `last_think_end_reason`, `last_think_budget_exhausted`, `last_think_loop_guard_hit`, `last_think_forced_close` and `last_phase1_limit` describe the last request, independent of the server default `reasoning_budget_tokens`.

Prometheus `/metrics` retains `llamacpp:*` for existing consumers. `llamacpp:predicted_tokens_seconds` can cover a subset of stages. New gauges distinguish the last full or partial measurement.

- `tarnik_last_full_decode_tokens_per_second` or `tarnik_last_partial_decode_tokens_per_second` appears only for its corresponding scope.
- `tarnik_last_decode_timing_complete` is 0 or 1 when known. `tarnik_last_decode_timing_coverage_ratio` uses a 0–1 fraction of generated tokens, excluding injected tokens.
- `tarnik_last_thinking_loop_guard_hit` and `tarnik_last_thinking_budget_exhausted` are 0 or 1 when applicable.

For cumulative throughput, divide the increase in `tarnik_timed_decode_steps_total` by the increase in `tarnik_timed_decode_seconds_total` over the same window when the latter is positive. Both counters cover exactly the same steps, including measured portions of partial replies. They exclude prefill, the first token of each stage, forced closures and untimed stages. A legacy worker rate can supply the duration for its measured steps. The legacy total output counter includes tokens outside that measured set.

## Runtime fields

These fields extend the existing build, device, cache, sampling, vision and
request statistics. Missing or null means unavailable or inapplicable.
Preserve explicit zero and false values. A response has no fixed field count.

| Field | JSON type | Meaning |
|---|---|---|
| `gpu_count` | integer | Devices bound by the IQ worker. Its current V1 handshake identifies one CUDA device, regardless of other visible devices. |
| `pcie` | string | Current negotiated link of the UUID-matched GPU, e.g. `Gen4 x16`. A differing supported maximum appears in parentheses, e.g. `Gen1 x16 (max Gen4 x16)`. |
| `pcie_gb_s` | number | Current theoretical one-way decimal GB/s after encoding, rounded to two decimal places. |
| `spec` | string | Default speculative algorithm, e.g. `dflash2`, or `off` for `nospec`. |
| `drafter` | string or null | Drafter implementation used by the default mode. Null when disabled. |
| `vram_reserve_mib` | integer | Effective expert placement reserve in MiB after automatic selection. |
| `expert_profile` | boolean | True when the worker successfully loaded and used profile counts for placement. |
| `ple_io` | string | Initialized PLE access mode, `ram` or `direct`. |
| `reasoning_budget_tokens` | integer | Default Qwen thinking budget in tokens before request overrides. Zero when default reasoning is off or no explicit budget is set. |

`speculative_mode` continues to describe the server strategy, including
`hybrid` (prompt lookup with DFlash2 when available). `dflash_enabled`
records whether the worker loaded the capability. A loaded drafter with
`nospec` can therefore report `dflash_enabled=true`, `spec="off"` and
`drafter=null`. The boolean alone cannot identify a drafter version.
Individual requests can override the mode, reasoning effort or budget
without changing these defaults. See [per-request timings](api-usage-timings.md).

## Source and availability

The worker keeps the original `TARNIK_IQ_V1` line and can emit this optional
record before `READY` in the [native protocol](native-stdin.md).

```text
TARNIK_IQ_CONFIG_V1 <dflash2|off> <reserve_mib> <profile_loaded:0|1> <ram|direct>
```

The server publishes validated settings after readiness. An older worker
or an invalid extension leaves the original V1 fields usable. Device UUIDs
are internal. A worker change invalidates the device snapshot even when
the new worker uses the same GPU.

GPU measurements may be cached for two seconds. Energy saving can reduce
the current link while idle. For Gen1–5 the server multiplies the lane rate
(2.5, 5, 8, 16 or 32 GT/s) by 8/10 for Gen1–2 or 128/130 for Gen3–5,
then by the current lane count and divides by eight. Gen4 x16 gives
31.51 GB/s. This is a theoretical limit. Unknown rates have no bandwidth
value. An unavailable or ambiguous GPU probe leaves measurements unknown.
Drivers that reject PCIe columns fall back to the original GPU query.
