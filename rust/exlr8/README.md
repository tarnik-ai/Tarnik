# Tarnik EXLR8 CPU reference

This Rust 2021 library reads selected EXLR8 v4 projections on CPU. It also
provides offline Qwen4 and Mistral 5 Nano text references. No models,
weights or upstream implementations are included.

## Scope

* `Manifest::parse` validates the expert subset of v4 JSON releases with `uniform`, `per_projection` or `per_expert` mixing. It accepts scalar widths and flat arrays of one width per expert. Gate, up and down are selected independently, including nonconsecutive layer IDs and a separate shared hidden dimension.
* `Encoding::new(book, twice_k)` uses integer half-bit units. For example, K1.5 is 3. It supports `mul1-f16` at integer K1 through K6 and `pmul1x-f16` at half steps from K0.5 through K6. `decode_tile` returns an unrotated 16 × 16 f32 tile in input-by-output order.
* `Shard::open` checks the header and declared tensor extents for `exlr8-v4`. Width files require a 64 KiB header. An `exlr8-trellis-v4` index may use a shorter header with contiguous side data. By default, `Matrix::matvec` reads the selected metadata rows and a single 128-channel compressed unit at a time. It checks the projection, codebook suffix and declared multipliers, absolute offsets, lengths and per-unit XXH64, then applies both diagonal scales and both normalized 128-point Hadamard transforms. The caller's output changes only after a successful multiply.

Use `manifest.matrix(layer, Expert::Routed(id), Projection::Up)?` or select `Expert::Shared`. Its `encoding().tag()` identifies the required width shard. Pass the two opened shards, an input slice and a mutable output slice to `matrix.matvec`. Their lengths must match `matrix.shape()`. Supply files from one verified release. The reader compares a shard's set ID when present. Per-unit checksums do not authenticate a release or cover all metadata.

`Matrix::pack` reads a single verified projection into owned buffers for
[the native operator](../../csrc/exlr8_projection.cuh). Its `input_scale` and
`output_scale` map to `suh` and `svh`. It preserves unit strides, zeroes
padding and discards all output on a checksum or range error. Keep buffers
alive until any asynchronous copy and kernel finish. The streaming CPU
multiply uses the same validation and does not allocate a packed projection.

## Optional CPU parallelism

From this crate, build a second binary to compare against the default
single-threaded math on the same files and token IDs.

```sh
cargo build --release --locked --features parallel --target-dir ../target/parallel \
  --example qwen4_text --example nano_text
printf '[17,29]' | RAYON_NUM_THREADS=4 ../target/parallel/release/examples/qwen4_text \
  "$MODEL" --profile v3-32g --logits-out parallel.f32
```

The optional feature splits dense rows and 128-channel trellis outputs among
Rayon workers. Reads and checksums stay on the calling thread. Each output
keeps the original input order. Compare the complete logit files with `cmp`.
The Rust expert operator reports `rust-cpu-parallel` with this feature.
The native expert option still selects its own operator.

The default reads one trellis unit at a time. Parallel builds batch up to
2 MiB of trellis codes or 1 MiB of floating-point rows per projection, with
a minimum of one unit or row. Choose the thread count for the local machine.
More threads can increase total CPU time and memory traffic.

## Reproduction

With dependencies cached, run these commands from this crate. If integrated in a workspace, use the workspace lockfile.

```sh
cargo test --locked --offline --all-targets
cargo test --locked --offline --release --test projection -- --ignored --skip projection_parity --nocapture
bash ../../tests/check_exlr8_tiles.sh --cpu-only
cargo run --locked --offline --example inspect -- /path/to/exlr8-manifest-*.json
cargo run --locked --offline --example inspect -- --experts /path/to/experts /path/to/exlr8-manifest-*.json
```

Tests compare both complete integer tables and three tile hash prefixes with the [published vectors](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#L341-L359). Additional full hashes come from a separate bitstring implementation with the same synthetic byte sequence. A direct f64 matrix product over decoded tiles and explicit Sylvester entries checks five projection cases. The optional timer reports nine warm single-threaded in-memory multiplies after one warmup. It includes integrity checks and scale transforms and excludes shard opening, disk I/O and model inference.

The shell test sends Rust-validated projections to a C++17 CPU probe and
checks the same cases through the optional in-process bridge below. With
no flags it also compiles CUDA objects for SM 80, 86, 89, 90, 100 and 120.
Only `--gpu` runs on a device. Successful compilation alone establishes
neither device correctness nor performance.

`inspect --experts DIR` calls `Manifest::open_experts` for each layer. It
requires the selected index and widths under the standard
`exlr8-layer-LLL.TAG.safetensors` names and checks every selected projection
shape and encoding against the local headers. No tensor bytes are read.
Validate a release's file hashes separately before using the payloads.

## Optional native expert projections

Both text examples default to the streaming Rust multiply. Build with
`native-projection` and pass `--native-projection` to use the linked operator.
With no CUDA SM set, the operator uses C++17 on the CPU. Use separate target
directories for comparisons and keep running workers on the same binary.

From this crate, build the host comparison first.

```sh
unset TARNIK_EXLR8_CUDA_SM
cargo build --locked --offline --release --features native-projection \
  --target-dir ../target/cpp --example qwen4_text --example nano_text
printf '[17]' | ../target/cpp/release/examples/qwen4_text "$MODEL" --native-projection
```

For an offline CUDA build, set `NVCC` and `CXX` to a compatible toolchain.
Set `TARNIK_EXLR8_CUDA_SM` to one of 80, 86, 89, 90, 100 or 120. The
following command only compiles and links.

```sh
TARNIK_EXLR8_CUDA_SM=86 cargo build --locked --offline --release \
  --features native-projection --target-dir ../target/sm86 \
  --example qwen4_text --example nano_text
```

On an available matching device, run
`TARNIK_EXLR8_CUDA_SM=86 bash ../../tests/check_exlr8_tiles.sh --gpu "$NVCC"`
before trying a model. For the same inputs, compare both the generated IDs
and the complete `--logits-out` vectors from the default and native commands.
The JSON field `expert_projection` identifies the operator. The native path
uses fused multiply-add, so bitwise equality with Rust is not expected.

`Manifest::with_projector` supplies a checked `PackedProjection` and borrowed
input and output slices per expert matrix. The CUDA examples reuse one
device buffer within a single CLI invocation on one thread and device.
It grows to the largest projection so far and is released at exit. Each
call still copies codes, activations and scales, launches one projection
and reads back its result synchronously. Standalone calls free their own
buffer. A checksum failure prevents the call. Any operator error or nonfinite
result discards the output. No fallback is implicit. Remove the runtime
flag to switch back to Rust. The dense path, routing and state remain on CPU.
This path is for numerical validation. Device execution, performance and
model quality remain unverified.

## Qwen4-35B-A3B CPU expert block

`Manifest::swiglu` computes one unweighted `down(SiLU(gate(x)) * up(x))`.
It reuses `Matrix::matvec` for each projection with a shared index and
a `BTreeMap<Encoding, Shard<_>>` of open width files for that layer.
The [v3-24g and v3-32g profiles](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/manifests)
select widths per projection. Gate and up can differ in v3-24g.
Their EXLR8 expert maps cover only routed projections.

`qwen4::mix(&manifest, layer, &mut index, &mut codes, inputs)` uses the
[Qwen4 text geometry](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)
of 2048 hidden and 512 intermediate values. For one token, pass a
`qwen4::Inputs` containing the mixed hidden state, 256 raw router logits,
the dense shared expert output and its raw gate dot product.
[`qwen4::route` follows the IQ router](https://github.com/chenwainuo/qwen4_fast/blob/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5/csrc/kernels_iq_sm86.cuh#L923-L1070)
by selecting eight softmax probabilities, preferring lower IDs for ties
and renormalizing the eight weights. The [block result](https://github.com/chenwainuo/qwen4_fast/blob/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5/csrc/kernels_iq_w4.cuh#L1474-L1501)
sums the weighted down outputs and adds the shared vector times the
sigmoid of its gate.

For the two profiles above, `qwen4::DenseLayer` reads the five BF16 matrices
for one layer from the [selected override](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/dense)
under `dense/v3-healed-{24g,32g}/exlr8-dense.safetensors`. A missing override
is an error. Reuse the layer for successive 2048-value mixed hidden states.
It computes the [router, shared SwiGLU and gate](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L643-L738)
and passes them to `qwen4::mix`. Packed projections elsewhere in that file,
IQ activation requantization and residual injection are outside this CPU path.

```rust
let mut files = manifest.open_experts(&root.join("experts"), layer)?;
let dense = qwen4::DenseLayer::open(root, &manifest, layer)?;
let output = dense.mix(&mut files.index, &mut files.codes, hidden)?;
```

```sh
cargo test --locked --offline --release --test projection ffn:: -- --nocapture
cargo test --locked --offline --release --test projection ffn::measure_ffn -- --exact --ignored --nocapture
```

The tests use sparse synthetic files at the stated dimensions and compare
with dense f64 products over the same decoded tiles. The optional timer measures
a warm single CPU thread and excludes shard opening and dense input preparation.

### Qwen4 v3 vocabulary

`qwen4::Vocab::open(root, &manifest)` opens the [selected vocabulary file](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/dense)
at `dense/v3-healed-{24g,32g}/exlr8-vocab.safetensors`. This release labels the
container `exlr8-v2` and includes v4 `matrices` descriptions. The generic
[Python loader](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/loader/exlr8.py#L635-L642)
rejects this combination. This entry point checks the two exact layouts
and matches nonzero [legacy record fields](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/frontend/exlr8/src/format.rs#L40-L100)
to the descriptions.

* `vocab.embedding(token_id)` returns 2048 f32 values from one E4M3FN row
  multiplied by its f32 scale. The caller handles stream expansion.
* `vocab.logits(&mixed)` takes 2048 final mixed values and returns 248320
  logits in token ID order. The 32g profile streams the [INT8 g32 head](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#L492-L508)
  with one fp16 scale per 32 inputs and f64 accumulation. The 24g profile
  uses K6 `mul1-f16`, its own signed scales and 128-channel rotations.

Both methods check [XXH64 over each accessed 128-row block](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#L470-L474)
before decoding. Run `cargo test --locked --offline --release --test qwen_vocab`
for full-dimensional synthetic coverage. The layout was checked against the
published JSON header. Validation with actual model payloads remains pending.

## Offline Qwen4 v3 text reference

`qwen4::Qwen4::open(root, manifest)` runs one unpadded sequence using the
[v3-32g or v3-24g profile](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/manifests).
The [40-layer text stack](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1511-L1592)
combines four residual streams, [BF16 PLE](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L941-L986)
at zero-based layer 1, 30 gated DeltaNet layers, ten full attention layers
and 40 MoE blocks. The shared and routed branches consume the same mixed input.
A final mixer feeds the selected vocabulary head.

| Profile | Routed experts | Dense projections | Vocabulary head |
| --- | --- | --- | --- |
| `v3-32g` (default) | K5/K6 `mul1-f16` | BF16 | INT8 g32 |
| `v3-24g` | K3/K4/K4.5 `pmul1x-f16` | BF16, 194 INT8 g32, 60 K5 and 50 K6 | K6 `mul1-f16` |

The 24g override stores output-sharded K5/K6 projections and input-sharded
K6 projections in different block orders. The reader checks the selected
layout, matrix records and per-block hashes before using compressed data.
Profile names identify releases. They do not establish memory requirements.

The [attention selector](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1111-L1201)
retains up to 512 complete groups of four plus the unfinished tail. It ranks
real-valued scores, favors earlier groups on ties and accumulates attention
in sequence order. All older keys and values stay available for later queries.
The first pruning decision occurs at token 2052. The CPU reference uses f32
state, unquantized QSA scores and the model's exact-zero PLE gate of 0.5.
The IQ engine can differ on score quantization, ties and rounding.

Use an authorized local copy of the [same revision](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac).
Verify the selected payloads against the release hashes and keep them unchanged.
Set `MODEL` to the directory with `config.json`, `manifests/`, `dense/`,
`experts/` and `ple/bf16/`. The example checks the exact config and manifest
digests. Input is a JSON array of text token IDs. In this raw-ID mode greedy
decoding always emits the requested number of tokens. Use a new output path.

```sh
cargo build --offline --locked --release --example qwen4_text
printf '[17,29,41,53]\n' | cargo run --offline --locked --release --example qwen4_text -- \
    "$MODEL" --max-new-tokens 1 --logits-out next.f32
TARNIK_QWEN4_DIR="$MODEL" cargo test --offline --locked --release --example qwen4_text -- --ignored
```

For the 24g release, add `--profile v3-24g` to the example command after
`"$MODEL"` and set `TARNIK_QWEN4_PROFILE=v3-24g` for the ignored test. The
same flag selects the matching files for the stdin worker below.

`prefill(&ids)` appends the prompt and returns 248320 next-token logits for its
final position. `step(id)` advances a single token. A failed call or `reset()`
clears all sequence state. Replay the full input after correcting an error.
The example exports the last logits as little-endian f32, reporting their
SHA256, the selected IDs and scores. It rereads weights for every token.
Tests use synthetic data. Real weights, quality, vision, speculative decoding
and accelerator execution remain unverified for this path.

### Connect the Qwen4 CPU reference to the shared server

This optional worker keeps the model files open across requests. It handles
greedy, text-only `GEN nospec` and `QUIT` on stdin. By default each generation
starts with an empty prefix. The worker uses the same 16-token context reserve
as the CUDA worker. Sampling, draft decoding, media and in-flight cancel
acknowledgements are unavailable. The server may recycle the child on an
interrupted request. A single request can take minutes on CPU. Set the Qwen
context limit with `--max-seq` **inside** the `--engine-cmd` string. A server
`--max-seq` does not override this custom Qwen command. The server checks
the EXLR8 model family at worker startup and on restart. For a Nano worker
use [Nano text chat](../README.md#mistral-5-nano-text-chat).

For one trusted conversation, either CPU worker accepts `--reuse-prefix`
inside the `--engine-cmd` string, alongside `--serve-stdin`. The worker
keeps the consumed token IDs (including generated tokens fed back), live
model state and the next greedy prediction. Send the full prompt each time.
If it starts with all retained IDs, only the suffix runs through prefill.
An exact hit reports `prefilled=0` and `prefill_ms=0`. A shorter or divergent
prompt starts over. The last emitted token has yet to be consumed.
Keep model files unchanged and stop the worker to discard the state. Reuse
is process-wide with observable hit counts and timing. Leave it off for
independent clients.

From the repository root, set `MODEL` as above and set `TOKENIZER` to
the matching local Qwen4 directory with `tokenizer.json` and
`chat_template.jinja`. Run the [shared server](../README.md) in the foreground.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --offline --release -p tarnik-server
cargo build --manifest-path rust/Cargo.toml --locked --offline --release -p tarnik-exlr8 --example qwen4_text
worker="$PWD/rust/target/release/examples/qwen4_text"
rust/target/release/tarnik-server --host 127.0.0.1 --port 18080 \
  --model-id qwen4-exlr8-cpu --tokenizer "$TOKENIZER" --mode nospec \
  --no-sampling --reasoning-effort off --prefix-cache-slots 0 \
  --engine-cmd "\"$worker\" \"$MODEL\" --serve-stdin --max-seq 256"
```

In another terminal, check the engine version and send a one-token probe.
The example uses a short context and generation limit to bound CPU work.

```sh
curl -fsS http://127.0.0.1:18080/version
curl -fsS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off","temperature":0,"max_tokens":1}'
```

## Full-vocabulary comparisons

Both text examples accept `--dump-logits FILE` with a local corpus metadata
JSON document on stdin. Use the same tokenizer, input IDs, sequence order
and evaluation mask for every run of a given model. For Qwen4, use the
`.meta.json` from [eval_kld.py](../../tools/eval_kld.py) or a small fixture
such as `{"vocab_size":248320,"sequences":[{"ids":[17,29,41]}]}`.
Nano needs its own Tekken corpus with vocabulary size 262144.

The example forces each input token, including stop IDs, and writes one
full row of next-token logits per position, including the last row of each
sequence. Every sequence starts with an empty prefix. The file appears only
after all rows succeed. Use a new filename. Each row needs about 1 MiB on
disk. Generation flags, `--ids` and stdin worker mode are unavailable here.

Run from the repository root with the verified local files and an independent
reference dump for the same inputs. The comparison requires Python and NumPy.

```sh
cargo build --manifest-path rust/Cargo.toml --release --locked --offline \
  -p tarnik-exlr8 --example qwen4_text --example nano_text
out=$(mktemp -d)
rust/target/release/examples/qwen4_text "$QWEN_MODEL" --profile v3-32g \
  --dump-logits "$out/qwen.q4lg" < "$QWEN_META"
python3 tools/eval_kld.py compare --meta "$QWEN_META" --ref "$QWEN_REFERENCE" \
  --cand rust="$out/qwen.q4lg" --out "$out/qwen.json"
rust/target/release/examples/nano_text "$NANO_MODEL" "$NANO_PROFILE" \
  --dump-logits "$out/nano.q4lg" < "$NANO_META"
python3 tools/eval_kld.py compare --meta "$NANO_META" --ref "$NANO_REFERENCE" \
  --cand rust="$out/nano.q4lg" --out "$out/nano.json"
```

The Q4LG header is `Q4LG` followed by three little-endian u32 values giving
the row count, vocabulary size and bits per logit. Payloads are row-major
little-endian floats. The Rust examples write 32-bit values. The comparison
also accepts existing 16-bit dumps, checks all rows for finite values and
scores position `i` against token `i+1` within its sequence. Optional
`eval_positions` lists select the scored rows. KL is computed in float64
from reference to candidate. `--ref-model` is a report label. Record the
model revision and corpus hash separately because Q4LG stores neither.

## Mistral 5 Nano metadata and CPU routing

`mistral5::Layout::from_params` checks selected text architecture fields in
[params.json](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/blob/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/params.json).
The 72 sublayers include 32 GDP mixers, eight sparse MQA mixers, four dense
FFNs and 28 routed FFNs. A routed `E` uses the [preceding mixer's
ID](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/mod.rs#L75-L127).
`Layout::check_experts` checks these IDs, the two projections, routed
768 ↔ 4096 and shared 3072 ↔ 4096 dimensions, and allowed codebooks.
These library checks establish structural compatibility only.

The example additionally matches the exact parameter and profile bytes to
[six published JSON profiles](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/blob/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/SHA256SUMS).
It rejects unrecognized files, including reformatted copies. Provide local
metadata only. An optional third file supplies one token's routing input.
Run the example below from `rust/exlr8` with the dependencies cached.

```sh
route=$(mktemp)
python3 - > "$route" <<'PY'
import json
print(json.dumps(dict(layer=5, logits=[0.0]*512, score_bias=[0.0]*511+[0.25])))
PY
cargo run --locked --offline --example check_mistral5 -- \
  /path/to/params.json /path/to/manifests/exlr8-manifest-bit250.json "$route"
```

The JSON output lists the index and expected up/down filenames for ten
selected experts and the shared expert. Shapes are input first. Use the
layer and expert IDs with `Manifest::matrix` to select each projection.
The checker distinguishes model, format, compatibility, release identity
and routing errors. It never opens binary shards.

`mistral5::route` starts at the [shortcut router
logits](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L201-L257).
It ranks the sigmoid scores plus score bias. The selected original scores
are normalized to sum to [3.16](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/mod.rs#L173-L210).
The CPU reference chooses lower IDs first on ties and rejects non-finite
inputs and zero normalization mass. GPU tie order is unverified.

### Sparse selection and MQA

`mistral5::sparse_index_row` takes one [projected index query, normalized
keys and unscaled signed head weights](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L416-L457).
The four 128-wide heads [score each visible key](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/kimi_k31.rs#L778-L798)
in f32 by summing `max(dot(q[h], key), 0) * (weight[h] / sqrt(512))`.
Pass the absolute position for either prefill or decode. Up to 2048 valid
indices are returned in [decreasing score order, ties by lower position](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/ir/graph/src/node.rs#L589-L593).
Padding is omitted. Active inputs and scores must be finite.

`mistral5::sparse_mqa_row` computes one text position from already projected
and dequantized queries [16, 256], shared keys and values [positions, 256],
and 1–2048 unique absolute KV indices such as those from `sparse_index_row`. The
[NoPE parameters](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/params.json)
and [public attention path](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L461-L533)
give the shared KV geometry, causal mask and 1/16 score scale. Future rows
are masked. The current row is eligible. The CPU reference accumulates a
stable softmax in f64 and returns fp32 heads before the output projection.
Run `cargo test --locked --offline --test mistral5_attention` from this crate
to compare synthetic prefill and decode rows with a dense masked reference.

For a `Sublayer::SparseMqa(id)` callback, use a fresh `MqaCache::default()`
per layer and sequence. Its `step(position, x, weights)` accepts the normalized
mixer input and dequantized row-major [input, output] matrices. It performs
the [main and index projections](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L413-L533),
including separate LayerNorm for the index query input and projected key.
It includes the current position in the causal prefix, applies the output
projection and advances only on success. Cache entries are f32. The reference
omits FP8 rounding and tree masking.

### Gated DeltaProduct

`mistral5::gdp_head_step` updates one 128 × 64 state for one token and one of
24 heads. The input carries convolved, SiLU-activated queries, keys and
values and unactivated gates. The [reference recurrence](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/ir/interp/src/cpu_tree.rs#L168-L300)
decays the state once and applies three rank-one corrections in order.
Run `cargo test --locked --offline --test mistral5 gdp::` for a comparison
against explicit f64 matrix products.

For a `Sublayer::Gdp(id)` callback in `Layout::wide_row`, pass the normalized
3072-value readout directly to `mistral5::gdp_row(&mut state, x, weights)`.
Supply a fresh `GdpState::default()` per GDP layer and sequence, advancing
once per token in order. A failed GDP call leaves that layer unchanged.
The caller supplies [dequantized matrices and vectors](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L260-L289)
in input-first order and [four taps](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/ir/interp/src/cpu.rs#L379-L428)
per Q/K/V channel, oldest first. Six dense projections feed the causal
convolutions, output gates, update rates and decay. The 24 heads each run
three updates before their gated, normalized outputs are concatenated
and [projected back to 3072 values](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L307-L393).
Dense products accumulate in f64 and round to f32. Convolution and the
existing `gdp_head_step` use f32. This CPU reference covers individual
ordered tokens. It assumes no particular checkpoint storage, GPU rounding,
tree verification or duplicate-position handling.

### Mistral 5 Nano plain tensors

Open a verified file from the [published dense directory](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/tree/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/dense) with `DenseShard::open(file)`.
The v4 headers for `exlr8-dense.safetensors` and `exlr8-vocab.safetensors`
span 192 and 64 KiB respectively. The reader validates tensor ranges, names
and shapes and returns the requested BF16 or F32 values as finite f32.

- `dense.read_f32("layers.5.router_biases", &[512])` reads the score biases.
- `dense.read_transposed_f32("layers.5.gate.weight", [512, 3072])` converts
  the stored [out, in] matrix to [in, out] for the CPU router.
- `vocab.read_rows_f32("tok_embeddings.weight", [262144, 3072], 7..8)`
  reads one embedding. Use the same full shape for rows of `output.weight`.

All shapes describe storage order. The reader never applies [runtime FP8
quantization](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/nemochonk/config)
or combines a BF16 projection with its separate `qscale_weight` tensor.
Use the separate Qwen4 entry point above for its BF16 MoE matrices.
Release checksums remain the caller's responsibility.
Run `cargo test --locked --offline --test dense` for synthetic data checks.

### Mistral 5 Nano latent expert FFN

`mistral5::ffn` returns one 3072-value update before the residual write.
Pass `FfnInputs` with the normalized [pre-mixer shortcut and post-mixer FFN input](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/mod.rs#L354-L421),
the dequantized router, score bias, latent down and up projections and RMSNorm
gain. Dense matrices use row-major [input, output] order.
The callback fills an unweighted up or down projection for each expert.

Following the [Nano expert block](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L95-L257),
the shortcut supplies both the router and the 768-value latent vector.
Ten routed experts and one independent 3072-wide shared expert each use
4096 intermediate values with `max(0, 16 tanh(x / 16))²`. The routed sum
passes through [weighted RMSNorm](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/rules/rows/src/norm/rms_norm.rs#L10-L36)
with epsilon 1e-5 and the up projection before adding the shared output.

`layout.exlr8_ffn(&manifest, layer, &mut index, &mut codes, inputs)` binds
the same math to `Matrix::matvec` with one layer index and a
`BTreeMap<Encoding, Shard<_>>` of width files, including shared K6.
The reference uses f64 accumulation for the supplied dense matrices and
latent mix. Dense weight loading, stream readouts and device rounding
remain outside this API. Run `cargo test --locked --offline --test mistral5 ffn::`
to check the synthetic model math and errors. No model files are required.

### Three residual streams and dense FFNs

`layout.sublayers()` lists 72 updates in execution order. Each `Sublayer`
carries the [source ID for its weights](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/frontend/bundle/moe/src/family/mistral5.rs#L414-L488).
A dense FFN uses its own sublayer ID. A routed FFN uses the preceding mixer's ID.

`layout.wide_row(embedding, connections, final_read, update)` accepts one
3072-value embedding, an ordered `Connection` per sublayer and a final
`Readout`. It validates all connections before calling the first mixer.
The [three streams](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L27-L91)
start as copies of the embedding. Independent sigmoid weights mix them before
RMSNorm. Writes keep `1 - 0.1 sigmoid(-retention_logit)` of each stream and
add `2 sigmoid(write_logit)` times the update.

The callback receives a `Sublayer`, its normalized input and an optional
shortcut. A routed FFN gets its [shortcut before the mixer writes](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/mod.rs#L354-L426)
and its ordinary input afterwards. Return 3072 values after the output
projection. For dense steps, `dense_ffn(x, w1, w2)` applies the
[clamped squared ReLU block](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L93-L116)
with dequantized row-major matrices [3072, 12288] and [12288, 3072].
The result of `wide_row` is the [normalized readout before the vocabulary head](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/mod.rs#L428-L455).
Mixer state, projected inputs, output weights and vocabulary projection remain
the caller's responsibility.

Run `cargo test --locked --offline --release --test mistral5 residual:: -- --nocapture`
for the synthetic order, error and numeric checks. The dense test uses two
sparse matrices in full-size f32 buffers totaling 288 MiB.

## Offline Nano text reference

`mistral5::Nano::open(root, layout, manifest)` opens the two plain tensor
files and all required expert shards. `prefill(&ids)` advances the prefix and
returns all 262144 next-token logits for its final position. `step(id)`
advances by one token. Use `reset()` between independent conversations.
On any read or computation error the model clears its prefix. Fix the cause
and replay the full input.

The reference rereads weights for each token. GDP, dense FFNs and the
vocabulary head consume output rows in batches of up to 128 KiB, preserving
the input order of the f64 sums. The other projections still use transposed
matrices. Stored BF16 weights feed f32 mixer state. FP8 execution and device
rounding are outside this reference.

Use an authorized local copy of the [pinned release](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/tree/413fc8f7e2d50b6a7f0bf452a5687b2116e28690).
Verify the selected files against that release's SHA256SUMS before testing.
Keep the directory unchanged for the entire run. The example checks the
params and manifest digests and, in chat mode, the Tekken digest. It reads
local files only. The selected model and tokenizer licenses apply separately.

From this crate, set `MODEL` to the directory containing `params.json`,
`manifests/`, `dense/`, `experts/` and, for chat, `tekken.json`.

```sh
profile="$MODEL/manifests/exlr8-manifest-k1p5.json"
printf '%s' '[17,29]' | cargo run --release --locked --offline --example nano_text -- \
  "$MODEL" "$profile" --ids --max-new-tokens 2
printf '%s' '{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"}' | \
  cargo run --release --locked --offline --example nano_text -- \
  "$MODEL" "$profile" --max-new-tokens 1
```

Both modes select the largest logit, breaking ties by lower ID. The JSON
reports generated IDs, selected logits and a SHA-256 of the last complete
logit vector. `--logits-out FILE` writes those f32 values in little-endian
order to a new file. Raw ID mode runs a fixed count without assuming any
special IDs. Chat mode uses [Tekken v15 text prompts](../tekken/README.md)
and stops on EOS. The raw ID and stdin modes require no tokenizer file.

The persistent worker accepts the same text-only `GEN nospec` requests
as the Qwen4 reference. It uses Nano's 262144-entry vocabulary and EOS
ID 2 by default. The worker returns stop IDs in the generated stream and
clears the sequence after every request unless
[`--reuse-prefix`](#connect-the-qwen4-cpu-reference-to-the-shared-server)
is enabled. Use raw token IDs prepared for
the selected Nano checkpoint or connect the worker to the
[shared HTTP server](../README.md#mistral-5-nano-text-chat).

```sh
printf 'GEN nospec 1 - 17,29\nQUIT\n' | \
  cargo run --release --locked --offline --example nano_text -- \
  "$MODEL" "$profile" --serve-stdin --max-seq 256
```

For a full prefill, cached step and reset comparison, set the two variables
explicitly. This ignored test performs five CPU token evaluations.

```sh
TARNIK_NANO_DIR="$MODEL" TARNIK_NANO_PROFILE="$profile" \
  cargo test --locked --offline --release --example nano_text -- --ignored
```

## Limits and sources

The [Qwen4 JSON profiles](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/manifests) and [Mistral 5 JSON profiles](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/tree/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/manifests) informed the supported manifest subset.

The [Nano release](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/tree/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/experts) labels its v4 expert files `exlr8-e4m3-v2`. Only its specific manifest set and file weights ID are recognized under this label. The width files name the codebook without constants. The reader requires `pmul1x-f16` routed tensors at K1.5, K2 or K3 and `mul1-f16` shared tensors at K6. The [reference loader](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/frontend/exlr8/src/experts.rs#L435-L440) identifies the codebook from the tensor suffix. Other releases carrying this label are rejected. Payload tests use synthetic data. Actual checkpoints, model quality and GPU performance remain unverified.

This library omits binary manifests, per-unit width changes, mixed codebooks,
native stores, other dense overrides, tensor parallelism, Nano vision and MTP.
Dense and PLE manifest options are outside expert validation. Unsupported
expert formats require another reader.

The implementation is original Apache-2.0 code based on the [EXLR8 specification](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md) ([MIT or Apache-2.0](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/README.md#license)). [Tessera's expert reader](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/frontend/exlr8/src/experts.rs#L863-L944) ([MIT](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/LICENSE)) documents two-projection indexing. Model licenses apply separately, including the [Mistral 5 terms](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/blob/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/LICENSE.md).
