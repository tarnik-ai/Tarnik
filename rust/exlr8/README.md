# Tarnik EXLR8 CPU reference

This Rust 2021 library decodes one expert projection at a time on CPU. Its inputs are an already selected JSON manifest, a seekable index and a seekable width file. No models, weights or upstream implementations are included.

## Scope

* `Manifest::parse` validates the expert subset of v4 JSON releases with `uniform`, `per_projection` or `per_expert` mixing. It accepts scalar widths and flat arrays of one width per expert. Gate, up and down are selected independently, including nonconsecutive layer IDs and a separate shared hidden dimension.
* `Encoding::new(book, twice_k)` uses integer half-bit units. For example, K1.5 is 3. It supports `mul1-f16` at integer K1 through K6 and `pmul1x-f16` at half steps from K0.5 through K6. `decode_tile` returns an unrotated 16 × 16 f32 tile in input-by-output order.
* `Shard::open` checks the ordinary 64 KiB header and declared tensor extents for `exlr8-v4` with scheme `exlr8-trellis-v4`. `Matrix::matvec` reads the selected metadata rows and a single 128-channel compressed unit at a time. It checks the projection, codebook suffix and multipliers, absolute offsets, lengths and per-unit XXH64, then applies both diagonal scales and both normalized 128-point Hadamard transforms. The caller's output changes only after a successful multiply.

Use `manifest.matrix(layer, Expert::Routed(id), Projection::Up)?` or select `Expert::Shared`. Its `encoding().tag()` identifies the required width shard. Pass the two opened shards, an input slice and a mutable output slice to `matrix.matvec`. Their lengths must match `matrix.shape()`. Supply files from one verified release. The reader compares a shard's set ID when present. Per-unit checksums do not authenticate a release or cover all metadata.

## Reproduction

With dependencies cached, run these commands from this crate. If integrated in a workspace, use the workspace lockfile.

```sh
cargo test --locked --offline --all-targets
cargo test --locked --offline --release --test projection -- --ignored --nocapture
cargo run --locked --offline --example inspect -- /path/to/exlr8-manifest-*.json
```

Tests compare both complete integer tables and three tile hash prefixes with the [published vectors](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#L341-L359). Additional full hashes come from a separate bitstring implementation with the same synthetic byte sequence. A direct f64 matrix product over decoded tiles and explicit Sylvester entries checks five projection cases. The optional timer reports nine warm single-threaded in-memory multiplies after one warmup. It includes integrity checks and scale transforms and excludes shard opening, disk I/O and model inference.

## Limits and sources

The [Qwen4 JSON profiles](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/05f3b69a6f4b5f8b6a36c4aa1f6a45463507e9ac/manifests) and [Mistral 5 JSON profiles](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/tree/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/manifests) informed the supported manifest subset. The Mistral release notes also mention `exlr8-e4m3-v2`. That scheme is unverified and rejected. All binary tests use synthetic fixtures. Actual checkpoints, tokenizer behavior, model quality and GPU performance remain unverified.

This library omits binary manifests, per-unit width changes, mixed codebooks, native stores, dense overrides, PLE, tensor parallelism, model routing and inference. Dense and PLE manifest options are outside expert validation. Unsupported expert formats require another reader.

The implementation is original Apache-2.0 code based on the [EXLR8 specification](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md) ([MIT or Apache-2.0](https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/README.md#license)). [Tessera's expert reader](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/frontend/exlr8/src/experts.rs#L863-L944) ([MIT](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/LICENSE)) documents two-projection indexing. Model licenses apply separately, including the [Mistral 5 terms](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/blob/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/LICENSE.md).
