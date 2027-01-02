# Native engine compatibility

The engines target Qwen4-35B-A3B with 40 layers, hidden size 2,048, vocabulary size 248,320 and 8 active experts out of 256 per layer. [Build targets](../.github/workflows/build-release.yml) require separate runtime validation.

| Engine | Release build targets | Main model and DFlash2 | Separate PLE table | Native KV modes |
| --- | --- | --- | --- | --- |
| CUDA IQ · `tarnik_iq` (legacy `qwen4_fast_iq`) | Linux and Windows x86-64, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120` | Q4IQ v1 or [compatible GGUF v3](gguf-trunk.md) main model. Q4IQ draft in Q4_0 or Q8_0. | GGUF IQ4_NL, Q8_0 or BF16. `--ple-io ram` or `direct`. | `auto`, `bf16`, `int8`, `int4`, experimental `k8v4` |
| CUDA NVFP4 · `qwen4_fast` | Linux and Windows x86-64, `sm_120a` for [compute capability 12.0](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) | Q4B v1 main and draft bundles. Both required even in `nospec`. `--fp4` and `--fp6` select execution modes on the same bundles. | FP8 in `--ple-dir` with 128 logical shards across one or more `.safetensors` files. | `auto`, `bf16`, `fp8`, `int4` |
| Metal · `qwen4_fast_metal` | Apple Silicon, arm64, Metal 3.1 | Q4IQ main and draft. Output head kernels cover Q6_K, Q8_0, Q4_K, Q5_K or IQ4_XS. | IQ4_NL GGUF only. | `auto`, `bf16`, `int8`, `int4` |

- The server's `--iq-model` overrides only the CUDA IQ main model. Keep the matching tokenizer, PLE and draft. GSQ-RCO IQ3_XXS and UD-IQ4_XS variants require matching tensor names, shapes and types.
- **CUDA IQ expert formats** include Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS. Gate and up must share a type. Embedding and indexer conversion supports a narrower set.
- Native IQ and Metal can omit the draft in `nospec`. Speculative modes require DFlash2. Metal accepts only greedy `GEN` requests. See the [native protocol](native-stdin.md).
- Only CUDA IQ supports `--kv-resident` with INT8 KV. The default pool is 65,536 tokens at context sizes of 65,536 or more. Pass `0` to disable it. For [mixed INT8 keys and INT4 values](native-stdin.md#experimental-cuda-iq-settings), specify `--kv k8v4 --kv-resident 0`.
- CUDA IQ accepts a matching Qwen4 F16/F32 `--mmproj` GGUF for Chat Completions. `--vision-cpu` moves the vision encoder to the CPU. The language model still requires CUDA.

## Manual CUDA builds

The default NVFP4 release targets `sm_120a`. An explicit architecture can be
used for a local source build. The following two alternatives compiled with
CUDA 13.5 on Linux. Both targets were rejected by CUDA 12.8. Use a compiler
that recognizes the requested architecture. The build script requests a
single cubin to avoid generic PTX for instructions that require a more
specific architecture.

```sh
NVCC=nvcc ARCH=sm_120f bash tools/build_iq.sh --blackwell ./qwen4_fast_120f
NVCC=nvcc ARCH=sm_121a bash tools/build_iq.sh --blackwell ./qwen4_fast_121a
```

Use `--engine-cmd` to select a custom executable and its arguments, or put
it under the standard binary name in a separate engine directory and use
`--track nvfp4`. Consult [NVIDIA's compute capability guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
for the distinction between family-specific and architecture-specific code.
These source builds have no runtime or throughput qualification.

Both Linux CUDA builds can link the optional [Rust Host](../rust/host/README.md).
Its FP8 PLE reader checks all 128 logical shards before requesting the host
allocation. The [server preview](../rust/README.md) offers the same metadata
checks with `--dry-run --json --validate-models`. Cache discovery alone checks
for local files. Use the manifest digests to validate their contents.
