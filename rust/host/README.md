# Optional Rust Host for Linux CUDA engines

The existing engine build is the fallback. Add `--rust-host` to link a Rust
static library and stamp the version with `-rust-host`. The engine protocol
and model layout stay the same. This build is independent of the choice of
[HTTP server](../README.md).

## CPU verification

From the repository root, use Cargo with Rust 2024 support, Python 3, a C++17
compiler and a filesystem that supports large sparse files. No CUDA toolkit,
device or weights are needed for these checks.

```sh
python3 rust/host/tests/verify.py
# Or run the whole Linux suite, including the Host comparison.
bash rust/check.sh
```

The comparison builds the real static library and compiles native host code
with both selections. It checks allocation plans, initial placement, adaptive
swaps, checkpoint choices, GGUF and Q4IQ reads, PLE rows, Q4B host copies,
CLI parsing and generation cancellation. It records synthetic transfer requests
and checks slot ownership and pointer updates. Tests omit checkpoint DMA and substitute CPU storage
for Q4B device memory. The optional server-side
[model preflight](../hostio/README.md) is a separate check.

The normal FP8 PLE check stops at a simulated allocation failure after the
header checks. On a Linux machine with more than 24 GiB of available RAM,
`TARNIK_TEST_FP8_TABLE=1 python3 rust/host/tests/verify.py` also copies a full
20,480,458,752-byte synthetic table in each implementation, one at a time.
It checks the last byte of each shard in CPU memory. The file is sparse.

## Build and select

Use a compatible Linux CUDA toolkit and host compiler. Set `NVCC`, `CCBIN`
and optionally `ARCH` for the intended target. The examples use the default
Cargo target directory. Build only the engine you plan to compare.

```sh
bash tools/build_iq.sh --rust-host
rust/target/release/qwen4_fast_iq --version

bash tools/build_iq.sh --blackwell --rust-host
rust/target/release/qwen4_fast --version
```

Point the Rust server's `--engine-dir` at `rust/target/release` for the
candidate or at the original engine directory to roll back. Specify the
same `--models-dir` and, if used, `--expert-profile` so a directory change
does not change the inputs. For Python, pass the full worker command through
`--engine-cmd` with `--serve-stdin` and the same native options. Use one
worker at a time. The installer and release assets still use the native build.

## Ownership and scope

All calls in [the C header](../../csrc/tarnik_host.h) are synchronous.

* Rust plans KV sizes in both engines and initial IQ expert placement with
  optional Q4EP counts. It also updates the IQ moving averages and chooses
  equal-capacity replacements for the hybrid cache. A synchronous callback
  uses the same standard library ranking operations as the native build so
  ties at the cutoff follow the same order on a given platform. The swap
  thresholds and `QWEN4_LOG_CACHE` behavior are unchanged. C++ owns the device
  budget, allocations, streams, events, slot assignments and pointer mirrors.
* Both engines validate delta-prompt CRCs in Rust. Native checkpoints on one
  live KV chain share token storage. Rust compares complete 64-token blocks.
  Native code still verifies image identities, draft eligibility and eviction.
* For sampling penalties, Rust updates two bits per token ID in caller-owned
  memory. Repetition includes the entire prompt. Presence and frequency
  count the generated suffix and subsequent emissions. A count is readable
  only after the first emission. The tables need 62,080 bytes for repetition
  and up to 993,280 additional bytes for counts. With penalties disabled a
  new tracker allocates neither table. Native code still samples the logits.
* IQ borrows open descriptors for positional Q4IQ and GGUF reads. Rust scatters
  packed rows into the existing expert slots. The RAM PLE path revalidates
  the table on its own descriptor before filling the caller's host buffer.
  For direct PLE, Rust resolves the 16 row IDs per token into the caller's
  scratch buffer. Linear batches and tree branches use the same wrapping
  products and EOS boundary as the Qwen4 EXLR8 CPU path. The RAM lookup
  kernel remains on the device.
  Rust owns the FIFO row index for each direct reader. Cache hits
  stay fixed until all rows in the batch have been assembled. Only then
  does Rust assign slots to new rows in request order. The C++ reader owns
  the index handle and the row bytes. It releases the handle when changing
  capacity or destroying the reader.
  Rust also sorts and deduplicates the required blocks and returns their
  staging slots in request order. Workers use the same Rust read loop as
  contiguous tensors. C++ owns alignment, the arena and buffered tail reads.
  On Linux, the CPU check exercises both paths with a sparse file above 4 GiB
  and reports a skip if the test filesystem does not support direct I/O.
* For NVFP4, Rust validates and maps each Q4B file. The C++ callback copies
  the payload synchronously and records device offsets. Rust releases the
  mapping before returning. Do not modify mapped files in place. An I/O error
  invalidates the transfer and the engine stops loading.
* The NVFP4 PLE reader validates all 128 logical shards before requesting a
  pinned allocation from C++. Rust reads into disjoint slots through the
  same open file handles, with up to 16 scoped threads. C++ owns the buffer
  and releases it on a read error or when the table is destroyed.

CUDA kernels, Metal and the Windows mapped-file paths remain native. Device
placement, memory pressure, numerical quality and inference timings require a
separate hardware run before selecting this build by default.
