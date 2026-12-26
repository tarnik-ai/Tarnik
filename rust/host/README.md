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
with both selections. It checks allocation plans, expert placement, checkpoint
choices, GGUF and Q4IQ reads, PLE rows, Q4B host copies, CLI parsing and
generation cancellation. Tests omit checkpoint DMA and substitute CPU storage
for Q4B device memory. The optional server-side
[model preflight](../hostio/README.md) is a separate check.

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
  optional Q4EP counts. C++ obtains the memory budget, allocates and frees
  device memory, runs the DMA streams and handles later adaptive swaps.
* Both engines validate delta-prompt CRCs in Rust. Native checkpoints on one
  live KV chain share token storage. Rust compares complete 64-token blocks.
  Native code still verifies image identities, draft eligibility and eviction.
* IQ borrows open descriptors for positional Q4IQ and GGUF reads. Rust scatters
  packed rows into the existing expert slots. The RAM PLE path revalidates
  the table on its own descriptor before filling the caller's host buffer.
  The direct PLE path remains native.
* For NVFP4, Rust validates and maps each Q4B file. The C++ callback copies
  the payload synchronously and records device offsets. Rust releases the
  mapping before returning. Do not modify mapped files in place. An I/O error
  invalidates the transfer and the engine stops loading.

CUDA kernels, Metal and the Windows mapped-file paths remain native. Device
placement, memory pressure, numerical quality and inference timings require a
separate hardware run before selecting this build by default.
