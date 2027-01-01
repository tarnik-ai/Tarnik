"""Linux CPU gate for both native implementations, linked against the real staticlib."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CXX = os.environ.get("CXX", "c++")


def source(name):
    return (ROOT / "csrc" / name).read_text()


def section(text, start, stop):
    first = text.index(start)
    return text[first:text.index(stop, first)]


def generate(tmp):
    iq = source("engine_iq.cu")
    fp = source("engine.cu")
    cache = source("prefix_cache.cuh")
    (tmp / "checkpoints.inc").write_text(cache[cache.index("namespace q4iq {"):])
    (tmp / "q4b.inc").write_text(section(fp, "struct Q4BGpuBundle {", "\n};") + "\n};\n")
    (tmp / "fp8.inc").write_text(section(fp, "struct PleHostTable {", "\n};") + "\n};\n")
    # Extract the original dimensions and the actual host allocations. Omit CUDA
    # copies, pointer arithmetic and unrelated allocations / kernel launches.
    (tmp / "constants.inc").write_text(
        section(source("model_format.hpp"), "constexpr int QSA_COMPRESS_RATIO", "\n") + "\n"
        + section(source("model_format_iq.hpp"), "static constexpr int NUM_QSA_LAYERS", "\n") + "\n"
        + section(source("kernels_kv_stream.cuh"), "inline int kResPageBytes()", "\n") + "\n")
    (tmp / "plan.inc").write_text("\n".join([
        "if (backend == TARNIK_KV_IQ) {",
        section(iq, "max_seq = req_max_seq;", "allocate_states_and_scratch("),
        section(iq, "if (kv_resident) {\n            const int page_bytes", "d_stream_pf_v ="),
        "for (int q = 0; q < NUM_QSA_LAYERS; ++q) {",
        section(iq, "if (!alloc_numa_interleaved_mapped(&hk,", "void* dk ="),
        section(iq, "CUDA_CHECK(cudaMalloc(&d_slot_pool[q]", "CUDA_CHECK(cudaMemset(d_page_table"),
        section(iq, "CUDA_CHECK(cudaMalloc(&d_stream_miss[q]", "h_ctx[q] ="),
        "} }",
        section(iq, "        // KV Cache (10 QSA layers)", "CUDA_CHECK(cudaMalloc(&d_idx_tail"),
        "}",
        "} else {",
        section(fp, "#ifdef TARNIK_RUST_HOST\n        kv_plan = tarnik_kv_plan", "pf_max_c ="),
        section(fp, "// Multi-precision QSA KV cache", "CUDA_CHECK(cudaMalloc(&d_k_data_ptrs"),
        "}",
    ]))


def generate_placement(tmp):
    iq = source("engine_iq.cu")
    fmt = source("model_format_iq.hpp")
    (tmp / "adapt.inc").write_text(section(iq, "void maybe_adapt_vram_cache(", "size_t snapshot_rows("))
    (tmp / "placement_constants.inc").write_text("\n".join([
        section(fmt, "static constexpr int NUM_LAYERS ", "\n"),
        section(fmt, "static constexpr int NUM_EXPERTS ", "\n"),
        section(iq, "static constexpr int PF_STAGE_CAP ", "\n"),
        section(iq, "static inline size_t align256(", "\n"),
    ]))
    (tmp / "budget.inc").write_text("\n".join([
        section(iq, "size_t eff_total_b =", "size_t mf_total_bytes ="),
        section(iq, "size_t avail_for_exp =", "// Check whether all experts fit"),
    ]))
    (tmp / "placement.inc").write_text("\n".join([
        section(iq, "size_t all_exp_aligned_bytes =", "double te = now_sec();"),
        section(iq, "// Seed initial EMA scores", "if (hybrid_offload)"),
    ]))


def check(tmp):
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "rust" / "target")).resolve()
    cargo = ["--locked", "--manifest-path", "rust/Cargo.toml", "--target-dir", target]
    subprocess.run(["cargo", "build", *cargo, "--release", "-p", "tarnik-host"], check=True)
    link = [target / "release/libtarnik_host.a", "-ldl", "-lm"]
    common = [CXX, "-std=c++17", "-O2", "-pthread", "-Icsrc", "-Itests", "-I", tmp]
    generate(tmp)

    def build(name, path, flags):
        exe = tmp / name
        subprocess.run([*common, path, *flags, "-o", exe], check=True)
        return exe

    subprocess.run([build("kv", "rust/host/tests/kv.cpp", link)], check=True)
    generate_placement(tmp)
    placement = build("placement", "rust/host/tests/placement.cpp", link)
    subprocess.run([placement, tmp / "counts.q4ep"], check=True)
    subprocess.run([build("adapt", "rust/host/tests/adapt.cpp", link)], check=True)
    subprocess.run([sys.executable, "-B", "tools/ple_row_golden.py", "--write-fixtures", tmp / "ple"], check=True)
    subprocess.run([build("ple-load", "rust/host/tests/ple.cpp", link), tmp / "ple"], check=True)
    subprocess.run([build("rows", "rust/host/tests/rows.cpp", link)], check=True)
    build("reference", "rust/hostio/tests/reference.cpp", [])
    subprocess.run(["cargo", "test", *cargo, "-p", "tarnik-hostio", "--test", "host", "--",
                    "--ignored", "--nocapture"], env=dict(os.environ, TARNIK_FIXTURES=str(tmp)), check=True)

    records = []
    streams = []
    # Drive both production dispatchers, including rejection, retry and framing.
    requests = b"\r\nGEN hybrid 4 - 7,8,7\r\nGEN_D nospec 1 - 3 0 -\nGEN_D hybrid 2 - 3 eb0f6b01 -\n"
    for suffix in ("", "D", "S", "DS", "SP", "DSP", "SPC", "DSPC", "SPCR", "DSPCR"):
        args = " 0.7 0.95 40 42" if "S" in suffix else ""
        args += " -0.5 0.5 1.1 0.1" if "P" in suffix else ""
        args += " 2" if "C" in suffix else ""
        args += " 1" if "R" in suffix else ""
        ids = "3 eb0f6b01 -" if "D" in suffix else "7,8,7"
        cmd = "GEN_" + suffix if suffix else "GEN"
        requests += f"{cmd} nospec 9{args} 1,2 {ids}\n".encode()
    requests += (b"REQ 0 GEN nospec 1 - 7\nGEN invalid 1 - 7\nGEN nospec +1 - 7\n"
                 b"GEN_S nospec 2 nan 1 1 1 - 7\nGEN nospec 1 - 248320\nGEN nospec 1 - ,,\n"
                 b"GEN nospec -1 - 3\nQUIT\nGEN nospec 1 - 1\n")
    for variant, flags in [("cpp", []), ("rust", ["-DTARNIK_RUST_HOST", *link])]:
        resolver = build("ple-rows-" + variant, "tests/ple_row_check.cpp", ["-I.", *flags])
        subprocess.run([resolver, tmp / "ple"], check=True)
        direct = build("direct-" + variant, "rust/host/tests/direct.cpp",
                       ["-Wl,--wrap=pread,--wrap=pread64,--wrap=tarnik_pread_exact", *flags])
        subprocess.run([direct, tmp / "sparse.XXXXXX"], check=True)
        cache = build("checkpoints-" + variant, "rust/host/tests/checkpoints.cpp", flags)
        history = subprocess.check_output([cache], stderr=subprocess.DEVNULL)
        if variant == "cpp":
            baseline = history
        elif history != baseline:
            raise AssertionError("prefix checkpoint choices differ between builds")
        reader = build("reader-" + variant, "tests/test_gguf_trunk.cpp", flags)
        run = subprocess.run([reader], capture_output=True)
        if run.returncode:
            sys.stderr.buffer.write(run.stdout + run.stderr)
            run.check_returncode()
        print(f"GGUF and Q4IQ {variant}: synthetic trunk checks passed")
        q4b = build("q4b-" + variant, "rust/host/tests/q4b.cpp", flags)
        subprocess.run([q4b, tmp / "model.q4b"], check=True, stdout=subprocess.DEVNULL)
        print(f"Q4B {variant}: checked host copy, index and allocation lifetime")
        fp8 = build("fp8-" + variant, "rust/host/tests/fp8.cpp", flags)
        directory = tmp / ("shards-" + variant)
        directory.mkdir()
        subprocess.run([fp8, directory], check=True, stdout=subprocess.DEVNULL)
        if os.environ.get("TARNIK_TEST_FP8_TABLE") == "1":
            print(f"FP8 PLE {variant}: 128 shards copied to a CPU buffer")
        cli = build("cli-" + variant, "tests/test_cli_prompts_harness.cpp", flags)
        records.append(subprocess.check_output([cli, tmp / "ids.txt"], stderr=subprocess.STDOUT))
        subprocess.run([build("cancel-" + variant, "tests/test_generation_cancel.cpp", flags)], check=True)
        worker = build("sample-" + variant, "tests/sample_stream_fixture.cpp", flags)
        if variant == "rust" and b"GEN_S" not in worker.read_bytes():
            raise AssertionError("legacy launchers cannot discover sampling support")
        streams.append(subprocess.check_output([worker], input=requests, timeout=10))
    if streams[0] != streams[1] or streams[0].count(b"DONE ") != 13 or streams[0].count(b"ERR ") != 7:
        raise AssertionError(f"generation protocol mismatch: {streams!r}")
    if records[0] != records[1]:
        raise AssertionError("CLI and generation request checks differ between native builds")
    subprocess.run(["cargo", "test", *cargo, "-p", "tarnik-server", "--lib", "engine::tests::cpp_sample_stream",
                    "--", "--ignored"], env=dict(os.environ, TARNIK_SAMPLE_WORKER=str(worker)), check=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(prefix="tarnik-host-") as path:
        check(Path(path))
