// CPU probes record the exact allocation expressions in the selected host branches.
#include "tarnik_host.h"
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>
#include "constants.inc"

#ifdef TARNIK_TEST_CUDA_TYPES
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#else
using __nv_bfloat16 = uint16_t;
using __half = uint16_t;
using half = uint16_t;
#endif

static_assert(sizeof(TarnikKvPlan) == 32 && offsetof(TarnikKvPlan, data_bytes) == 16);
static_assert(sizeof(__nv_bfloat16) == 2 && sizeof(half) == 2 && sizeof(__half) == 2);
static_assert(sizeof(float) == 4 && sizeof(int) == 4);

struct Trace {
    int kv_mode, max_groups = 0, kv_resident_tokens = 0;
    int swap_slots = 0, prefix_cache_slots = 0;
    int kv_resident_slots = 0, kv_resident_miss_cap = 0;
    bool kv_resident = false;
    std::vector<std::pair<std::string_view, size_t>> sizes;
    std::string error;

    template<typename... Args>
    [[noreturn]] void report(FILE*, const char* fmt, Args... args) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), fmt, args...);
        error = buf;
        throw 1;  // Stop at the original fatal diagnostic, before std::exit.
    }

    void run(bool rust, uint32_t backend, int req_max_seq, int req_kv_mode,
             std::optional<int> req_kv_resident, uint64_t eff_total_b) {
        int max_seq = req_max_seq;
        kv_mode = req_kv_mode;
#define fprintf report
#define CUDA_CHECK(expr) expr
#define cudaMalloc(ptr, n) sizes.emplace_back(#ptr, (n))
#define alloc_numa_interleaved_mapped(ptr, n) (sizes.emplace_back(#ptr, (n)), true)
        try {
            if (rust) {
                TarnikKvPlan kv_plan{};
#define TARNIK_RUST_HOST
#include "plan.inc"
#undef TARNIK_RUST_HOST
            } else {
#include "plan.inc"
            }
        } catch (int) {}
#undef alloc_numa_interleaved_mapped
#undef cudaMalloc
#undef CUDA_CHECK
#undef fprintf
    }
};

static int cases, rejects, resident, calls;

void compare(uint32_t backend, int seq, int mode, int request, uint64_t bytes) {
    std::optional<int> opt;
    if (request != -1) opt = request;
    Trace original, selected;
    original.run(false, backend, seq, mode, opt, bytes);
    selected.run(true, backend, seq, mode, opt, bytes);
    ++cases;
    if (!original.error.empty()) ++rejects;
    else if (original.kv_resident) ++resident;
    calls += static_cast<int>(original.sizes.size());
    if (original.error != selected.error || original.sizes != selected.sizes ||
        (original.error.empty() && (original.kv_mode != selected.kv_mode ||
         original.max_groups != selected.max_groups ||
         original.kv_resident_tokens != selected.kv_resident_tokens))) {
        std::fprintf(stderr, "mismatch backend=%u seq=%d mode=%d resident=%d bytes=%llu\n",
                     backend, seq, mode, request, (unsigned long long)bytes);
        std::abort();
    }
}

int main() {
    constexpr uint64_t gib = 1ULL << 30;
    const int seqs[] = {1, 3, 4, 5, 32767, 32768, 32769, 65535, 65536, 65537,
                        131071, 131072, 131073, 524543, 524544, 524545, INT_MAX - 4};
    for (int mode = -1; mode <= 2; ++mode) {
        for (int seq : seqs) {
            compare(TARNIK_KV_NVFP4, seq, mode, -1, 0);
            for (uint64_t bytes : {0*gib, 7*gib-1, 7*gib, 10*gib-1, 10*gib, 12*gib, 20*gib-1, 20*gib, UINT64_MAX})
                for (int n : {-2, -1, 0, 1, 4, 65536, seq, seq/4*4, INT_MAX})
                    compare(TARNIK_KV_IQ, seq, mode, n, bytes);
        }
        compare(TARNIK_KV_IQ, INT_MAX, mode, -1, 12*gib);
    }
    std::mt19937 rng(42);
    for (int i = 0; i < 50000; ++i) {
        uint32_t backend = rng() % 2;
        int seq = 1 + rng() % 1048576;
        int mode = int(rng() % 4) - 1;
        int n = backend == TARNIK_KV_NVFP4 || rng() % 2 ? -1 : int(rng() % seq)/4*4;
        compare(backend, seq, mode, n, rng() * 8ULL);
    }

    // Invalid direct ABI requests, including the original NVFP4 signed overflow.
    for (int n : {INT_MIN, -1, 0})
        assert(tarnik_kv_plan(0, n, -1, -1, 0).status == TARNIK_KV_INVALID);
    compare(TARNIK_KV_IQ, 65536, 3, -1, 12ULL << 30);
    compare(TARNIK_KV_IQ, 65536, 3, 4, 12ULL << 30);
    for (int mode : {-2, 4, INT_MAX})
        assert(tarnik_kv_plan(0, 4, mode, -1, 0).status == TARNIK_KV_INVALID);
    for (int diff = 0; diff < 4; ++diff)
        assert(tarnik_kv_plan(1, INT_MAX - diff, 1, -1, 0).status == TARNIK_KV_INVALID);
    assert(tarnik_kv_plan(2, 4, 1, -1, 0).status == TARNIK_KV_INVALID);
    assert(tarnik_kv_plan(1, 4, 1, 0, 0).status == TARNIK_KV_INVALID);
    std::printf("seed=42 cases=%d rejects=%d resident=%d allocations=%d ABI rejects=12 OK\n",
                cases, rejects, resident, calls);
}
