// Run both branches of the IQ initializer against synthetic layer sizes and Q4EP data.
#include "tarnik_host.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include "placement_constants.inc"

constexpr int N = NUM_LAYERS * NUM_EXPERTS;
struct Layer {
    size_t blob_bytes = 255;
    uint32_t gu_type = 0, dn_type = 0;
};
using Layers = std::array<Layer, NUM_LAYERS>;
using Counts = std::array<uint32_t, N>;

// The startup code only needs this yes/no answer from the CUDA type helpers.
static bool gtype_supports_hybrid(uint32_t gt) { return gt != 0; }

static size_t budget(size_t total_b, size_t free_b, int force_vram_mb, int vram_reserve_mb) {
#include "budget.inc"
    assert(eff_total_b <= total_b && avail_for_exp <= free_b);
    return avail_for_exp;
}

struct Trace {
    int vram_experts = 0, exp_vram_slot[N];
    uint8_t h_exp_in_vram[N];
    float exp_ema[N];

    std::tuple<size_t, size_t, bool, bool> run(bool rust, const Layers& layers,
            const std::string& exp_prof_path, size_t avail_for_exp) {
        if (rust) {
#define TARNIK_RUST_HOST
#include "placement.inc"
#undef TARNIK_RUST_HOST
            return {vram_exp_bytes, uva_exp_bytes, loaded_prof, want_hybrid};
        }
#include "placement.inc"
        return {vram_exp_bytes, uva_exp_bytes, loaded_prof, want_hybrid};
    }
};

static void profile(const std::string& path, const Counts& counts, size_t n = N,
                    uint32_t magic = 0x50453451u) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file || std::fwrite(&magic, 4, 1, file) != 1 ||
        std::fwrite(counts.data(), 4, n, file) != n || std::fclose(file) != 0)
        std::abort();
}

static void invalid_abi() {
    std::array<size_t, NUM_LAYERS> sizes;
    sizes.fill(256);
    std::array<uint8_t, N + 2> flags;
    flags.fill(42);
    auto reject = [&](const size_t* data, const uint32_t* counts, uint8_t* dst,
                      size_t layers = NUM_LAYERS, size_t n = N) {
        const auto result = tarnik_place_iq_experts(data, layers, counts, dst, n, 0);
        assert(result.vram_experts < 0);
    };
    auto* dst = flags.data() + 1;
    reject(nullptr, nullptr, dst);
    reject(sizes.data(), nullptr, nullptr);
    reject(sizes.data(), nullptr, dst, NUM_LAYERS - 1);
    reject(sizes.data(), nullptr, dst, NUM_LAYERS, N - 1);
    reject(sizes.data(), nullptr, dst, NUM_LAYERS, SIZE_MAX);
    reject(sizes.data(), nullptr, reinterpret_cast<uint8_t*>(UINTPTR_MAX - 7));
    reject(sizes.data(), nullptr, reinterpret_cast<uint8_t*>(sizes.data()));
    Counts counts{};
    reject(sizes.data(), counts.data(), reinterpret_cast<uint8_t*>(counts.data()));
    reject(sizes.data(), reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(counts.data()) + 1), dst);
    for (size_t bad : {size_t(0), size_t(257), SIZE_MAX - 255}) {
        sizes.back() = bad;
        reject(sizes.data(), nullptr, dst);
    }
    assert(std::all_of(flags.begin(), flags.end(), [](uint8_t b) { return b == 42; }));
    sizes.back() = 256;
    const auto ok = tarnik_place_iq_experts(sizes.data(), NUM_LAYERS, nullptr, dst, N, SIZE_MAX);
    assert(ok.vram_experts == N && flags.front() == 42 && flags.back() == 42);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    invalid_abi();
    const std::string path = argv[1];
    Layers layers;
    Counts counts{};
    Trace native{}, selected{};
    int cases = 0;
    const auto compare = [&](const std::string& file, size_t budget) {
        const auto a = native.run(false, layers, file, budget);
        const auto b = selected.run(true, layers, file, budget);
        assert(a == b && native.vram_experts == selected.vram_experts);
        assert(std::get<0>(a) <= budget);
        assert(std::equal(native.h_exp_in_vram, native.h_exp_in_vram + N, selected.h_exp_in_vram));
        assert(std::equal(native.exp_ema, native.exp_ema + N, selected.exp_ema));
        ++cases;
    };
    const auto* chosen = selected.h_exp_in_vram;
    compare("", 512);
    assert(chosen[0] && chosen[NUM_EXPERTS] && !chosen[1]);
    profile(path, counts);
    compare(path, 512);
    assert(chosen[0] && chosen[1] && !chosen[NUM_EXPERTS]);
    counts[0] = 0x7fffffff;
    counts[1] = 0x80000000u;
    counts[2] = counts[N - 1] = UINT32_MAX;
    profile(path, counts);
    compare(path, 256);
    assert(chosen[2] && !chosen[N - 1]);
    compare(path, 768);
    assert(chosen[2] && chosen[N - 1] && chosen[1] && !chosen[0]);
    layers[0].blob_bytes = 513;
    compare(path, 256);
    assert(chosen[N - 1]); // Skip the oversized highest-priority candidate.
    profile(path, counts, N - 1);
    compare(path, 256);
    assert(chosen[NUM_EXPERTS]);
    profile(path, counts, N, 0);
    compare(path, 256);
    assert(chosen[NUM_EXPERTS]);

    constexpr size_t mib = 1u << 20;
    layers.fill({mib, 1, 1});
    compare("", budget(8192 * mib, 3072 * mib, 12288, 384));
    assert(selected.vram_experts == 3072 - 384 - 68); // Two 32-slot stages plus 4 MiB.
    assert(budget(8192 * mib, 3072 * mib, 0, -1) == (3072 - 224) * mib);
    assert(budget(24576 * mib, 19456 * mib, 12288, -1) == (7168 - 384) * mib);
    assert(budget(12288 * mib, 4096 * mib, 8192, 0) == 0);
    assert(budget(8192 * mib, 256 * mib, 0, 384) == 0);

    std::mt19937 rng(42);
    for (int trial = 0; trial < 64; ++trial) {
        size_t total = 0, largest = 0;
        for (auto& layer : layers) {
            layer = {1 + rng() % (2u << 20), 1, 1};
            const size_t aligned = align256(layer.blob_bytes);
            total += NUM_EXPERTS * aligned;
            largest = std::max(largest, aligned);
        }
        if (trial % 2) layers[0].dn_type = 0;
        for (auto& freq : counts) freq = trial % 3 ? rng() : rng() % 8;
        profile(path, counts);
        const size_t stage = 2 * PF_STAGE_CAP * largest + (260u << 20);
        for (size_t b : {size_t(0), stage, stage + 1, total / 2, total - 1, total}) {
            compare(path, b);
            compare("", b);
        }
    }
    std::printf("IQ placement: %d cases, %d flag and EMA pairs, seed=42 OK\n", cases, cases * N);
    return 0;
}
