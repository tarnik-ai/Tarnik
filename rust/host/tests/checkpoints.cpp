// Exercise native checkpoint identity and eviction with device copies omitted.
#include "tarnik_host.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using __nv_bfloat16 = uint16_t;
using cudaError_t = int;
using cudaStream_t = void*;
constexpr int cudaSuccess = 0, cudaErrorCudartUnloading = 1;
#define cudaHostAlloc(...) cudaSuccess
#define cudaFreeHost(...) cudaSuccess
#define cudaGetLastError() ((void)0)
#define CUDA_CHECK(...) ((void)0)
#include "checkpoints.inc"

using namespace q4iq;
using Ids = std::vector<int64_t>;
using Images = std::vector<VisRec>;

static void save(HybridPrefixCache& cache, int pos, const Ids& ids, const Images& images, bool df) {
    assert(pos > 0 && size_t(pos) <= ids.size());
    cache.save_checkpoint(pos, ids.data(), nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, df, nullptr, images);
}

int main() {
    HybridPrefixCache cache;
    Ids ids(257, 7);
    Images images{{64, 1, 0}, {160, 2, 64}};
    assert(cache.find_best_slot(ids, images) == -1);
    cache.init(4, true);
    save(cache, 64, ids, images, false);
    save(cache, 128, ids, images, true);
    save(cache, 256, ids, images, false);
    assert(cache.find_best_slot(ids, images) == 2);
    assert(cache.find_best_slot(ids, images, true) == 1);
    // A text edit can rule out the deepest visually eligible checkpoint.
    ids[128] = 9;
    assert(cache.find_best_slot(ids, images) == 1);
    ids[127] = 9;
    assert(cache.find_best_slot(ids, images) == 0);
    assert(cache.find_best_slot(ids, images, true) == -1);
    ids[127] = ids[128] = 7;
    ++images[1].serial;
    assert(cache.find_best_slot(ids, images) == 1);
    ++images[0].p0;
    assert(cache.find_best_slot(ids, images) == 0);
    assert(cache.find_best_slot(ids, images, true) == -1);
    assert(cache.find_best_slot(Ids(64, 7), {}) == -1);
    assert(cache.find_best_slot(Ids(65, 7), {}) == 0);

    std::mt19937 rng(42);
    for (int slots : {1, 2, 4, 32}) {
        cache.init(slots, true);
        for (int step = 0; step < 4096; ++step) {
            ids.resize(1 + rng() % 8192, 7);
            if (rng() % 3 == 0) ids[rng() % ids.size()] = rng();
            if (rng() % 5 == 0) ++images[rng() % 2].serial;
            const bool df = rng() % 2;
            const int hit = cache.find_best_slot(ids, images, df);
            // Compare every selected slot and restored length with the other build.
            int start = 0;
            if (hit < 0) {
                cache.invalidate_all();
            } else {
                start = cache.restore_checkpoint(hit, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, df, nullptr);
                assert(start > 0 && size_t(start) < ids.size());
                cache.invalidate_after(start);
            }
            std::printf("%d %d\n", hit, start);
            for (int at = start + 64; at <= int(ids.size()); at += 64)
                if (rng() % 11 == 0) save(cache, at, ids, images, df);
        }
    }
    cache.destroy();
    assert(cache.find_best_slot(ids, images) == -1);
}
