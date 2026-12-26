// Exercise the actual IQ cache method on the CPU. Device pointers are labels only.
#include "tarnik_host.h"
#include <algorithm>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "placement_constants.inc"

constexpr int N = NUM_LAYERS * NUM_EXPERTS;
using cudaStream_t = int;
enum { stream = 1, stream_copy, ev_adapt_dma, cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice };
#define CUDA_CHECK(expr) (expr)

struct Cache {
    bool hybrid_offload = true, adapt_dma_pending = false;
    int vram_experts;
    struct CapBucket { size_t cap; std::vector<int> slots; };
    std::vector<CapBucket> cap_buckets;
    int32_t h_pf_prompt_hits[N]{}, h_step_exp_hits[N]{}, d_step_exp_hits[N]{};
    int exp_vram_slot[N], slot_byte_off[N];
    std::vector<int> slot_owner;
    float exp_ema[N];
    size_t exp_blob_size[N], slot_cap[N];
    uint8_t h_exp_all[N], d_exp_vram[N], h_exp_in_vram[N], d_exp_in_vram[N];
    uint8_t* d_exp_uva_dev = h_exp_all;
    const uint8_t* h_exp_host_ptrs[N];
    const uint8_t* h_ptrs_mirror[NUM_LAYERS][NUM_EXPERTS];
    struct Layer { const uint8_t* d_exp_ptrs[NUM_EXPERTS]; } layers[NUM_LAYERS];
    std::bitset<NUM_LAYERS> dirty;
    std::vector<std::pair<int,int>> copies;
    int drains = 0, events = 0, masks = 0, fetches = 0;
    int transfer_stream = stream;
    bool cleared = false;

    Cache(int resident, int sizes, bool tied) : vram_experts(resident) {
        for (int i = 0; i < N; ++i) {
            const int l = i / NUM_EXPERTS;
            exp_blob_size[i] = (l % sizes + 1) * 256 - l;
            exp_ema[i] = tied ? 0.5f : (i + 1) / 8192.f;
            exp_vram_slot[i] = i < resident ? i : -1;
            h_exp_in_vram[i] = i < resident;
            h_exp_host_ptrs[i] = h_exp_all + i;
            h_ptrs_mirror[l][i % NUM_EXPERTS] = (i < resident ? d_exp_vram : h_exp_all) + i;
            if (i < resident) {
                slot_owner.push_back(i);
                slot_byte_off[i] = i;
                slot_cap[i] = align256(exp_blob_size[i]);
                if (l % sizes == (int)cap_buckets.size()) cap_buckets.push_back({slot_cap[i], {}});
                cap_buckets[l % sizes].slots.push_back(i);
            }
        }
    }

    void cudaStreamSynchronize(int s) {
        if (adapt_dma_pending) { assert(s == stream_copy); ++drains; }
        else { assert(cleared && s == transfer_stream); cleared = false; }
    }
    void cudaMemsetAsync(void* dst, int value, size_t n, int s) {
        assert(s == transfer_stream);
        assert(dst == d_step_exp_hits && n == sizeof(d_step_exp_hits) && value == 0);
        std::memset(dst, value, n);
        cleared = true;
    }
    void cudaEventRecord(int ev, int s) {
        assert(ev == ev_adapt_dma && s == stream_copy && dirty.none());
        ++events;
    }
    void cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, int s) {
        assert(s == transfer_stream && !adapt_dma_pending && !cleared);
        if (kind == cudaMemcpyDeviceToHost) {
            assert(dst == h_step_exp_hits && src == d_step_exp_hits && n == sizeof(d_step_exp_hits));
            std::memcpy(dst, src, n);
            ++fetches;
        } else if (dst == d_exp_in_vram) {
            assert(src == h_exp_in_vram && n == N && dirty.any());
            ++masks;
        } else {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (dst != layers[l].d_exp_ptrs) continue;
                assert(dirty.test(l) && src == h_ptrs_mirror[l] && n == sizeof(h_ptrs_mirror[l]));
                dirty.reset(l);
                return;
            }
            const int id = (const uint8_t*)src - h_exp_all, slot = (uint8_t*)dst - d_exp_vram;
            assert(id >= 0 && id < N && exp_vram_slot[id] == -1 && slot >= 0 && slot < vram_experts);
            assert(n == exp_blob_size[id] && align256(n) == slot_cap[slot]);
            dirty.set(slot_owner[slot] / NUM_EXPERTS);
            dirty.set(id / NUM_EXPERTS);
            copies.emplace_back(id, slot);
        }
    }

#define maybe_adapt_vram_cache native
#include "adapt.inc"
#undef maybe_adapt_vram_cache
#define TARNIK_RUST_HOST
#define maybe_adapt_vram_cache rust
#include "adapt.inc"
#undef maybe_adapt_vram_cache
#undef TARNIK_RUST_HOST
};

static int compare(int resident, int sizes, bool tied) {
    Cache a(resident, sizes, tied), b(resident, sizes, tied);
    std::mt19937 rng(0x42cafe);
    int swaps = 0;
    for (int t = 0; t < 64; ++t) {
        bool prefill = t % 16 == 0, async = !prefill && t % 4 != 1;
        const int limit = prefill ? 192 : async ? (t % 4 ? 128 : 64) : 48;
        const float decay = prefill ? 0.6f : limit == 128 ? 0.9f : 0.92f;
        for (int i = 0; i < N; ++i) {
            int h = t % 11 == 7 ? 0 : prefill ? rng() % 19 : (rng() % 16 == 0);
            (prefill ? a.h_pf_prompt_hits : a.d_step_exp_hits)[i] = h;
            (prefill ? b.h_pf_prompt_hits : b.d_step_exp_hits)[i] = h;
        }
        const bool pending = a.adapt_dma_pending;
        const int drains = a.drains, events = a.events, masks = a.masks, fetches = a.fetches;
        a.transfer_stream = b.transfer_stream = async ? stream_copy : stream;
        a.copies.clear();
        b.copies.clear();
        a.native(limit, decay, prefill, async);
        b.rust(limit, decay, prefill, async);
        assert(!std::memcmp(a.exp_ema, b.exp_ema, sizeof(a.exp_ema)));
        assert(a.copies == b.copies && a.copies.size() <= size_t(limit));
        assert(a.slot_owner == b.slot_owner && !std::memcmp(a.exp_vram_slot, b.exp_vram_slot, sizeof(a.exp_vram_slot)));
        for (auto* c : {&a, &b}) {
            bool copied = !c->copies.empty();
            assert(c->drains == drains + pending && c->masks == masks + copied && c->dirty.none());
            assert(c->fetches == fetches + !prefill && c->events == events + (async && copied));
            assert(c->adapt_dma_pending == (async && copied) && !c->cleared);
            for (int i = 0; i < N; ++i) {
                int s = c->exp_vram_slot[i];
                assert(c->d_step_exp_hits[i] == 0 && c->h_exp_in_vram[i] == (s >= 0));
                assert(s < 0 || c->slot_owner[s] == i);
                auto* ptr = s < 0 ? c->h_exp_all + i : c->d_exp_vram + s;
                assert(c->h_ptrs_mirror[i / NUM_EXPERTS][i % NUM_EXPERTS] == ptr);
            }
        }
        swaps += a.copies.size();
    }
    return swaps;
}

static void boundaries() {
    Cache c(1, 2, true);
    int slot = 0;
    TarnikCacheBucket bucket{256, &slot, 1};
    // In these cases there is only one victim and at most one candidate.
    auto run = [&](int limit, float decay = 1.f, bool pf = false) {
        return tarnik_adapt_iq_cache(c.h_pf_prompt_hits, c.exp_ema, c.exp_vram_slot, c.exp_blob_size, N,
            c.slot_owner.data(), 1, &bucket, 1, limit, decay, pf,
            [](TarnikCacheRank*, size_t n, size_t k, bool) { assert(n == 1 && k == 1); });
    };
    c.h_pf_prompt_hits[1] = 1;
    for (int limit : {-1, 193}) assert(run(limit).swaps == -1);
    assert(run(48, NAN).swaps == -1);
    c.exp_blob_size[1] = SIZE_MAX;
    assert(run(48).swaps == -1);
    c.exp_blob_size[1] = 256;
    c.slot_owner[0] = -1;
    assert(run(48).swaps == -1);
    c.slot_owner[0] = 0;
    slot = 1;
    assert(run(48).swaps == -1 && c.exp_ema[1] == 0.5f);
    slot = 0;
    c.exp_ema[0] = 0.56f;
    c.exp_ema[1] = 0.f;
    assert(run(48).swaps == 0);
    c.exp_ema[0] = 0.55f;
    c.exp_ema[1] = 0.f;
    auto p = run(48);
    assert(p.swaps == 1 && p.lookups == 1 && p.hits == 0 && p.entries[0].expert == 1);
    c.h_pf_prompt_hits[1] = 0;
    c.h_pf_prompt_hits[256] = 9;
    assert(run(48).swaps == 0); // wrong size
    c.h_pf_prompt_hits[256] = 0;
    c.h_pf_prompt_hits[0] = 16;
    c.h_pf_prompt_hits[2] = 1;
    assert(run(192, 0.f, true).candidates == 0);
    c.h_pf_prompt_hits[2] = 2;
    assert(run(192, 0.f, true).candidates == 1);
    c.h_pf_prompt_hits[0] = 0;
    c.exp_ema[0] = 3.75f;
    c.exp_ema[2] = 0.f;
    assert(run(192, 1.f, true).swaps == 1); // equality at the 0.25 prefill margin
    c.h_pf_prompt_hits[0] = c.h_pf_prompt_hits[2] = INT32_MAX;
    p = run(48, 0.f);
    assert(p.lookups == 2LL * INT32_MAX && p.hits == INT32_MAX);

    Cache capped(1, 2, true);
    capped.d_step_exp_hits[256] = 10;
    capped.d_step_exp_hits[257] = 9;
    capped.d_step_exp_hits[1] = 8;
    capped.rust(1, 1.f, false);
    assert(capped.copies.empty()); // only the top 2 * limit qualify, both the wrong size
}

int main() {
    boundaries();
    int swaps = 0;
    for (int n : {1, 128, 4096, 9984, N})
        for (bool tied : {false, true})
            swaps += compare(n, n == 4096 ? 3 : 1, tied);
    assert(swaps > 0);
    printf("IQ cache: 640 updates, %d matching swaps and host mirrors\n", swaps);
}
