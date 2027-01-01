#pragma once
// Tarnik experiment for Linux INT8 streaming. CUDA graphs retain the original
// addresses. Register additional host pages only between requests, never in flight.
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

struct KvHostGrowth {
    static constexpr size_t step = 4096;
#ifdef TARNIK_RUST_WORKER
    TarnikGrowth* storage = nullptr;

    static bool pin(void* p, size_t bytes) noexcept {
        if (!bytes) return cudaHostUnregister(p) == cudaSuccess;
        cudaError_t rc = cudaHostRegister(p, bytes, cudaHostRegisterMapped);
        if (rc == cudaSuccess) {
            void* device = nullptr;
            rc = cudaHostGetDevicePointer(&device, p, 0);
            if (rc == cudaSuccess && device == p) return true;
            CUDA_CHECK(cudaHostUnregister(p));
        }
        fprintf(stderr, "[kv-grow] registration failed: %s\n",
                rc == cudaSuccess ? "non-identical device address" : cudaGetErrorString(rc));
        cudaGetLastError();
        return false;
    }
#else
    struct Pool {
        uint8_t* base;
        size_t stride;
    };
    std::vector<Pool> pools;
    std::vector<void*> registrations;
#endif
    std::vector<size_t> ends;
    size_t limit = 0, pinned = 0;

    KvHostGrowth() = default;
    KvHostGrowth(const KvHostGrowth&) = delete;
    KvHostGrowth& operator=(const KvHostGrowth&) = delete;

    bool map(void** ptr, size_t stride) {
#ifdef TARNIK_RUST_WORKER
        if (!storage) storage = tarnik_growth_new(limit);
        *ptr = storage ? tarnik_growth_map(storage, stride) : nullptr;
        return *ptr != nullptr;
#else
        void* p = mmap(nullptr, limit * stride, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        *ptr = p;
        pools.push_back({static_cast<uint8_t*>(p), stride});
        return true;
#endif
    }

    // cudaHostGetDevicePointer must return the host address on every extent.
    // Disallow a non-UVA mapping before any graph can access the new range.
    bool grow(size_t tokens) {
        const size_t end = std::min(limit, (tokens + step - 1) / step * step);
        if (end <= pinned) return true;
        CUDA_CHECK(cudaDeviceSynchronize());
#ifdef TARNIK_RUST_WORKER
        if (!storage || !tarnik_growth_pin(storage, end, pin)) return false;
#else
        const size_t mark = registrations.size();
        for (const auto& pool : pools) {
            void* p = pool.base + pinned * pool.stride;
            const size_t bytes = (end - pinned) * pool.stride;
            cudaError_t rc = cudaHostRegister(p, bytes, cudaHostRegisterMapped);
            void* device = nullptr;
            if (rc == cudaSuccess) {
                registrations.push_back(p);
                rc = cudaHostGetDevicePointer(&device, p, 0);
                if (rc == cudaSuccess && device == p) continue;
            }
            fprintf(stderr, "[kv-grow] cannot extend host KV to %zu tokens: %s\n", end,
                    rc == cudaSuccess ? "non-identical device address" : cudaGetErrorString(rc));
            cudaGetLastError();
            while (registrations.size() > mark) {
                CUDA_CHECK(cudaHostUnregister(registrations.back()));
                registrations.pop_back();
            }
            return false;
        }
#endif
        ends.push_back(end);
        pinned = end;
        fprintf(stderr, "[kv-grow] pinned %zu/%zu tokens (%.2f MiB)\n", pinned, limit,
                pinned * 1088.0 * NUM_QSA_LAYERS / 1048576.0);
        return true;
    }

    ~KvHostGrowth() {
#ifdef TARNIK_RUST_WORKER
        if (storage && cudaDeviceSynchronize() == cudaSuccess) tarnik_growth_free(storage, pin);
#else
        if (pools.empty()) return;
        if (cudaDeviceSynchronize() != cudaSuccess) return;
        for (void* p : registrations) if (cudaHostUnregister(p) != cudaSuccess) return;
        for (auto pool : pools) munmap(pool.base, limit * pool.stride);
#endif
    }
};
