// SPDX-License-Identifier: Apache-2.0
// Synchronous single-projection entry point for Rust's EXLR8 examples.
#include "exlr8_projection.cuh"

#ifdef __CUDACC__
namespace {
// One synchronous CLI per thread. Only capacity survives a successful call.
struct Workspace {
    uint8_t* storage = nullptr;
    size_t capacity = 0;
    int device = -1;
    bool active = false;

    cudaError_t release() {
        auto* p = storage;
        storage = nullptr;
        capacity = 0;
        return p ? cudaFree(p) : cudaSuccess;
    }
};
thread_local Workspace work;
} // namespace
#endif

extern "C" int tarnik_exlr8_projection_scope(uint32_t enter) {
#ifdef __CUDACC__
    if (enter > 1 || work.active == bool(enter)) return -1;
    work.active = bool(enter);
    work.device = -1;
    return work.release();
#else
    (void)enter;
    return 0;
#endif
}

// All host slices are borrowed only for this call. The Rust caller discards
// output on error. Outside a CLI scope each call frees its own allocation.
extern "C" int tarnik_exlr8_project(
    const uint8_t* codes, size_t bytes, size_t stride, const float* input,
    const float* suh, size_t rows, const float* svh, float* output, size_t cols,
    uint32_t book, uint32_t twice_k, uint32_t down) {
    using namespace tarnik::exlr8;
    if (book > 1 || down > 1) return -1;
    Projection p{codes, bytes, stride, input, suh, rows, svh, output, cols,
                 Codebook(book), twice_k, bool(down)};
#ifndef __CUDACC__
    return project_host(p) ? 0 : -1;
#else
    if (!detail::valid_projection(p) ||
        rows + cols > (SIZE_MAX - bytes) / (2 * sizeof(float))) return -1;

    if (work.active) {
        int device;
        const auto status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        if (work.device >= 0 && work.device != device) return cudaErrorInvalidDevice;
        work.device = device;
    }
    const size_t needed = bytes + 2 * (rows + cols) * sizeof(float);
    if (needed > work.capacity) {
        // Release before growing to avoid holding two large allocations.
        const auto released = work.release();
        if (released != cudaSuccess) return released;
        uint8_t* data = nullptr;
        const auto status = cudaMalloc(&data, needed);
        if (status != cudaSuccess) return status;
        work.storage = data;
        work.capacity = needed;
    }
    auto* storage = work.storage;
    const auto run = [&]() -> cudaError_t {
        auto* x = reinterpret_cast<float*>(storage + bytes);
        p.codes = storage;
        p.x = x;
        p.suh = x + rows;
        p.svh = x + 2 * rows;
        p.y = x + 2 * rows + cols;
        auto err = cudaMemcpy(storage, codes, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(x, input, rows * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(x + rows, suh, rows * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(x + 2 * rows, svh, cols * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = launch_projection(p, nullptr);
        if (err != cudaSuccess) return err;
        // Blocking D2H on the same stream also waits for the kernel.
        return cudaMemcpy(output, p.y, cols * sizeof(float), cudaMemcpyDeviceToHost);
    };
    const auto result = run();
    if (result == cudaSuccess && work.active) return 0;
    const auto released = work.release();
    return result == cudaSuccess ? released : result;
#endif
}
