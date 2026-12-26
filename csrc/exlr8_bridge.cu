// SPDX-License-Identifier: Apache-2.0
// Synchronous single-projection entry point for Rust's EXLR8 examples.
#include "exlr8_projection.cuh"

// All pointers are borrowed host slices. No allocation or pending work escapes
// the call. On any error the Rust caller discards the output.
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

    uint8_t* storage = nullptr;
    const auto status = cudaMalloc(&storage, bytes + 2 * (rows + cols) * sizeof(float));
    if (status != cudaSuccess) return status;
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
    const auto released = cudaFree(storage);
    return result == cudaSuccess ? released : result;
#endif
}
