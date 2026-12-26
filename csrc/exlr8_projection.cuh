// SPDX-License-Identifier: Apache-2.0
// Tarnik's single-expert reference operator. EXLR8 v4 (MIT OR Apache-2.0):
// https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#tiles
#pragma once
#include "kernels_exlr8.cuh"
#include <cmath>

namespace tarnik::exlr8 {

// One verified expert projection. Codes include the last unit's padding, if any.
// Both scales are expanded signed vectors. The caller checks buffer extents,
// finite inputs and results, and keeps the buffers alive through stream completion.
struct Projection {
    const uint8_t* codes;
    size_t bytes, unit_stride;
    const float* x;
    const float* suh;
    size_t rows;      // x and suh lengths
    const float* svh;
    float* y;
    size_t cols;      // svh and y lengths
    Codebook book;
    unsigned twice_k;
    bool down;
};

namespace detail {

inline bool valid_projection(const Projection& p) {
    if (!p.rows || !p.cols || p.rows % 128 || p.cols % 128 || p.cols / 128 > 0x7fffffff ||
        p.rows > PTRDIFF_MAX / sizeof(float) || p.cols > PTRDIFF_MAX / sizeof(float) ||
        p.bytes > PTRDIFF_MAX)
        return false;
    const size_t tile = 16ull * p.twice_k;
    if (!tile_count(p.book, p.twice_k, tile, 256)) return false;
    const size_t h = p.down ? p.cols : p.rows;
    const size_t units = (p.down ? p.rows : p.cols) / 128;
    if (h / 2 > (SIZE_MAX - 65535) / tile) return false;
    const size_t unit = h / 2 * tile;
    if (p.unit_stride != unit && p.unit_stride != (unit + 65535) / 65536 * 65536) return false;
    if (p.bytes % p.unit_stride || p.bytes / p.unit_stride != units) return false;

    const auto dst = reinterpret_cast<uintptr_t>(p.y);
    const size_t out = p.cols * sizeof(float);
    if (!dst || dst % alignof(float) || dst > UINTPTR_MAX - out) return false;
    const auto readable = [&](const void* data, size_t size, size_t alignment) {
        const auto a = reinterpret_cast<uintptr_t>(data);
        return a && !(a % alignment) && a <= UINTPTR_MAX - size &&
               (a + size <= dst || dst + out <= a);
    };
    return readable(p.codes, p.bytes, 1) &&
           readable(p.x, p.rows * sizeof(float), alignof(float)) &&
           readable(p.suh, p.rows * sizeof(float), alignof(float)) &&
           readable(p.svh, out, alignof(float));
}

struct ProjectionScratch {
    float x[128], sum[128], tiles[8][256];
};

#ifdef __CUDACC__
#define TARNIK_PROJ_HD __host__ __device__ inline
#else
#define TARNIK_PROJ_HD inline
#endif

TARNIK_PROJ_HD void barrier() {
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
}

TARNIK_PROJ_HD void hadamard(float* v, unsigned lane, unsigned step) {
    for (unsigned span = 1; span < 128; span *= 2) {
        for (unsigned t = lane; t < 64; t += step) {
            const unsigned j = t + (t / span) * span;
            const float a = v[j], b = v[j + span];
            v[j] = a + b;
            v[j + span] = a - b;
        }
        barrier();
    }
    for (unsigned j = lane; j < 128; j += step)
        v[j] /= 0x1.6a09e6p+3f;  // sqrt(128) rounded to fp32
    barrier();
}

// One 128-column result. The host iterates lanes serially at each barrier.
TARNIK_PROJ_HD void project_block(const Projection& p, size_t col, ProjectionScratch& s,
                                  unsigned lane, unsigned step) {
    const size_t tile = 16 * p.twice_k;
    for (unsigned c = lane; c < 128; c += step) s.sum[c] = 0;
    for (size_t row = 0; row < p.rows / 128; ++row) {
        for (unsigned i = lane; i < 128; i += step) {
            const size_t j = 128 * row + i;
            s.x[i] = p.x[j] * p.suh[j];
        }
        barrier();
        hadamard(s.x, lane, step);

        // Gate/up units index outputs. Down units index inputs.
        const size_t unit = p.down ? row : col;
        const size_t block = p.down ? col : row;
        const auto* src = p.codes + unit * p.unit_stride + block * 64 * tile;
        for (unsigned r = 0; r < 8; ++r) {
            for (unsigned i = lane; i < 8 * 128; i += step) {
                const unsigned t = i / 128;
                decode_pair(src + (8 * r + t) * tile, s.tiles[t], p.book, p.twice_k, i % 128);
            }
            barrier();
            for (unsigned c = lane; c < 128; c += step) {
                float v = s.sum[c];
                // Keep the accumulation order explicit even in fast-math builds.
                for (unsigned k = 0; k < 16; ++k)
                    v = fmaf(s.x[16 * r + k], s.tiles[c / 16][16 * k + c % 16], v);
                s.sum[c] = v;
            }
            barrier();
        }
    }
    hadamard(s.sum, lane, step);
    for (unsigned c = lane; c < 128; c += step) {
        const size_t j = 128 * col + c;
        p.y[j] = s.sum[c] * p.svh[j];
    }
}
#undef TARNIK_PROJ_HD

#ifdef __CUDACC__
static __global__ void project_kernel(Projection p) {
    __shared__ ProjectionScratch scratch;
    project_block(p, blockIdx.x, scratch, threadIdx.x, 128);
}
#endif

} // namespace detail

inline bool project_host(const Projection& p) {
    if (!detail::valid_projection(p)) return false;
    detail::ProjectionScratch scratch;
    for (size_t col = 0; col < p.cols / 128; ++col)
        detail::project_block(p, col, scratch, 0, 1);
    return true;
}

#ifdef __CUDACC__
// Device pointers only. The caller must check asynchronous completion errors.
inline cudaError_t launch_projection(const Projection& p, cudaStream_t stream) {
    if (!detail::valid_projection(p)) return cudaErrorInvalidValue;
    detail::project_kernel<<<unsigned(p.cols / 128), 128, 0, stream>>>(p);
    return cudaGetLastError();
}
#endif

} // namespace tarnik::exlr8
