// SPDX-License-Identifier: Apache-2.0
// Tarnik's independent implementation of the EXLR8 v4 unrotated tile format.
// Specification (MIT OR Apache-2.0), copyright 2026 The exlr8 authors:
// https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#decode
#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define TARNIK_EXLR8_HD __host__ __device__ inline
#else
#define TARNIK_EXLR8_HD inline
#endif

namespace tarnik::exlr8 {

enum class Codebook { Mul1F16, Pmul1xF16 };

namespace detail {

// Width in half-bit units, i.e. 3 for K1.5. One block per complete 16x16 tile.
inline unsigned tile_count(Codebook book, unsigned twice_k, size_t bytes, size_t elements) {
    if (book != Codebook::Mul1F16 && book != Codebook::Pmul1xF16) return 0;
    if (!twice_k || twice_k > 12 || (book == Codebook::Mul1F16 && twice_k % 2))
        return 0;
    const unsigned stride = 16 * twice_k;
    const size_t n = bytes / stride;
    if (bytes % stride || n > 0x7fffffff || n > SIZE_MAX / (256 * sizeof(float)) ||
        elements != n * 256)
        return 0;
    return static_cast<unsigned>(n);
}

// Swapping each pair of little-endian 16-bit words then reading MSB-first
// is equivalent to reading a little-endian 32-bit word MSB-first.
TARNIK_EXLR8_HD uint32_t word(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

TARNIK_EXLR8_HD int sum16(uint32_t x) {
    return int(x & 255) + int((x >> 8) & 255);
}

TARNIK_EXLR8_HD int mul1(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    return sum16(x) + sum16(x >> 16) - 510;
}

struct Pair { int first, second; };

TARNIK_EXLR8_HD Pair pmul1x(uint32_t state) {
    const uint32_t x = state * 0x13755EC1u;
    const uint32_t y = state * 0xF8D9B559u;
    return {sum16(x) + sum16(y >> 16) - 510, sum16(x >> 16) + sum16(y) - 510};
}

// Lane 0..127 owns one column of two adjacent output rows. Invert the stream
// permutation so each half warp stores contiguous floats in each of its rows.
TARNIK_EXLR8_HD void decode_pair(const uint8_t* src, float* dst, Codebook book,
                                unsigned twice_k, unsigned lane) {
    const unsigned r = lane / 16, c = lane % 16;
    const unsigned pair = 16 * (c % 8) + 4 * (r % 4) + 2 * (c / 8) + r / 4;
    // Last bit of the pair. Both 16-bit states (or the shared 20-bit state)
    // fit in a 32-bit suffix. The first word wraps to the end of this tile.
    const unsigned last = (pair + 1) * twice_k - 1;
    const unsigned i = last / 32;
    const unsigned prev = i ? i - 1 : 4 * twice_k - 1;
    const uint64_t window = (uint64_t(word(src + prev * 4)) << 32) | word(src + i * 4);
    const uint32_t suffix = uint32_t(window >> (31 - last % 32));
    const Pair v = book == Codebook::Pmul1xF16
        ? pmul1x(suffix & 0xfffff)
        : Pair{mul1((suffix >> (twice_k / 2)) & 0xffff), mul1(suffix & 0xffff)};
    constexpr float scale = 887.0f / 131072.0f;  // fp16 0x1EEE, exact product in fp32
    dst[32 * r + c] = v.first * scale;
    dst[32 * r + c + 16] = v.second * scale;
}

#ifdef __CUDACC__
static __global__ void decode_tiles(const uint8_t* src, float* dst, Codebook book, unsigned twice_k) {
    const size_t tile = blockIdx.x;
    decode_pair(src + tile * 16 * twice_k, dst + tile * 256, book, twice_k, threadIdx.x);
}
#endif

} // namespace detail

#ifdef __CUDACC__
// Device buffers must be disjoint and valid until the stream finishes. Output is
// tile-major fp32 [tile][input][output], before Hadamard transforms and scales.
// Returns launch status only. The caller checks asynchronous completion errors.
inline cudaError_t launch_decode_tiles(const uint8_t* src, size_t bytes, float* dst, size_t elements,
                                       Codebook book, unsigned twice_k, cudaStream_t stream) {
    const unsigned n = detail::tile_count(book, twice_k, bytes, elements);
    if (!src || !dst || !n) return cudaErrorInvalidValue;
    detail::decode_tiles<<<n, 128, 0, stream>>>(src, dst, book, twice_k);
    return cudaGetLastError();
}
#endif

} // namespace tarnik::exlr8
#undef TARNIK_EXLR8_HD
