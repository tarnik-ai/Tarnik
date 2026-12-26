// SPDX-License-Identifier: Apache-2.0
// Rust tile and single-projection fixtures. Only --gpu can launch a kernel.
#include "../csrc/exlr8_projection.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

using namespace tarnik::exlr8;

static void check(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "EXLR8 fixture failed\n");
        std::exit(1);
    }
}

#ifdef __CUDACC__
static void gpu(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "EXLR8 CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
#endif

static void batch(Codebook book, unsigned k, std::mt19937& rng) {
    const size_t stride = 16 * k;
    const size_t n = 3 + stride * 8 + 64; // golden, zero, ones, each single bit, random
    const size_t bytes = n * stride, elements = n * 256;
    check(detail::tile_count(book, k, bytes, elements) == n);
    check(!detail::tile_count(book, k, bytes - 1, elements));
    check(!detail::tile_count(book, k, bytes + 1, elements));
    check(!detail::tile_count(book, k, bytes, elements - 1));
    check(!detail::tile_count(book, k, bytes, elements + 1));

    std::vector<uint8_t> raw(bytes);
    for (size_t i = 0; i < stride; ++i) {
        raw[i] = uint8_t(37 * i + 11);
        raw[2 * stride + i] = 255;
    }
    for (size_t bit = 0; bit < stride * 8; ++bit)
        raw[(bit + 3) * stride + bit / 8] = uint8_t(1u << (bit % 8));
    for (size_t i = bytes - 64 * stride; i < bytes; ++i) raw[i] = uint8_t(rng());

    constexpr float guard = -999.0f;
    std::vector<float> out(elements + 2, guard);
#ifdef __CUDACC__
    uint8_t* src = nullptr;
    float* dst = nullptr;
    const size_t out_size = out.size() * sizeof(float);
    gpu(cudaMalloc(&src, bytes));
    gpu(cudaMalloc(&dst, out_size));
    gpu(cudaMemcpy(src, raw.data(), bytes, cudaMemcpyHostToDevice));
    gpu(cudaMemcpy(dst, out.data(), out_size, cudaMemcpyHostToDevice));
    gpu(launch_decode_tiles(src, bytes, dst + 1, elements, book, k, nullptr));
    gpu(cudaStreamSynchronize(nullptr));
    gpu(cudaMemcpy(out.data(), dst, out_size, cudaMemcpyDeviceToHost));
    gpu(cudaFree(dst));
    gpu(cudaFree(src));
#else
    for (size_t tile = 0; tile < n; ++tile)
        for (unsigned lane = 0; lane < 128; ++lane)
            detail::decode_pair(raw.data() + tile * stride, out.data() + 1 + 256 * tile, book, k, lane);
#endif
    check(out.front() == guard && out.back() == guard);
    check(std::fwrite(raw.data(), 1, bytes, stdout) == bytes);
    check(std::fwrite(out.data() + 1, sizeof(float), elements, stdout) == elements);
}

// One synthetic expert supplied by the Rust projection test. The extra byte
// exercises unaligned compressed loads. Floats share one guarded buffer.
static void projection() {
    uint32_t header[6];
    check(std::fread(header, sizeof(uint32_t), 6, stdin) == 6);
    const unsigned rows = header[0], cols = header[1], stride = header[2];
    const unsigned book = header[3], k = header[4], down = header[5];
    check(rows && rows <= 8192 && cols && cols <= 8192 && stride && stride <= (1u << 20));
    const size_t bytes = (down ? rows : cols) / 128 * stride;
    constexpr float guard = -999.0f;
    std::vector<uint8_t> codes(bytes + 1);
    std::vector<float> data(2 * rows + 2 * cols + 2, guard);
    check(std::fread(codes.data() + 1, 1, bytes, stdin) == bytes);
    check(std::fread(data.data(), sizeof(float), 2 * rows + cols, stdin) == 2 * rows + cols);
    auto args = [&](const uint8_t* src, float* x) {
        return Projection{src + 1, bytes, stride, x, x + rows, rows, x + 2 * rows,
                          x + 2 * rows + cols + 1, cols, Codebook(book), k, bool(down)};
    };
    const auto host = args(codes.data(), data.data());
    const auto reject = [&](auto field, auto value) {
        auto bad = host;
        bad.*field = value;
        check(!detail::valid_projection(bad));
    };
    reject(&Projection::bytes, bytes - 1);
    reject(&Projection::bytes, bytes + 1);
    reject(&Projection::unit_stride, stride - 1);
    reject(&Projection::unit_stride, 0);
    reject(&Projection::rows, rows - 1);
    reject(&Projection::cols, cols + 1);
    reject(&Projection::rows, SIZE_MAX - 127);
    reject(&Projection::cols, SIZE_MAX - 127);
    reject(&Projection::bytes, SIZE_MAX);
    reject(&Projection::codes, reinterpret_cast<const uint8_t*>(UINTPTR_MAX - 7));
    reject(&Projection::x, reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(host.x) + 1));
    reject(&Projection::suh, nullptr);
    reject(&Projection::svh, host.y);
    reject(&Projection::y, data.data());
    reject(&Projection::book, Codebook(2));
    reject(&Projection::twice_k, 0);
    auto truncated = host;
    --truncated.bytes;
    check(!project_host(truncated) && host.y[0] == guard);
#ifdef __CUDACC__
    uint8_t* src = nullptr;
    float* buf = nullptr;
    const size_t size = data.size() * sizeof(float);
    gpu(cudaMalloc(&src, codes.size()));
    gpu(cudaMalloc(&buf, size));
    gpu(cudaMemcpy(src, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    gpu(cudaMemcpy(buf, data.data(), size, cudaMemcpyHostToDevice));
    gpu(launch_projection(args(src, buf), nullptr));
    gpu(cudaStreamSynchronize(nullptr));
    gpu(cudaMemcpy(data.data(), buf, size, cudaMemcpyDeviceToHost));
    gpu(cudaFree(buf));
    gpu(cudaFree(src));
#else
    check(project_host(host));
#endif
    check(host.y[-1] == guard && host.y[cols] == guard);
    check(std::fwrite(host.y, sizeof(float), cols, stdout) == cols);
}

int main(int argc, char** argv) {
#ifdef __CUDACC__
    check(argc >= 2 && std::string_view(argv[1]) == "--gpu");
    ++argv;
    --argc;
#endif
    if (argc == 2 && std::string_view(argv[1]) == "--projection") {
        projection();
        return 0;
    }
    check(argc == 1);
    constexpr auto pair = Codebook::Pmul1xF16;
    check(!detail::tile_count(Codebook(2), 2, 32, 256));
    check(!detail::tile_count(Codebook::Mul1F16, 3, 48, 256));
    check(!detail::tile_count(pair, 0, 0, 256));
    check(!detail::tile_count(pair, 13, 208, 256));
    check(!detail::tile_count(pair, 1, 0, 0));
    check(!detail::tile_count(pair, 1, 16ull << 31, 256ull << 31));

    std::vector<int16_t> tables;
    for (unsigned i = 0; i < (1u << 16); ++i) tables.push_back(int16_t(detail::mul1(i)));
    for (unsigned i = 0; i < (1u << 20); ++i) {
        const auto v = detail::pmul1x(i);
        tables.push_back(int16_t(v.first));
        tables.push_back(int16_t(v.second));
    }
    check(std::fwrite(tables.data(), sizeof(int16_t), tables.size(), stdout) == tables.size());

    std::mt19937 rng(42);
    for (unsigned k = 2; k <= 12; k += 2) batch(Codebook::Mul1F16, k, rng);
    for (unsigned k = 1; k <= 12; ++k) batch(pair, k, rng);
    check(!std::fflush(stdout));
}
