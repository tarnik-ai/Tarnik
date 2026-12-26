// SPDX-License-Identifier: Apache-2.0
// The CPU reference implements the arithmetic. Only the synchronous bridge
// sees the CUDA tracing doubles below. This test never links a device runtime.
#include "../csrc/exlr8_projection.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
constexpr int cudaErrorInvalidDevice = 10;
static thread_local int device, allocations, frees, copies, fail;
static thread_local uint8_t* memory;

static int cudaGetDevice(int* out) { *out = device; return 0; }
static int cudaMalloc(uint8_t** out, size_t n) {
    assert(!memory);
    *out = memory = static_cast<uint8_t*>(std::malloc(n));
    assert(memory);
    ++allocations;
    return 0;
}
static int cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    assert(memory);
    ++copies;
    if (fail && kind == cudaMemcpyDeviceToHost) return 11;
    std::memcpy(dst, src, n);
    return 0;
}
static int cudaFree(uint8_t* p) {
    assert(p && p == memory);
    std::free(p);
    memory = nullptr;
    ++frees;
    return fail ? 12 : 0;
}
namespace tarnik::exlr8 {
static int launch_projection(const Projection& p, void* stream) {
    assert(!stream && p.codes == memory);
    return project_host(p) ? 0 : 13;
}
}
#define __CUDACC__
#include "../csrc/exlr8_bridge.cu"
#undef __CUDACC__

static int project(size_t rows, unsigned seed) {
    using namespace tarnik::exlr8;
    std::vector<uint8_t> codes(rows * 32);
    std::vector<float> x(rows), s(rows, 1), v(128, 1), y(128), ref(128);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(13 * i + seed);
    for (size_t i = 0; i < rows; ++i) x[i] = float((i + seed) % 7) / 8;
    Projection p{codes.data(), codes.size(), codes.size(), x.data(), s.data(), rows,
                 v.data(), ref.data(), 128, Codebook::Mul1F16, 4, false};
    assert(project_host(p));
    int rc = tarnik_exlr8_project(p.codes, p.bytes, p.unit_stride, p.x, p.suh, rows,
                                  p.svh, y.data(), p.cols, 0, p.twice_k, 0);
    if (!rc) assert(!std::memcmp(y.data(), ref.data(), 128 * sizeof(float)));
    return rc;
}

static void scoped() {
    assert(tarnik_exlr8_projection_scope(1) == 0);
    assert(tarnik_exlr8_projection_scope(1) == -1);
    assert(!project(128, 1) && !project(128, 2) && allocations == 1);
    assert(!project(256, 3) && !project(128, 4) && allocations == 2 && frees == 1);
    device = 1;
    assert(project(128, 5) == cudaErrorInvalidDevice && device == 1 && copies == 20);
    device = 0;
    fail = 1;
    assert(project(128, 6) == 11 && frees == 2 && !memory);
    fail = 0;
    assert(!project(128, 7) && allocations == 3);
}

int main() {
    scoped();
    std::thread other([] {
        scoped();
        fail = 1;
        assert(tarnik_exlr8_projection_scope(0) == 12 && !memory && frees == 3);
    });
    other.join();
    assert(!project(128, 8) && allocations == 3);
    assert(tarnik_exlr8_projection_scope(0) == 0 && !memory && frees == 3);
    assert(!project(128, 9) && !memory && frees == 4);
    std::puts("CPU projection workspace reuse, growth, isolation, errors and cleanup passed");
}
