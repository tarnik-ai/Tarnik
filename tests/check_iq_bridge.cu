// Tarnik preflight for qwen4_fast #103. Verify ordering and slot reuse before
// attempting a model split. Default requires two GPUs. --loopback tests two
// streams on a single GPU and cannot validate cross-device event semantics.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#define CHECK(expr) do { cudaError_t rc = (expr); if (rc != cudaSuccess) { \
    fprintf(stderr, "%d: %s: %s\n", __LINE__, #expr, cudaGetErrorString(rc)); return 1; } } while (0)

__global__ void verify(const unsigned char* data, size_t n, unsigned char expected, int* bad) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (data[i] != expected) { atomicExch(bad, 1); return; }
    }
}

int main(int argc, char** argv) {
    bool loopback = argc == 2 && !strcmp(argv[1], "--loopback");
    if (!loopback && argc != 1) return 2;
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    const int front = loopback ? 0 : 1;
    if (devices <= front) { puts("SKIP: two visible CUDA devices required"); return 77; }
    // Two BF16 [rows,8192] arrays, int64 IDs, and Q8_1 blocks for small batches.
    auto bytes = [](size_t rows) { return rows * (2 * 8192 * 2 + 8 + (rows <= 64 ? 256 * 36 : 0)); };
    const size_t capacity = bytes(4096);
    cudaStream_t streams[2];
    cudaEvent_t events[2][2];
    unsigned char *slots, *data[2];
    int* bad;
    CHECK(cudaSetDevice(0));
    CHECK(cudaMalloc(&bad, sizeof(int)));
    CHECK(cudaMemset(bad, 0, sizeof(int)));
    CHECK(cudaHostAlloc(&slots, 2 * capacity, cudaHostAllocPortable));
    for (int side : {0, 1}) {
        CHECK(cudaSetDevice(side ? front : 0));
        CHECK(cudaMalloc(&data[side], capacity));
        CHECK(cudaStreamCreate(&streams[side]));
        for (auto& event : events[side]) CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    int seq = 0;
    for (int rows : {1, 8, 64, 65, 4096, 4096, 128, 4096, 64, 1}) {
        int slot = seq % 2;
        size_t n = bytes(rows);
        unsigned char* host = slots + slot * capacity;
        CHECK(cudaSetDevice(front));
        if (seq >= 2) CHECK(cudaStreamWaitEvent(streams[1], events[0][slot], 0));
        CHECK(cudaMemsetAsync(data[1], ++seq, n, streams[1]));
        CHECK(cudaMemcpyAsync(host, data[1], n, cudaMemcpyDeviceToHost, streams[1]));
        CHECK(cudaEventRecord(events[1][slot], streams[1]));
        CHECK(cudaSetDevice(0));
        CHECK(cudaStreamWaitEvent(streams[0], events[1][slot], 0));
        CHECK(cudaMemcpyAsync(data[0], host, n, cudaMemcpyHostToDevice, streams[0]));
        CHECK(cudaEventRecord(events[0][slot], streams[0]));
        verify<<<256, 256, 0, streams[0]>>>(data[0], n, seq, bad);
        CHECK(cudaGetLastError());
    }
    int failed;
    CHECK(cudaStreamSynchronize(streams[0]));
    CHECK(cudaMemcpy(&failed, bad, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(bad));
    CHECK(cudaFreeHost(slots));
    for (int side : {0, 1}) {
        CHECK(cudaSetDevice(side ? front : 0));
        for (auto event : events[side]) CHECK(cudaEventDestroy(event));
        CHECK(cudaStreamDestroy(streams[side]));
        CHECK(cudaFree(data[side]));
    }
    printf("%s: %d transfers, data mismatch=%d\n", loopback ? "loopback" : "two GPUs", seq, failed);
    return failed;
}
