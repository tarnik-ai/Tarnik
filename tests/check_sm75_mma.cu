// Tarnik instruction probe. Turing adapters from santarinto, qwen4_fast #23 (c925f0ce).
// Build with e.g. nvcc -arch=sm_75 tests/check_sm75_mma.cu -o /tmp/check-mma
// Compare every accumulator lane to a scalar product. Does not enable the IQ worker.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>

__device__ __forceinline__ void mma_m8n8k16_s8(
    int& d0, int& d1, uint32_t a, uint32_t b
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a), "r"(b)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    // The two M=8 halves share B. Every lane participates in both instructions.
    mma_m8n8k16_s8(d0, d1, a0, b0);
    mma_m8n8k16_s8(d2, d3, a1, b0);
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    // Accumulate the second K=16 slice into the same M halves.
    mma_m16n8k16_s8(d0, d1, d2, d3, a0, a1, b0);
    mma_m16n8k16_s8(d0, d1, d2, d3, a2, a3, b1);
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    mma_m16n8k8_f16(d0, d1, d2, d3, a0, a1, b0);
    mma_m16n8k8_f16(d0, d1, d2, d3, a2, a3, b1);
}

__host__ __device__ int value(int row, int k, int seed) {
    return (row * 17 + k * 7 + k * row + seed) % 23 - 11;
}

__device__ uint32_t i8(int row, int k, int seed) {
    uint32_t word = 0;
    for (int i = 0; i < 4; ++i) word |= uint32_t(uint8_t(value(row, k + i, seed))) << (8 * i);
    return word;
}

__device__ uint32_t f16(int row, int k, int seed) {
    return __half_as_ushort(__int2half_rn(value(row, k, seed))) |
           uint32_t(__half_as_ushort(__int2half_rn(value(row, k + 1, seed)))) << 16;
}

__global__ void probe(int* errors) {
    int seed = blockIdx.x, r = threadIdx.x / 4, lane = threadIdx.x % 4;
    int d[4]{}, e[4]{};
    float f[4]{};
    int k = lane * 4;
    mma_m16n8k32_s8(d[0], d[1], d[2], d[3], i8(r, k, seed), i8(r+8, k, seed),
                     i8(r, k+16, seed), i8(r+8, k+16, seed), i8(r, k, 3), i8(r, k+16, 3));
    mma_m16n8k16_s8(e[0], e[1], e[2], e[3], i8(r, k, seed), i8(r+8, k, seed), i8(r, k, 3));
    k = lane * 2;
    mma_m16n8k16_f16(f[0], f[1], f[2], f[3], f16(r, k, seed), f16(r+8, k, seed),
                      f16(r, k+8, seed), f16(r+8, k+8, seed), f16(r, k, 3), f16(r, k+8, 3));
    for (int i = 0; i < 4; ++i) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            sum += value(r + 8 * (i / 2), j, seed) * value(2 * lane + i % 2, j, 3);
            if (j == 15 && (e[i] != sum || f[i] != sum)) atomicAdd(errors, 1);
        }
        if (d[i] != sum) atomicAdd(errors, 1);
    }
}

int main() {
    int* errors = nullptr;
    if (cudaMallocManaged(&errors, sizeof(int)) != cudaSuccess) return 2;
    *errors = 0;
    probe<<<23, 32>>>(errors);
    cudaError_t rc = cudaDeviceSynchronize();
    if (rc != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(rc)); return 2; }
    int failed = *errors;
    cudaFree(errors);
    printf("23 warps, 3 instructions, 128 outputs per warp each, error groups=%d\n", failed);
    return failed != 0;
}
