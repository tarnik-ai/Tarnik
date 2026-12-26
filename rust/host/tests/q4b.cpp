// CPU only. Use the native loader and substitute host memory for its CUDA calls.
#include "model_format.hpp"
#include "tarnik_host.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace q4;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1;
#define CUDA_CHECK(expr) assert((expr) == cudaSuccess)
const char* cudaGetErrorString(int) { return "copy failed"; }
int cudaMalloc(void** out, size_t n) { return !(*out = std::malloc(n)); }
void cudaFree(void* p) { std::free(p); }
int cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    assert(kind == cudaMemcpyHostToDevice && n <= (256ULL << 20));
    std::memcpy(dst, src, n);
    return cudaSuccess;
}

#include "q4b.inc"

int main(int argc, char** argv) {
    assert(argc == 2);
    const char* path = argv[1];
    constexpr size_t start = 512 * 1024, bytes = 8192;
    static_assert(sizeof(Q4BHeader) == 32 && sizeof(TensorEntry) == 184);
    Q4BHeader h{Q4B_MAGIC, Q4B_VERSION, 2, start, start + bytes + 1};
    TensorEntry scale{"scale", start + bytes, 1, 2, 0, {}};
    TensorEntry bank{"bank", start, bytes, 3, 2, {64, bytes / 64}};
    std::vector<uint8_t> data(bytes + 1);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (i * 37 + 7) & 255;
    auto write_file = [&] {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h), sizeof(h));
        out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
        out.write(reinterpret_cast<const char*>(&bank), sizeof(bank));
        out.seekp(start);
        out.write(reinterpret_cast<const char*>(data.data()), data.size());
        assert(out.good());
    };
    write_file();
    {
        Q4BGpuBundle bundle;
        bundle.load(path);
        assert(bundle.ptrs.size() == 2 && bundle.total_data_bytes == data.size());
        assert(bundle.get<uint8_t>("bank") == bundle.d_base);
        assert(bundle.get<uint8_t>("scale") == bundle.get<uint8_t>("bank") + bytes);
        assert(std::memcmp(bundle.d_base, data.data(), data.size()) == 0);
    }
#ifdef TARNIK_RUST_HOST
    int calls = 0;
    auto reject = [](void* ctx, const uint8_t*, size_t, const TarnikQ4BEntry*, uint32_t) {
        ++*static_cast<int*>(ctx);
        return "transfer rejected";
    };
    assert(!std::strcmp(tarnik_upload_q4b(path, &calls, reject), "transfer rejected"));
    assert(calls == 1);
    std::ifstream maps("/proc/self/maps");
    assert(maps.good());
    for (std::string row; std::getline(maps, row);)
        assert(row.find(path) == std::string::npos);

    assert(!truncate(path, h.total_file_bytes - 1));
    assert(tarnik_upload_q4b(path, &calls, reject));
    for (uint64_t offset : {start - 64, start, start + bytes - 1, start + bytes + 64}) {
        scale.offset = offset;
        write_file();
        assert(tarnik_upload_q4b(path, &calls, reject));
    }
    assert(calls == 1);
#endif
}
