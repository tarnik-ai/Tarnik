// CPU stand-in for the pinned allocation. The large copy is opt-in.
#include "tarnik_host.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>
using namespace std;
constexpr size_t PLE_HEAD_DIM = 128;
constexpr size_t width = 1250028ULL * PLE_HEAD_DIM;
constexpr size_t total = 128 * width;
constexpr int cudaHostAllocMapped = 1;
#define Q4F_FSEEK64 fseeko
#define Q4F_FTELL64 ftello
#define CUDA_CHECK(expr) assert((expr) == 0)
int cudaHostAlloc(uint8_t** dst, size_t bytes, int flags) {
    assert(bytes == total && flags == cudaHostAllocMapped);
    *dst = static_cast<uint8_t*>(malloc(bytes));
    return !*dst;
}
int cudaHostGetDevicePointer(uint8_t** dst, uint8_t* ptr, int) { *dst = ptr; return 0; }
void cudaFreeHost(uint8_t* ptr) { free(ptr); }
#include "fp8.inc"

int main(int argc, char** argv) {
    assert(argc == 2);
    string dir = argv[1];
#ifdef TARNIK_RUST_HOST
    int calls = 0;
    auto fail = [](void* ctx, size_t n) -> uint8_t* {
        ++*static_cast<int*>(ctx);
        assert(n == total);
        return nullptr;
    };
    assert(tarnik_load_fp8_ple(dir.c_str(), &calls, fail) && calls == 0);
#endif
    // Reverse physical order to test that destinations use the logical IDs.
    string header = "{";
    for (unsigned i = 0; i < 128; ++i) {
        if (i) header += ",";
        header += "\"ngram_embedding.shard_" + to_string(127 - i) +
                  ".weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1250028,128],\"data_offsets\":[" +
                  to_string(i * width) + "," + to_string((i + 1) * width) + "]}";
    }
    header += "}";
    uint64_t len = header.size();
    FILE* fp = fopen((dir + "/test.safetensors").c_str(), "wb");
    assert(fp && fwrite(&len, sizeof(len), 1, fp) == 1);
    assert(fwrite(header.data(), 1, len, fp) == len);
    for (unsigned i = 0; i < 128; ++i) {
        assert(fseeko(fp, 8 + len + (i + 1) * width - 1, SEEK_SET) == 0);
        assert(fputc(i + 1, fp) != EOF);
    }
    assert(fclose(fp) == 0);
#ifdef TARNIK_RUST_HOST
    assert(tarnik_load_fp8_ple(dir.c_str(), &calls, fail) && calls == 1);
#endif
    const char* large = getenv("TARNIK_TEST_FP8_TABLE");
    if (!large || strcmp(large, "1") != 0) return 0;
    PleHostTable table;
    table.load_from_safetensors_dir(dir);
    assert(table.total_bytes == total && table.h_ptr == table.d_ptr);
    for (unsigned i = 0; i < 128; ++i)
        assert(table.h_ptr[(i + 1) * width - 1] == 128 - i);
}
