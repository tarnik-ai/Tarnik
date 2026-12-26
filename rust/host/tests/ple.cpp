// CPU-only cross-check against the native GGUF parser and synthetic fixtures
// from tools/ple_row_golden.py. No CUDA runtime or model weights are required.
#include "ple_table_iq.hpp"
#include "tarnik_host.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "PLE RAM test failed on line %d: %s\n", __LINE__, #expr); \
    return 1; \
} } while (false)

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string dir = std::string(argv[1]) + "/";
    for (const char* file : {"synth_IQ4_NL", "synth_Q8_0", "synth_BF16",
                             "two_tensors", "two_adjacent_reversed"}) {
        const auto path = dir + file + ".gguf";
        q4iq::PleGgufInfo p;
        CHECK(q4iq::ple_parse_gguf(path, p, true));
        CHECK(p.table_bytes && p.table_bytes <= (1U << 20));
        const size_t n = static_cast<size_t>(p.table_bytes);
        std::vector<uint8_t> expected(n), guarded(n + 2, 0xa5);
        std::ifstream input(path, std::ios::binary);
        CHECK(input.seekg(p.data_off).read(reinterpret_cast<char*>(expected.data()), n));
        auto* dst = guarded.data() + 1;
        const auto load = [&](uint64_t off, uint64_t rows, uint32_t dtype, size_t bytes) {
            return tarnik_load_ple_ram(path.c_str(), off, rows, dtype, dst, bytes);
        };
        CHECK(load(p.data_off + 1, p.rows, p.ggml_type, n));
        CHECK(load(p.data_off, p.rows + 1, p.ggml_type, n));
        CHECK(load(p.data_off, p.rows, p.ggml_type + 1, n));
        CHECK(load(p.data_off, p.rows, p.ggml_type, n - 1));
        CHECK(load(p.data_off, p.rows, p.ggml_type, n + 1));
        CHECK(tarnik_load_ple_ram(nullptr, p.data_off, p.rows, p.ggml_type, dst, n));
        CHECK(tarnik_load_ple_ram(path.c_str(), p.data_off, p.rows, p.ggml_type, nullptr, n));
        CHECK(std::all_of(guarded.begin(), guarded.end(), [](uint8_t c) { return c == 0xa5; }));
        CHECK(!load(p.data_off, p.rows, p.ggml_type, n));
        CHECK(guarded.front() == 0xa5 && guarded.back() == 0xa5);
        CHECK(std::equal(expected.begin(), expected.end(), dst));
        std::printf("%s matched %zu bytes\n", file, n);
    }
    for (const char* file : {"two_overlap_start", "two_overlap_from_before",
                             "two_unknown_extent", "two_bad_block_width", "two_overflow_extent"}) {
        const auto path = dir + file + ".gguf";
        q4iq::PleGgufInfo p;
        CHECK(!q4iq::ple_parse_gguf(path, p, true));
        uint8_t dst[256] = {};
        CHECK(tarnik_load_ple_ram(path.c_str(), p.data_off, 1, 30, dst, sizeof(dst)));
    }
}
