// Opt-in CPU cross-check. Reuse Tarnik's synthetic GGUF writer and native readers.
#define main original_gguf_test_main
#include "test_gguf_trunk.cpp"
#undef main
#include "ple_table_iq.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string mode = argv[1], path = argv[2];
    if (mode == "flat") return Q4IQFile{}.try_open(path) ? 0 : 1;
    if (mode == "ple") {
        PleGgufInfo p;
        if (!ple_parse_gguf(path, p, true)) return 1;
        std::cout << p.data_off << " " << p.rows << " " << p.row_bytes;
        return 0;
    }
    if (mode != "tiny") return 2;
    const auto all = tiny_tensors();
    const auto mid = all.begin() + all.size() / 2;
    const auto file = [&](const char* name) { return (fs::path(path) / name).string(); };
    if (!write_gguf(file("one.gguf"), 3, all, false) ||
        !write_gguf(file("short.gguf"), 3, all, true) ||
        !write_gguf(file("two-00001-of-00002.gguf"), 3, {all.begin(), mid}, false) ||
        !write_gguf(file("two-00002-of-00002.gguf"), 3, {mid, all.end()}, false)) return 2;
    TrunkReader reader;
    std::string err;
    if (!reader.open_with_spec(tiny_spec(), file("one.gguf"), err) ||
        !reader.open_with_spec(tiny_spec(), file("two-00001-of-00002.gguf"), err)) return 2;
    for (const auto& t : all) {
        std::cout << t.name << " " << t.type << " " << t.payload.size() << "\n";
        std::cout.write(reinterpret_cast<const char*>(t.payload.data()), t.payload.size());
    }
    return 0;
}
