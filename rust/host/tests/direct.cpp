// CPU-only exercise of the persistent Linux PLE workers, including duplicate and cached blocks.
#include "ple_table_iq.hpp"
#include <cassert>

static std::atomic<int> fault{}, calls{}, blocks{};
extern "C" ssize_t __real_pread64(int, void*, size_t, off64_t);
extern "C" ssize_t __wrap_pread64(int fd, void* dst, size_t n, off64_t off) {
    ++calls;
    int mode = fault.exchange(0);
    if (mode > 0) { errno = mode; return -1; }
    // Force a positive short read in the ordinary buffered tail.
    return __real_pread64(fd, dst, mode < 0 ? 37 : n, off);
}
extern "C" ssize_t __wrap_pread(int fd, void* dst, size_t n, off_t off) {
    return __wrap_pread64(fd, dst, n, off);
}
#ifdef TARNIK_RUST_HOST
extern "C" int __real_tarnik_pread_exact(int, uint64_t, void*, size_t);
extern "C" int __wrap_tarnik_pread_exact(int fd, uint64_t off, void* dst, size_t n) {
    ++blocks;
    return __real_tarnik_pread_exact(fd, off, dst, n);
}
#endif

int main(int argc, char** argv) {
    assert(argc == 2);
#ifdef TARNIK_RUST_HOST
    uint32_t requests[] = {9, 4, 9, 5}, unique[4]{};
    assert(tarnik_ple_block_slots(requests, unique, 4) == 3);
    assert(unique[0] == 4 && unique[1] == 5 && unique[2] == 9);
    assert(requests[0] == 2 && requests[1] == 0 && requests[2] == 2 && requests[3] == 1);
    assert(tarnik_ple_block_slots(requests, requests + 1, 3) == 0);
#endif
    q4iq::PleGgufInfo info;
    info.ggml_type = q4iq::GGML_TYPE_IQ4_NL;
    info.rows = 4001;
    info.row_bytes = 72;
    info.data_off = (4ULL << 30) + 65536 - 32; // row zero crosses every supported block size
    info.table_bytes = info.rows * info.row_bytes;
    info.file_size = info.data_off + info.table_bytes;
    std::vector<uint8_t> data(info.table_bytes);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (37 * i + 9) % 251;
    int fd = mkstemp(argv[1]);
    assert(fd >= 0 && pwrite(fd, data.data(), data.size(), info.data_off) == ssize_t(data.size()));

    q4iq::PleDirect reader;
    std::string err;
    bool opened = reader.open(argv[1], info, err);
    assert(!unlink(argv[1]));
    if (!opened) {
        if (err.find("open(O_DIRECT) failed") == 0 || err.find("does not support direct I/O") != std::string::npos) {
            printf("SKIP direct PLE: %s\n", err.c_str());
            close(fd);
            return 0;
        }
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    uint8_t row[72];
    auto read = [&](int64_t id) {
        err.clear();
        calls = 0;
        blocks = 0;
        bool ok = reader.read_rows(&id, 1, row, err);
#ifdef TARNIK_RUST_HOST
        assert(blocks == (id == 0 ? 2 : 1));
#endif
        if (ok) assert(!memcmp(row, data.data() + id * sizeof(row), sizeof(row)));
        return ok;
    };
    assert(read(0) && calls == 2);
    fault = EINTR;
    assert(read(1) && calls == 2);
    fault = -1;
    assert(read(4000) && calls == 2);
    for (size_t i = info.file_size % reader.alg; i < reader.alg; ++i) assert(!reader.arena[i]);
    fault = EIO;
    assert(!read(1) && err.find("pread failed at block ") == 0 && err.find(strerror(EIO)) != std::string::npos);
    assert(read(1));
    assert(!ftruncate(fd, info.file_size - 1));
    assert(!read(4000) && err == "pread hit EOF (truncated PLE table)");
    assert(pwrite(fd, &data.back(), 1, info.file_size - 1) == 1);
    assert(read(4000));
    // The next full direct block now has only 137 bytes. A retry can encounter
    // EOF or an alignment error, depending on the filesystem.
    assert(!ftruncate(fd, info.data_off + 32 + 137));
    assert(!read(1) && (err.find("pread failed at block ") == 0 || err.find("pread hit EOF") == 0));
    assert(pwrite(fd, data.data(), data.size(), info.data_off) == ssize_t(data.size()));
    assert(read(1));
    // Largest prefill, in token order with duplicate and crossing rows.
    std::vector<int64_t> ids(8192 * q4iq::PLE_NUM_HEADS);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 197) % 1024;
    std::vector<uint8_t> out(ids.size() * info.row_bytes);
    assert(reader.set_row_cache(1024, err));
    auto batch = [&](size_t hits) {
        q4iq::PleReadStats stats{};
        reader.stats = &stats;
        calls = 0;
        assert(reader.read_rows(ids.data(), ids.size(), out.data(), err));
        reader.stats = nullptr;
        assert(stats.hits == hits && stats.blocks == size_t(calls.load()));
        for (size_t i = 0; i < ids.size(); ++i)
            assert(!memcmp(out.data() + i * sizeof(row), data.data() + ids[i] * sizeof(row), sizeof(row)));
    };
    batch(0);
    batch(ids.size());
    for (size_t i = 1; i < ids.size(); i += 2) ids[i] += 1024;
    batch(ids.size() / 2);
    assert(reader.set_row_cache(0, err));
    std::fill(ids.begin(), ids.end(), 0);  // two block requests per row, only two distinct blocks
    batch(0);
    assert(calls == 2);
    // Eviction cannot replace a hit before this batch has been assembled.
    assert(reader.set_row_cache(2, err));
    ids = {0, 1}; batch(0);
    ids = {2, 0, 2, 1}; batch(2);
    ids = {1, 2, 2}; batch(3);
    ids = {3, 4, 3, 5, 3}; batch(0); // 3 is reinserted after eviction.
    ids = {3, 5}; batch(2);
    assert(!reader.set_row_cache(q4iq::PLE_DIRECT_CACHE_MAX + 1, err));
    assert(!ftruncate(fd, info.file_size - 1));
    assert(!read(4000) && err == "pread hit EOF (truncated PLE table)");
    assert(pwrite(fd, &data.back(), 1, info.file_size - 1) == 1);
    batch(2); // a failed read cannot retire a cached row
    assert(reader.set_row_cache(0, err));
    batch(0);
    assert(lseek(reader.fd, 0, SEEK_CUR) == 0 && lseek(reader.fd_buf, 0, SEEK_CUR) == 0);
    close(fd);
    puts("Direct PLE: >4 GiB offsets, crossing, tail, EINTR, short read, EIO and truncation recovery passed");
}
