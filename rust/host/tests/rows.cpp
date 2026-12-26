// Check the actual C ABI with a sparse file, nonzero stride and a short tail.
#include "tarnik_host.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <unistd.h>

int main() {
    constexpr size_t n = 257, width = 17, stride = 59;
    constexpr size_t length = stride * (n - 1) + width;
    constexpr off_t start = (4LL << 30) + 31;
    std::array<uint8_t, length + 2> out;
    std::array<uint8_t, n * width> src;
    for (size_t i = 0; i < src.size(); ++i) src[i] = (37 * i + 9) % 251;
    FILE* f = std::tmpfile();
    assert(f);
    int fd = fileno(f);
    assert(pwrite(fd, src.data(), src.size(), start) == ssize_t(src.size()));
    auto* p = out.data() + 1;
    auto read = [&](uint64_t offset, size_t capacity, size_t bytes, size_t step, size_t count) {
        return tarnik_read_model_rows(fd, offset, p, capacity, bytes, step, count);
    };
    out.fill(255);
    assert(read(start, length - 1, width, stride, n));
    assert(read(start, length, width, width - 1, n));
    assert(read(start, length, 0, stride, n));
    assert(read(start, length, width, stride, 0));
    assert(read(start, length, width, stride, SIZE_MAX));
    assert(read(start, length, width, SIZE_MAX, 2));
    assert(read(INT64_MAX, length, width, stride, n));
    assert(tarnik_pread_exact(fd, UINT64_MAX, p, 1) == EINVAL);
    assert(tarnik_pread_exact(-1, start, p, 1) == EBADF);
    assert(tarnik_pread_exact(fd, start, nullptr, 1) == EINVAL);
    for (auto b : out) assert(b == 255);
    assert(!read(start, length, width, stride, n));
    for (size_t i = 0; i < length; ++i) {
        auto col = i % stride;
        assert(p[i] == (col < width ? src[i / stride * width + col] : 255));
    }
    assert(!read(start, src.size(), width, width, n));
    assert(std::equal(src.begin(), src.end(), p));
    assert(!ftruncate(fd, start + src.size() - 1));
    assert(read(start, length, width, stride, n));
    assert(tarnik_pread_exact(fd, start, p, src.size()) == -1);
    assert(out.front() == 255 && out.back() == 255);
    assert(lseek(fd, 0, SEEK_CUR) == 0);
    assert(!std::fclose(f));
}
