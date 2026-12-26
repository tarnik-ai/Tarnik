#pragma once
// Shared FP16 Q4LG output for the two CUDA engines.
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace q4lg {

inline bool add_rows(uint32_t& total, size_t count) {
    if (!count || count > UINT32_MAX - total) return false;
    total += static_cast<uint32_t>(count);
    return true;
}

class Writer {
    std::ofstream file_;
    uint32_t rows_ = 0;
    uint64_t remaining_ = 0;

public:
    Writer(const std::string& path, const std::vector<std::vector<int64_t>>& prompts, uint32_t vocab) {
        if (!vocab || prompts.empty()) return;
        for (const auto& prompt : prompts)
            if (!add_rows(rows_, prompt.size())) return;

        // Four little-endian uint32 fields. The FP16 payload is copied directly from the device.
        char header[16] = {'Q', '4', 'L', 'G'};
        for (unsigned i = 0; i < 4; ++i) {
            header[4 + i] = static_cast<char>(rows_ >> (8 * i));
            header[8 + i] = static_cast<char>(vocab >> (8 * i));
        }
        header[12] = 16;
        remaining_ = uint64_t(rows_) * vocab;
        file_.open(path, std::ios::binary);
        file_.write(header, sizeof header);
    }

    explicit operator bool() const { return file_.is_open() && file_.good(); }
    uint32_t rows() const { return rows_; }

    bool write(const uint16_t* data, size_t count) {
        if (count > remaining_) {
            file_.setstate(std::ios::failbit);
            return false;
        }
        file_.write(reinterpret_cast<const char*>(data), count * sizeof(*data));
        remaining_ -= count;
        return file_.good();
    }

    bool finish() {
        file_.close();  // A buffered write can fail here even if write() succeeded.
        return file_.good() && remaining_ == 0;
    }
};

}  // namespace q4lg
