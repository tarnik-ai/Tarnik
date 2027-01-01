#pragma once
// Tarnik Community. Shared CUDA worker dispatch, with a native fallback.
#include "generation_cancel.hpp"
#include <iostream>
#include <memory>

#if defined(TARNIK_RUST_HOST) && defined(__linux__)
#define TARNIK_RUST_WORKER 1
#endif

namespace q4_ipc {
enum class Result { done, rejected, cancelled };

template<class Image, class Generate>
int serve(const q4_sample::SampleConfig& defaults, int max_seq, bool draft,
          bool sampling, bool iq, Image image, Generate generate) {
#if defined(TARNIK_RUST_HOST) && defined(__linux__)
    auto dispatch = [&](const TarnikGeneration* r, const char* line, size_t len) {
        if (!r) {
            image(len ? std::string_view(line, len) : std::string_view{});
            return TARNIK_DONE;
        }
        GenRequest req;
        req.mode = r->mode == 0 ? "nospec" : r->mode == 1 ? "dflash2" : "hybrid";
        req.max_new = r->max_new;
        req.default_stops = r->default_stops;
        req.prompt.assign(r->prompt, r->prompt + r->length);
        if (r->stop_count) req.stops.assign(r->stops, r->stops + r->stop_count);
        if (r->sampled) {
            req.sample = {r->temp, r->top_p, r->top_k, r->seed, r->presence, r->frequency,
                          r->repetition, r->min_p, r->suffix, r->offset, r->resume};
        } else {
            req.sample = defaults;
            req.sample.generated_suffix = req.sample.rng_offset = 0;
            req.sample.report_draws = false;
        }
        switch (generate(req, r->request_id)) {
            case Result::done: return TARNIK_DONE;
            case Result::cancelled: return TARNIK_CANCELLED;
            default: return TARNIK_REJECTED;
        }
    };
    return tarnik_serve(&dispatch, [](void* ctx, const TarnikGeneration* r, const char* line, size_t len) -> int {
        try {
            return (*static_cast<decltype(dispatch)*>(ctx))(r, line, len);
        } catch (...) {
            return -1; // No C++ exception can cross the Rust frame.
        }
    }, max_seq, q4iq::VOCAB_SIZE, draft, sampling, cancel.enabled(), iq);
#else
    std::vector<int64_t> previous;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT") break;
        Fields fields{line};
        auto cmd = fields.next();
        if (iq && (cmd == "IMG" || cmd == "IMG2")) {
            image(line);
            continue;
        }
        uint64_t id;
        GenRequest req;
        const char* err = cancel.unwrap(cmd, fields, id)
            ? req.parse(cmd, fields, defaults, previous, draft, sampling, iq ? "invalid_token_id" : "bad_request")
            : "bad_request";
        if (err || req.prompt.size() + 16 >= (size_t)max_seq) {
            image({});
            if (err) std::printf("ERR %s\n", err);
            else std::printf("ERR prompt_too_long %zu %d\n", req.prompt.size(), max_seq);
            std::fflush(stdout);
            continue;
        }
        req.max_new = std::clamp(req.max_new, 1, max_seq - (int)req.prompt.size() - 16);
        const auto result = generate(req, id);
        if (result == Result::done) previous = std::move(req.prompt);
        else if (result == Result::cancelled) previous.clear();
    }
    return std::cin.bad() ? 1 : 0;
#endif
}
} // namespace q4_ipc
