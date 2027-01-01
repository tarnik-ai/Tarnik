// CPU stdin fixture: drive the production sampler with fixed distributions.
// Tarnik modification: exercise the same stdin driver as the CUDA worker.
#include "worker.hpp"
#include <chrono>
#include <thread>
#include <iostream>

int main() {
    std::cout << "CAPS delta_prompt sample_penalties sample_history sample_rng_resume"
              << q4_ipc::cancel.configure() << "\nREADY" << std::endl;
    auto generate = [](q4_ipc::GenRequest& req, uint64_t id) {
        q4_ipc::cancel.begin(id);
        // Sentinel prompt simulates a slow prefill before the first token.
        if (req.prompt.front() == 88 && id) {
            for (int i = 0; i < 200 && !q4_ipc::cancel.pending(); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!q4_ipc::cancel.pending()) std::exit(3);
        }
        if (q4_ipc::cancel.pending()) {
            std::cout << "CANCELLED " << id << std::endl;
            return q4_ipc::Result::cancelled;
        }
        q4_sample::SamplingRng rng(req.sample);
        std::vector<int64_t> ids;
        for (int i = 0; i < req.max_new; ++i) {
            const size_t pos = req.sample.generated_suffix + i;
            q4_sample::SampleDist dist{2, {65, 66}, {0.5f, 0.5f}};
            if (pos % 3 == 0) dist = {1, {pos ? 67 : 248069}, {1.0f}};
            ids.push_back(q4_sample::sample_from_dist(dist, rng));
        }
        rng.emit(ids.data(), ids.size());
        std::cout << "DONE " << ids.size() << " 1 1 1" << std::endl;
        return q4_ipc::Result::done;
    };
    return q4_ipc::serve({}, 1048576, true, true, true, [](std::string_view) {}, generate);
}
