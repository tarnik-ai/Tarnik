// CPU replay of a sequence of tool turns through the production GEN/GEN_D parser.
#include "generation_request.hpp"
#include <fstream>
#include <iostream>

struct Turn {
    int limit;
    std::vector<int64_t> prompt;
    std::string response;
};

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream input(argv[1]);
    std::ofstream trace(argv[2], std::ios::app);
    std::vector<Turn> turns;
    std::string line;
    while (std::getline(input, line)) {
        q4_ipc::Fields fields{line};
        Turn turn;
        std::vector<int64_t> reply;
        if (!fields.integer(turn.limit) || !q4_ipc::append_ids(fields.next(), turn.prompt) ||
            !q4_ipc::append_ids(fields.next(), reply) || !fields.next().empty() ||
            turn.limit <= 0 || turn.prompt.empty() || reply.empty() ||
            reply.size() > static_cast<size_t>(turn.limit)) return 2;
        for (auto token : reply) turn.response += "T " + std::to_string(token) + "\n";
        turn.response += "DONE " + std::to_string(reply.size()) + " 0 0 1\n";
        turns.push_back(std::move(turn));
    }
    if (!input.eof() || turns.empty() || !trace) return 3;

    std::cout << "CAPS delta_prompt\nREADY" << std::endl;
    std::vector<int64_t> previous;
    size_t index = 0;
    while (std::getline(std::cin, line) && line != "QUIT") {
        q4_ipc::Fields fields{line};
        const auto cmd = fields.next();
        q4_ipc::GenRequest request;
        const auto& turn = turns[index % turns.size()];
        if (const char* error = request.parse(cmd, fields, {}, previous, false, false)) {
            std::cerr << error << std::endl;
            return 4;
        }
        if (cmd != (index ? "GEN_D" : "GEN") || request.mode != "nospec" ||
            request.max_new != turn.limit || request.prompt != turn.prompt) {
            std::cerr << "unexpected command, cap or prompt on turn " << index << std::endl;
            return 5;
        }
        trace << index++ << ' ' << cmd << ' ' << line.size() << std::endl;
        if (!trace) return 6;
        previous.swap(request.prompt);
        std::cout << turn.response << std::flush;
    }
}
