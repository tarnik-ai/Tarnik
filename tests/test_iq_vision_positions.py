"""CPU check that prefill and decode agree after the final IQ vision grid."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class VisionPositions(unittest.TestCase):
    def test_next_token_matches_full_prefill(self):
        engine = (Path(__file__).resolve().parents[1] / "csrc/engine_iq.cu").read_text(encoding="utf-8")

        def section(start, stop):
            pos = engine.index(start)
            return engine[pos:engine.index(stop, pos)]

        source = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Engine {
    int img_pad_id = 248056;
    bool vis_splice_active = true;
""" + section("struct VGroup {", "int* d_vis_map") + section("void build_pos4(", "\n    // ===") + r"""
    int next(const std::vector<int64_t>& ids) {
        int N = ids.size();
""" + section("std::vector<int> h4;", "if (delta != rope_delta)") + r"""
        return N + delta;
    }
};
int main() {
    Engine engine;
    std::vector<int64_t> ids(65, 7);
    for (int nx : {3, 5, 2}) {
        Engine::VGroup g;
        g.nx = nx;
        g.ny = 4;
        g.p0 = engine.next(ids);
        engine.cur_groups.push_back(g);
        ids.insert(ids.end(), g.nx * g.ny, engine.img_pad_id);
        const int decode = engine.next(ids);
        ids.push_back(5);
        const int prefill = engine.next(ids) - 1;
        if (decode != prefill || decode != g.p0 + std::max(g.nx, g.ny)) {
            std::fprintf(stderr, "grid %dx%d decode=%d prefill=%d\n", g.nx, g.ny, decode, prefill);
            return 1;
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "positions"
            subprocess.run(["g++", "-std=c++17", "-x", "c++", "-", "-o", binary],
                           input=source, text=True, check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    unittest.main()
