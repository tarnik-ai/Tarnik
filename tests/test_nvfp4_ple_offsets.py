"""Run the native PLE extent check and read on Linux, including a Windows CRT shim."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"), "needs Linux g++")
class PleOffsets(unittest.TestCase):
    def test_large_shards_and_seek_errors(self):
        engine = (Path(__file__).resolve().parents[1] / "csrc/engine.cu").read_text(encoding="utf-8")
        # Keep the production platform aliases, bounds checks and both read loops.
        start = engine.index("#include <csignal>")
        headers = engine[start:engine.index("#endif", start) + 6]
        start = engine.index("const uint64_t shard_bytes", engine.index("struct PleHostTable"))
        loader = engine[start:engine.index("#endif", start) + 6]
        source = headers + r"""
std::string fail;
#ifdef _WIN32
// Windows long is only 32 bits. A failed seek must never fall through to fread.
#define ftell(f) int32_t(ftello(f))
int64_t _ftelli64(FILE* f) { return fail == "tell" ? -1 : ftello(f); }
int _fseeki64(FILE* f, int64_t pos, int whence) {
    if (fail == (whence == SEEK_END ? "end" : "set")) return 1;
    return fseeko(f, pos, whence);
}
#endif
int main(int argc, char** argv) {
    if (argc > 3) fail = argv[3];
    constexpr size_t NUM_SHARDS = 1, SHARD_ROWS = 1, PLE_HEAD_DIM = 1;
    struct Loc { int shard_idx; std::string file_path; uint64_t file_offset, nbytes; };
    std::vector<Loc> locs{{0, argv[1], std::stoull(argv[2]), 1}};
    uint8_t value = 0, *h_ptr = &value;
""" + loader + """
    return value == 'X' ? 0 : 2;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sparse.bin"
            binary = Path(tmp) / "read"
            for win in (False, True):
                flags = ["-D_WIN32"] if win else ["-fopenmp"]
                subprocess.run(["g++", "-std=c++17", "-pthread", *flags, "-x", "c++",
                                "-", "-o", binary], input=source, text=True, check=True)
                # Small control and all distinct sizes in the five published FP8 PLE files.
                for size in (16, 3_200_074_952, 4_320_101_152, 4_320_101_160, 4_320_101_168):
                    with path.open("wb") as f:
                        f.seek(size - 1)
                        f.write(b"X")
                    for offset, code in [(size - 1, 0), (size, 1), (size + 1, 1)]:
                        with self.subTest(win=win, size=size, offset=offset):
                            r = subprocess.run([binary, path, str(offset)], capture_output=True)
                            self.assertEqual(r.returncode, code, r.stderr)
                if win:
                    for failure in ("end", "tell", "set"):
                        with self.subTest(failure=failure):
                            r = subprocess.run([binary, path, "15", failure], capture_output=True)
                            self.assertEqual(r.returncode, 1, r.stderr)
                            if failure != "tell":
                                self.assertIn(b"Cannot seek", r.stderr)


if __name__ == "__main__":
    unittest.main()
