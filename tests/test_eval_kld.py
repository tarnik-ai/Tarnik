"""CPU-only Q4LG comparison checks. The writer is independent of the reader."""
import io
import json
import math
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

try:
    from tools import eval_kld
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    eval_kld = None


def dump(path, bits, rows, vocab=248320):
    fmt = {16: "e", 32: "f"}[bits]
    with path.open("wb") as f:
        f.write(b"Q4LG" + struct.pack("<3I", len(rows), vocab, bits))
        for row in rows:
            f.write(struct.pack(f"<{len(row)}{fmt}", *row))
            f.write(struct.pack("<" + fmt, -1000) * (vocab - len(row)))


@unittest.skipIf(eval_kld is None, "Q4LG comparison requires NumPy")
class Q4LG(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref, self.cand, self.meta, self.out = (self.root / p for p in ("ref", "cand", "meta", "out"))
        self.meta.write_text(json.dumps({"sequences": [{"ids": [0, 1]}]}))
        self.args = SimpleNamespace(ref=self.ref, meta=self.meta, out=self.out, cand=[str(self.cand)])
        dump(self.ref, 16, [[0, 0], [0]])
        dump(self.cand, 32, [[0, 0], [0]])

    def compare(self):
        with redirect_stdout(io.StringIO()):
            eval_kld.cmd_compare(self.args)
        return json.loads(self.out.read_text())

    def test_mixed_tracks_targets_ties_and_combined(self):
        a = list(range(6))
        b = [0] * 6
        ref = [a, [7], [4], b, [1]]
        dump(self.ref, 16, ref)
        dump(self.cand, 32, [b, [1], [0], b, [2]])
        other = self.root / "other"
        dump(other, 16, ref)
        self.args.cand.append(f"same={other}")
        self.args.ref_model = "synthetic"
        self.meta.write_text(json.dumps({"total_tokens": 5, "sequences": [
            {"track": "a", "ids": [1, 2, 3], "n_tokens": 3, "eval_positions": [0]},
            {"track": "b", "ids": [3, 4]},
        ]}))
        result = self.compare()
        self.assertEqual((result["ref_model"], result["ref_dtype"]), ("synthetic", "float16"))
        # Only six classes have nonzero probability in binary64.
        z = sum(map(math.exp, a))
        p = [math.exp(x) / z for x in a]
        kl = sum(x * math.log(6 * x) for x in p)
        self.assertAlmostEqual(result["tracks"]["a"]["ref_ppl"], 1 / p[2])
        self.assertAlmostEqual(result["combined"]["ref_ppl"], math.sqrt(6 / p[2]))
        q, identical = result["combined"]["quants"]
        self.assertEqual(identical["mean_kld"], 0)
        self.assertEqual(q["dtype"], "float32")
        self.assertAlmostEqual(q["mean_kld"], kl / 2)
        self.assertAlmostEqual(q["p99_kld"], kl * 0.99)
        self.assertEqual((q["top1_match_pct"], q["top5_match_pct"]), (50, 50))
        self.assertAlmostEqual(q["ppl"], 6)

    def test_f32_and_f16_perturbations_survive_roundoff_and_reporting(self):
        for bits, shift in [(32, -70), (16, -10)]:
            delta = 2.0 ** shift
            dump(self.ref, 32, [[0, 0], [0]], 262144)
            dump(self.cand, bits, [[delta, 0], [0]], 262144)
            result = self.compare()
            self.assertEqual(result["ref_model"], self.ref.name)
            # Exact KL is log(cosh(delta/2)).
            expected = delta ** 2 / 8 - delta ** 4 / 192
            q = result["combined"]["quants"][0]
            for key in ("mean_kld", "median_kld", "p99_kld"):
                self.assertAlmostEqual(q[key] / expected, 1.0, places=11)

    def test_header_size_shape_and_nonfinite_even_off_mask(self):
        good = self.cand.read_bytes()
        for payload in [good[:15], good[:-1], good + b"x", b"ABCD" + good[4:],
                        good[:12] + struct.pack("<I", 64) + good[16:]]:
            self.cand.write_bytes(payload)
            with self.assertRaises(SystemExit):
                self.compare()
        for v in (8, 262144):
            dump(self.cand, 32, [[0], [0]], v)
            with self.assertRaises(SystemExit):
                self.compare()
        dump(self.cand, 32, [[0], [0], [0]])
        with self.assertRaisesRegex(SystemExit, "shape"):
            self.compare()
        dump(self.cand, 32, [[0, -1000], [0]])
        with self.assertRaisesRegex(SystemExit, "perplexity"):
            self.compare()
        dump(self.cand, 32, [[0], [math.nan]])
        with self.assertRaisesRegex(SystemExit, "non-finite"):
            self.compare()
        dump(self.ref, 16, [[math.inf], [0]])
        with self.assertRaisesRegex(SystemExit, "non-finite"):
            self.compare()
        self.assertFalse(self.out.exists())

    def test_bad_metadata_and_input_aliases(self):
        for seq in [{"ids": [0]}, {"ids": [0, 248320]}, {"ids": [0, -1]}, {"ids": [0, True]},
                    {"n_tokens": 3}, *({"eval_positions": p} for p in ([-1], [1], [0, 0], [0.0], [], None))]:
            self.meta.write_text(json.dumps({"sequences": [{"ids": [0, 1], **seq}]}))
            with self.assertRaises(SystemExit):
                self.compare()
        self.meta.write_text(json.dumps({"total_tokens": 3, "sequences": [{"ids": [0, 1]}]}))
        with self.assertRaisesRegex(SystemExit, "total_tokens"):
            self.compare()
        self.meta.write_text(json.dumps({"vocab_size": 262144, "sequences": [{"ids": [0, 1]}]}))
        with self.assertRaisesRegex(SystemExit, "vocab_size"):
            self.compare()
        self.meta.write_text(json.dumps({"sequences": [{"ids": [0, 1]}]}))
        alias = self.root / "alias"
        os.link(self.cand, alias)
        for path in (self.meta, self.ref, self.cand, alias, self.root / "new" / ".." / alias.name):
            self.args.out = path
            before = path.resolve().read_bytes()
            with self.assertRaisesRegex(SystemExit, "--out"):
                self.compare()
            self.assertEqual(path.resolve().read_bytes(), before)
        self.args.out = self.out
        self.args.cand = [str(alias)]
        self.args.ref = self.cand
        with self.assertRaisesRegex(SystemExit, "self-comparison"):
            self.compare()
