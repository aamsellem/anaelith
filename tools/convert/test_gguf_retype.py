"""gguf_retype.py: Q8_0 tensors widened to F32 exactly and to BF16 rounded to nearest even, everything else and the
metadata byte for byte."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_retype as G  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def q8_0(rng, n):
    out = bytearray()
    for _ in range(n // 32):
        out += struct.pack("<e", float(rng.uniform(1e-4, 2e-2))) + rng.integers(-128, 128, 32, dtype=np.int8).tobytes()
    return bytes(out)


class RetypeTest(unittest.TestCase):
    def test_widen(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as td:
            g = GGUFWriter()
            g.add("general.architecture", "dflash")
            g.add("dflash.block_count", 3, "u32")
            g.add("dflash.target_layers", [1, 2, 3], "array:u32")
            raw = {"blk.0.hc_attn_fn.weight": q8_0(rng, 64 * 3), "markov_w1.weight": q8_0(rng, 256 * 2),
                   "fc.weight": q8_0(rng, 64)}
            g.add_raw("blk.0.hc_attn_fn.weight", [64, 3], "Q8_0", raw["blk.0.hc_attn_fn.weight"])
            g.add_f32("blk.0.attn_norm.weight", rng.standard_normal(7).astype(np.float32))
            g.add_raw("markov_w1.weight", [256, 2], "Q8_0", raw["markov_w1.weight"])
            g.add_raw("fc.weight", [64, 1], "Q8_0", raw["fc.weight"])
            src = g.write(Path(td) / "d.gguf")
            dst = Path(td) / "o.gguf"
            st = G.retype(src, dst, r"hc_attn_fn\.weight$", r"^markov_w1\.weight$")
            a, b = GGUFFile(src), GGUFFile(dst)
            self.assertEqual(a.metadata, b.metadata)
            self.assertEqual(a.meta_types, b.meta_types)
            types = {t.name: t.type_name for t in b.tensors}
            self.assertEqual(types, {"blk.0.hc_attn_fn.weight": "F32", "blk.0.attn_norm.weight": "F32",
                                     "markov_w1.weight": "BF16", "fc.weight": "Q8_0"})
            data = dst.read_bytes()
            at = {t.name: b.data_start + t.offset for t in b.tensors}
            hc = np.frombuffer(data, "<f4", 64 * 3, at["blk.0.hc_attn_fn.weight"])
            blocks = np.frombuffer(raw["blk.0.hc_attn_fn.weight"], np.uint8).reshape(-1, 34)
            want = (blocks[:, 2:].view(np.int8).astype(np.float64) *
                    blocks[:, :2].copy().view("<f2").astype(np.float64)).reshape(-1)
            self.assertTrue(np.array_equal(hc.astype(np.float64), want))          # exact
            mk = np.frombuffer(data, "<u2", 512, at["markov_w1.weight"])
            vals = G.q8_0_values(raw["markov_w1.weight"])
            for i in range(512):                                                  # nearest bf16, ties to even
                v = float(vals[i])
                u = struct.unpack("<I", struct.pack("<f", v))[0]
                lo, hi = u >> 16, (u >> 16) + 1
                f = lambda h: struct.unpack("<f", struct.pack("<I", h << 16))[0]
                dlo, dhi = abs(f(lo) - v), abs(f(hi) - v)
                best = lo if dlo < dhi or (dlo == dhi and lo % 2 == 0) else hi
                self.assertEqual(int(mk[i]), best, i)
            self.assertEqual(st["blk.0.hc_attn_fn.weight"]["exact"], True)
            self.assertLessEqual(st["markov_w1.weight"]["max_rel_err"], 2 ** -8)
            fa, fb = (Path(x).read_bytes() for x in (src, dst))
            ta, tb = ({t.name: t for t in x.tensors} for x in (a, b))
            for n in ("fc.weight", "blk.0.attn_norm.weight"):
                k = ta[n].expected_bytes()
                self.assertEqual(fa[a.data_start + ta[n].offset:][:k], fb[b.data_start + tb[n].offset:][:k])
            with self.assertRaises(SystemExit):
                G.retype(src, Path(td) / "x.gguf", r"attn_norm", None)               # not Q8_0


if __name__ == "__main__":
    unittest.main()
