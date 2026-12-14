"""Unit tests for tools/convert/ergo_gguf.py (Ergo GGUF -> .basalt conversion)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

HIDDEN, INTER, SHEXP, DENSE_FF, VOCAB = 256, 256, 512, 512, 12
COUNTS = [0, 3, 2]       # layer 0 dense, then two MoE layers pruned to different expert counts
UP, DOWN = ["IQ2_XXS", "IQ2_XXS"], ["IQ2_XXS", "Q2_K"]


def _blocks(rng, type_name: str, n_values: int) -> bytes:
    be, bb = BLOCK_GEOMETRY[type_name]
    return rng.randint(0, 256, size=(n_values // be) * bb).astype(np.uint8).tobytes()


def _write_tiny_ergo(path: pathlib.Path, up_type: str = "IQ2_XXS") -> None:
    rng = np.random.RandomState(3)
    n_layers = len(COUNTS)
    gw = GGUFWriter()
    gw.add("general.architecture", "ergo")
    gw.add("general.name", "Ergo Tiny")
    gw.add("ergo.block_count", n_layers, "u32")
    gw.add("ergo.context_length", 4096, "u32")
    gw.add("ergo.embedding_length", HIDDEN, "u32")
    gw.add("ergo.feed_forward_length", DENSE_FF, "u32")
    gw.add("ergo.leading_dense_block_count", 1, "u32")
    gw.add("ergo.expert_count", COUNTS, "array:u32")
    gw.add("ergo.layer_expert_counts", COUNTS, "array:u32")
    gw.add("ergo.expert_used_count", 2, "u32")
    gw.add("ergo.expert_feed_forward_length", INTER, "u32")
    gw.add("ergo.expert_shared_feed_forward_length", SHEXP, "u32")
    gw.add("ergo.attention.head_count", 4, "u32")
    gw.add("ergo.attention.head_count_kv", 1, "u32")
    gw.add("ergo.attention.key_length", 64, "u32")
    gw.add("ergo.attention.sliding_window", 64, "u32")
    gw.add("ergo.attention.sliding_window_pattern", [True, True, False], "array:bool")
    gw.add("ergo.rope.freq_base", 1e6, "f32")
    gw.add("ergo.attention.layer_norm_rms_epsilon", 1e-12, "f32")
    gw.add("ergo.expert_weights_scale", 2.828427, "f32")
    gw.add("ergo.expert_gating_func", 2, "u32")
    gw.add("ergo.expert_weights_norm", True, "bool")
    gw.add("ergo.expert_shared_count", 1, "u32")
    gw.add("split.count", 1, "u16")
    gw.add("tokenizer.ggml.model", "gpt2")
    gw.add("tokenizer.ggml.tokens", [f"t{i}" for i in range(VOCAB)], "array:string")
    gw.add("tokenizer.ggml.token_type", [1] * VOCAB, "array:i32")
    gw.add("tokenizer.ggml.merges", [], "array:string")
    gw.add("tokenizer.chat_template", "{{ messages }}")

    def mat(name, shape, fmt):
        n = int(np.prod(shape))
        if fmt == "F32":
            gw.add_raw(name, shape, fmt, rng.rand(n).astype("<f4").tobytes())
        elif fmt == "BF16":
            gw.add_raw(name, shape, fmt, (rng.rand(n).astype("<f4").view("<u4") >> 16).astype("<u2").tobytes())
        else:
            gw.add_raw(name, shape, fmt, _blocks(rng, fmt, n))

    mat("token_embd.weight", [HIDDEN, VOCAB], "Q8_0")
    mat("output_norm.weight", [HIDDEN], "F32")
    mat("output.weight", [HIDDEN, VOCAB], "Q8_0")
    for l, n in enumerate(COUNTS):
        for t in ("attn_norm", "post_attention_norm", "attn_resid_scale", "ffn_norm", "post_ffw_norm",
                  "ffn_resid_scale"):
            mat(f"blk.{l}.{t}.weight", [HIDDEN], "F32")
        mat(f"blk.{l}.attn_qkv.weight", [HIDDEN, 4 * 64 + 2 * 64], "Q8_0")
        mat(f"blk.{l}.attn_output.weight", [4 * 64, HIDDEN], "Q8_0")
        mat(f"blk.{l}.attn_q_norm.weight", [64], "F32")
        mat(f"blk.{l}.attn_k_norm.weight", [64], "F32")
        if n == 0:
            mat(f"blk.{l}.ffn_up.weight", [HIDDEN, DENSE_FF], "Q8_0")
            mat(f"blk.{l}.ffn_down.weight", [DENSE_FF, HIDDEN], "Q8_0")
            continue
        mat(f"blk.{l}.ffn_gate_inp.weight", [HIDDEN, n], "BF16")
        mat(f"blk.{l}.exp_probs_b.bias", [n], "F32")
        mat(f"blk.{l}.ffn_post_exp_norm.weight", [HIDDEN, n], "F32")
        mat(f"blk.{l}.ffn_post_shexp_norm.weight", [HIDDEN], "F32")
        mat(f"blk.{l}.ffn_up_shexp.weight", [HIDDEN, SHEXP], "Q4_K")
        mat(f"blk.{l}.ffn_down_shexp.weight", [SHEXP, HIDDEN], "Q4_K")
        mat(f"blk.{l}.ffn_up_exps.weight", [HIDDEN, INTER, n], up_type if l == 1 else UP[l - 1])
        mat(f"blk.{l}.ffn_down_exps.weight", [INTER, HIDDEN, n], DOWN[l - 1])
    gw.write(path)


class ErgoGgufTest(unittest.TestCase):
    def _convert(self, src: pathlib.Path, out: pathlib.Path):
        return subprocess.run([sys.executable, str(ROOT / "tools" / "convert" / "convert.py"), "--gguf", str(src),
                               "--out", str(out), "--workers", "2", "--force"], capture_output=True, text=True)

    @needs_regex
    def test_experts_as_stored(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-ergo.gguf", td / "tiny-ergo.basalt"
            _write_tiny_ergo(src)
            r = self._convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            m = ModelFile(str(out))
            for sec in ("experts", "experts.layout", "gguf", "meta"):
                self.assertIn(sec, m.sections)
                self.assertTrue(m.verify(sec))
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["arch"], "ergo")
            self.assertEqual(meta["gguf_kv"]["ergo.layer_expert_counts"], COUNTS)
            self.assertNotIn("split.count", meta["gguf_kv"])
            tensors = meta["tensors"]
            self.assertNotIn("blk.1.ffn_up_exps.weight", tensors)
            self.assertEqual(tensors["blk.1.ffn_up_shexp.weight"]["type"], "Q4_K")
            self.assertEqual(tensors["blk.0.ffn_up.weight"]["type"], "Q8_0")
            self.assertEqual(tensors["blk.2.ffn_gate_inp.weight"]["shape"], [HIDDEN, 2])

            # the layout: layer 1 (3 experts) at 0, layer 2 (2 experts) after it; each blob is [up | down] as stored
            src_g = GGUFFile(src)
            rows = [ln.split() for ln in m.read("experts.layout").decode().splitlines() if not ln.startswith("#")]
            self.assertEqual([int(r[0]) for r in rows], [1, 2])
            self.assertEqual([int(r[5]) for r in rows], [3, 2])
            self.assertEqual(int(rows[1][2]), 10)   # Q2_K down
            off1, blob1 = int(rows[0][3]), int(rows[0][4])
            self.assertEqual(int(rows[1][3]), off1 + 3 * blob1)
            ups = {t.name: t for t in src_g.tensors}
            up = ups["blk.2.ffn_up_exps.weight"]
            dn = ups["blk.2.ffn_down_exps.weight"]
            up_eb, dn_eb = up.expected_bytes() // 2, dn.expected_bytes() // 2
            with open(src, "rb") as f:
                f.seek(src_g.data_start + up.offset + up_eb)
                want = f.read(up_eb)
                f.seek(src_g.data_start + dn.offset + dn_eb)
                want += f.read(dn_eb)
            off2, blob2 = int(rows[1][3]), int(rows[1][4])
            exp_off = m.sections["experts"][0]
            with open(out, "rb") as f:
                f.seek(exp_off + off2 + blob2)
                got = f.read(blob2)
            self.assertEqual(got, want)

    @needs_regex
    def test_unsupported_expert_type_refused(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-bad.gguf", td / "tiny-bad.basalt"
            _write_tiny_ergo(src, up_type="BF16")
            r = self._convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("layer 1 experts are BF16", r.stderr + r.stdout)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
