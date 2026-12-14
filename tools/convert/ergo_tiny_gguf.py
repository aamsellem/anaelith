"""Write a tiny Ergo GGUF for the parity tests: the release's tensor names and types at small widths.

Four blocks of hidden 256 (block 0 dense, the others pruned to 6, 5 and 8 experts, 2 routed), 4 query heads and 1 key
head of 128 (the release's width), a window of 4 positions on blocks 0-2 and full attention on block 3, Q8_0 attention, dense MLP, embedding
and head, Q4_K shared expert, BF16 router, IQ2_XXS up experts with IQ2_XXS and Q2_K down, F32 norms and scales. Its
vocabulary is GPT-2's 256 byte tokens and a few specials, so llama.cpp loads it as it is. Block values are random
with finite scales sized so the residual stream stays of order one.

    python3 tools/convert/ergo_tiny_gguf.py OUT.gguf [--seed N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_reader import BLOCK_GEOMETRY  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, WINDOW = 256, 4, 1, 128, 4
DENSE_FF, EXPERT_FF, SHARED_FF = 512, 256, 256
COUNTS = [0, 6, 5, 8]
DOWN = [None, "IQ2_XXS", "Q2_K", "IQ2_XXS"]
SPECIALS = ["<pad>", "<eos>", "<bos>", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]


def byte_tokens() -> list[str]:
    """GPT-2's byte-to-unicode map: the 256 one-byte tokens a byte-level BPE vocabulary starts with."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def q8_0(rng, rows: int, cols: int, scale: float) -> bytes:
    w = rng.standard_normal((rows * cols // 32, 32)).astype(np.float32) * scale
    d = np.abs(w).max(axis=1, keepdims=True) / 127.0
    q = np.round(w / np.where(d == 0, 1, d)).astype(np.int8)
    out = np.zeros((w.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def random_blocks(rng, type_name: str, n_values: int, fp16: dict[int, float]) -> bytes:
    """Random code bytes with the block's fp16 fields set (offset -> value): IQ2_XXS d at 0; Q4_K d, dmin at 0, 2;
    Q2_K d, dmin at 80, 82."""
    be, bb = BLOCK_GEOMETRY[type_name]
    b = rng.integers(0, 256, size=(n_values // be, bb), dtype=np.uint8)
    for off, v in fp16.items():
        b[:, off:off + 2] = np.full(b.shape[0], v, dtype=np.float16).view(np.uint8).reshape(-1, 2)
    return b.tobytes()


def build(out: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    n_layers = len(COUNTS)
    tokens = SPECIALS + byte_tokens()
    gw = GGUFWriter()
    gw.add("general.architecture", "ergo", "string")
    gw.add("general.name", "Ergo tiny", "string")
    gw.add("ergo.block_count", n_layers, "u32")
    gw.add("ergo.context_length", 4096, "u32")
    gw.add("ergo.embedding_length", HIDDEN, "u32")
    gw.add("ergo.feed_forward_length", DENSE_FF, "u32")
    gw.add("ergo.leading_dense_block_count", 1, "u32")
    gw.add("ergo.expert_count", COUNTS, "array:u32")
    gw.add("ergo.layer_expert_counts", COUNTS, "array:u32")
    gw.add("ergo.expert_used_count", 2, "u32")
    gw.add("ergo.expert_feed_forward_length", EXPERT_FF, "u32")
    gw.add("ergo.expert_shared_feed_forward_length", SHARED_FF, "u32")
    gw.add("ergo.expert_shared_count", 1, "u32")
    gw.add("ergo.attention.head_count", HEADS, "u32")
    gw.add("ergo.attention.head_count_kv", KV_HEADS, "u32")
    gw.add("ergo.attention.key_length", HEAD_DIM, "u32")
    gw.add("ergo.attention.value_length", HEAD_DIM, "u32")
    gw.add("ergo.attention.sliding_window", WINDOW, "u32")
    gw.add("ergo.attention.sliding_window_pattern", [True, True, True, False], "array:bool")
    gw.add("ergo.rope.freq_base", 10000.0, "f32")
    gw.add("ergo.attention.layer_norm_rms_epsilon", 1e-6, "f32")
    gw.add("ergo.expert_weights_scale", 2.828427, "f32")
    gw.add("ergo.expert_weights_norm", True, "bool")
    gw.add("ergo.expert_gating_func", 2, "u32")
    gw.add("tokenizer.ggml.model", "gpt2", "string")
    gw.add("tokenizer.ggml.pre", "default", "string")
    gw.add("tokenizer.ggml.tokens", tokens, "array:string")
    gw.add("tokenizer.ggml.token_type", [3] * len(SPECIALS) + [1] * 256, "array:i32")
    gw.add("tokenizer.ggml.merges", ["Ġ Ġ"], "array:string")
    gw.add("tokenizer.ggml.bos_token_id", 2, "u32")
    gw.add("tokenizer.ggml.eos_token_id", 8, "u32")
    gw.add("tokenizer.ggml.padding_token_id", 0, "u32")
    gw.add("tokenizer.ggml.add_bos_token", False, "bool")
    gw.add("tokenizer.chat_template", "{{ messages }}", "string")
    vocab = len(tokens)

    def f32(name, shape, center, spread):
        gw.add_raw(name, shape, "F32", (center + spread * rng.standard_normal(int(np.prod(shape)))).astype("<f4").tobytes())

    def bf16(name, shape, spread):
        v = (spread * rng.standard_normal(int(np.prod(shape)))).astype("<f4")
        gw.add_raw(name, shape, "BF16", (v.view("<u4") >> 16).astype("<u2").tobytes())

    gw.add_raw("token_embd.weight", [HIDDEN, vocab], "Q8_0", q8_0(rng, vocab, HIDDEN, 1.0))
    f32("output_norm.weight", [HIDDEN], 1.0, 0.1)
    gw.add_raw("output.weight", [HIDDEN, vocab], "Q8_0", q8_0(rng, vocab, HIDDEN, 0.06))
    qkv = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    for l, n in enumerate(COUNTS):
        p = f"blk.{l}."
        for t in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            f32(p + t + ".weight", [HIDDEN], 1.0, 0.1)
        f32(p + "attn_resid_scale.weight", [HIDDEN], 1.0, 0.05)
        f32(p + "ffn_resid_scale.weight", [HIDDEN], 1.0, 0.05)
        gw.add_raw(p + "attn_qkv.weight", [HIDDEN, qkv], "Q8_0", q8_0(rng, qkv, HIDDEN, 0.06))
        gw.add_raw(p + "attn_output.weight", [HEADS * HEAD_DIM, HIDDEN], "Q8_0", q8_0(rng, HIDDEN, HEADS * HEAD_DIM, 0.06))
        f32(p + "attn_q_norm.weight", [HEAD_DIM], 1.0, 0.1)
        f32(p + "attn_k_norm.weight", [HEAD_DIM], 1.0, 0.1)
        if n == 0:
            gw.add_raw(p + "ffn_up.weight", [HIDDEN, DENSE_FF], "Q8_0", q8_0(rng, DENSE_FF, HIDDEN, 0.06))
            gw.add_raw(p + "ffn_down.weight", [DENSE_FF, HIDDEN], "Q8_0", q8_0(rng, HIDDEN, DENSE_FF, 0.06))
            continue
        bf16(p + "ffn_gate_inp.weight", [HIDDEN, n], 0.1)
        f32(p + "exp_probs_b.bias", [n], 0.0, 0.05)
        f32(p + "ffn_post_exp_norm.weight", [HIDDEN, n], 1.0, 0.1)
        f32(p + "ffn_post_shexp_norm.weight", [HIDDEN], 1.0, 0.1)
        gw.add_raw(p + "ffn_up_shexp.weight", [HIDDEN, SHARED_FF], "Q4_K",
                   random_blocks(rng, "Q4_K", HIDDEN * SHARED_FF, {0: 0.002, 2: 0.002}))
        gw.add_raw(p + "ffn_down_shexp.weight", [SHARED_FF, HIDDEN], "Q4_K",
                   random_blocks(rng, "Q4_K", HIDDEN * SHARED_FF, {0: 0.002, 2: 0.002}))
        gw.add_raw(p + "ffn_up_exps.weight", [HIDDEN, EXPERT_FF, n], "IQ2_XXS",
                   random_blocks(rng, "IQ2_XXS", HIDDEN * EXPERT_FF * n, {0: 0.004}))
        dfp = {0: 0.004} if DOWN[l] == "IQ2_XXS" else {80: 0.002, 82: 0.002}
        gw.add_raw(p + "ffn_down_exps.weight", [EXPERT_FF, HIDDEN, n], DOWN[l],
                   random_blocks(rng, DOWN[l], HIDDEN * EXPERT_FF * n, dfp))
    gw.write(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    build(Path(a.out), a.seed)


if __name__ == "__main__":
    main()
