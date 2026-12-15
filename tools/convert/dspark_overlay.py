"""A replacement for some tensors of a DeepSeek-V4.1 pack's DSpark drafter, from a checkpoint's `mtp.*` tensors.

    python3 tools/convert/dspark_overlay.py --mtp mtp-trained.safetensors --pack PACK.basalt --out drafter-ft.gguf

Reads the release-named tensors of a fine-tuned drafter (BF16 / F32 safetensors: attention, router gate, shared experts,
main_proj, norms, hyper-connections, Markov and confidence heads; the routed experts are not in it), gives each the name,
type and layout the pack's `dspark/gguf` section holds (Q8_0 for the dense matrices, quantized as ggml does, or MXFP8
(type 46) in a 1214 pack whose drafter came from the release's MTP shards; F32; BF16),
and writes them as a small GGUF. The engine reads it over the pack's own drafter with BASALT_DSPARK_OVERLAY=FILE: the
pack is not rewritten. Each tensor is compared with the pack's own (the relative distance is printed): a tensor mapped
to the wrong name is far, a fine-tuned one a few percent away.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

LAYER = {   # pack name under blk.N. -> checkpoint name under mtp.N.
    "attn_sinks.weight": "attn.attn_sink", "attn_kv_a_norm.weight": "attn.kv_norm.weight", "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_kv.weight": "attn.wkv.weight", "attn_output_a.weight": "attn.wo_a.weight", "attn_output_b.weight": "attn.wo_b.weight",
    "attn_q_a.weight": "attn.wq_a.weight", "attn_q_b.weight": "attn.wq_b.weight", "attn_norm.weight": "attn_norm.weight",
    "exp_probs_b.bias": "ffn.gate.bias", "ffn_gate_inp.weight": "ffn.gate.weight", "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight", "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight", "ffn_norm.weight": "ffn_norm.weight",
    "hc_attn_base.weight": "hc_attn_base", "hc_attn_fn.weight": "hc_attn_fn", "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_base.weight": "hc_ffn_base", "hc_ffn_fn.weight": "hc_ffn_fn", "hc_ffn_scale.weight": "hc_ffn_scale"}
GLOBAL = {"enc.output_norm.weight": "mtp.0.main_norm.weight", "fc.weight": "mtp.0.main_proj.weight", "conf_proj.weight": "mtp.2.confidence_head.proj.weight",
          "markov_w1.weight": "mtp.2.markov_head.embed.weight", "markov_w2.weight": "mtp.2.markov_head.head.weight", "output_norm.weight": "mtp.2.norm.weight"}


def bf16_to_f32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()   # round to nearest even


def q8_0(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0 over rows of the last dimension: blocks of 32, an fp16 scale then 32 int8."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.abs(b).max(axis=1) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = np.trunc(v + np.copysign(0.5, v)).astype(np.int8)   # roundf: halves away from zero
    out = np.zeros((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q8_0_values(raw: bytes) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    return (b[:, :2].copy().view("<f2").astype(np.float32) * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)


def mxfp8_values(raw: bytes) -> np.ndarray:
    """MXFP8 (type 46: 132 bytes a 128-value block, 4 UE8M0 scales then 128 E4M3 codes) as f32 values."""
    from checkpoint_deepseek41 import mxfp8_values as values
    return values(np.frombuffer(raw, dtype=np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.mtp, "rb") as f:
        (hn,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(hn))
    head.pop("__metadata__", None)
    base = 8 + hn
    mf = ModelFile(a.pack)
    part, off, size = mf.at("dspark/gguf")    # a pack in parts (.basalt v3): the file of the part that holds the section
    tmp = pathlib.Path(a.out + ".head.tmp")   # the section's header alone is a GGUF the reader parses
    with open(part, "rb") as f, open(tmp, "wb") as o:
        f.seek(off)
        o.write(f.read(min(size, 128 << 20)))
    g = GGUFFile(tmp)
    tmp.unlink()
    want = dict(GLOBAL)
    for n in range(3):
        for k, v in LAYER.items():
            want[f"blk.{n}.{k}"] = f"mtp.{n}.{v}"
    by_name = {t.name: t for t in g.tensors}
    w = GGUFWriter()
    w.add("general.architecture", "dflash-overlay")
    used = set()
    worst = 0.0
    with open(a.mtp, "rb") as fm, open(part, "rb") as fp:
        for name, src in want.items():
            t = by_name[name]
            m = head[src]
            used.add(src)
            if list(reversed(t.shape)) != m["shape"] and int(np.prod(t.shape)) != int(np.prod(m["shape"])):
                raise SystemExit(f"{name}: pack shape {t.shape} against {src} {m['shape']}")
            fm.seek(base + m["data_offsets"][0])
            raw = fm.read(m["data_offsets"][1] - m["data_offsets"][0])
            x = bf16_to_f32(raw) if m["dtype"] == "BF16" else np.frombuffer(raw, dtype="<f4")
            if not np.isfinite(x).all():
                raise SystemExit(f"{src}: not finite")
            if t.type_name == "Q8_0":
                cols = t.shape[0]   # GGUF lists the inner dimension first
                if cols % 32:
                    raise SystemExit(f"{name}: rows of {cols} are not Q8_0 blocks")
                data = q8_0(x)
                new = q8_0_values(data)
            elif t.type_name == "F32":
                data = x.astype("<f4").tobytes()
                new = x
            elif t.type_name == "BF16":
                data = f32_to_bf16(x)
                new = bf16_to_f32(data)
            elif t.type_name == "MXFP8":   # type 46, the dense matrices of a drafter made from the release's MTP shards (1214)
                from checkpoint_experts import mxfp8_matrix
                cols = t.shape[0]
                if cols % 128:
                    raise SystemExit(f"{name}: rows of {cols} are not MXFP8 blocks")
                data = mxfp8_matrix(np.ascontiguousarray(x, dtype=np.float32).reshape(-1, cols))
                new = mxfp8_values(data)
            else:
                raise SystemExit(f"{name}: the pack holds {t.type_name}")
            if len(data) != t.expected_bytes():
                raise SystemExit(f"{name}: {len(data)} bytes against the pack's {t.expected_bytes()}")
            fp.seek(off + g.data_start + t.offset)
            old_raw = fp.read(t.expected_bytes())
            old = (q8_0_values(old_raw) if t.type_name == "Q8_0" else bf16_to_f32(old_raw) if t.type_name == "BF16"
                   else mxfp8_values(old_raw) if t.type_name == "MXFP8" else np.frombuffer(old_raw, dtype="<f4"))
            dist = float(np.linalg.norm(new - old) / max(np.linalg.norm(old), 1e-30))
            qerr = float(np.linalg.norm(new - x) / max(np.linalg.norm(x), 1e-30))
            worst = max(worst, dist)
            print(f"{name:32s} <- {src:40s} {t.type_name:5s} from the pack's {dist:.4f}  quantization {qerr:.5f}")
            w.add_raw(name, list(t.shape), t.type_name, data)
    left = sorted(set(head) - used)
    print(f"not used ({len(left)}): {', '.join(left)}")
    w.write(a.out)
    print(f"wrote {a.out}: {len(want)} tensors, farthest from the pack's {worst:.4f}")


if __name__ == "__main__":
    main()
