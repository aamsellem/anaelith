"""A PEFT LoRA on Mistral 5's attentions (wq, wk, wv, wo; rank 32) as the engine reads it (BASALT_LORA, src/models/mistral5/lora.cpp).

  mistral5_lora.py ADAPTER_DIR OUT.safetensors --name NAME
  mistral5_lora.py EDIT.safetensors OUT.safetensors --name NAME --undo PATTERN

ADAPTER_DIR holds PEFT's adapter_config.json and adapter_model.safetensors. The engine adds B (A x) to the pack's own product at run
time, so nothing is rounded into the pack's weights: a delta of 1 % of a matrix is less than half a step of MXFP8 for most of
its values, and adding it to codes already rounded would lose most of it. A goes to MXFP8 (the engine multiplies it by the codes
the pack's product has just read), B to BF16 with the adapter's scale.

--undo: EDIT holds the directions a pack was ablated with (OpenUncensored's abliteration_edit.safetensors: B.<block> [width][3], s.<block>
the strength, blocks counted by the mixers of PATTERN, params.json's hybrid_layer_pattern). The engine then has the original model back
for a conversation that asks for it: W' = W - s B B^T W leaves 1 - s of W's part along B, so y + s / (1 - s) B B^T y is W x."""
import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import checkpoint_mistral5 as M5

RANK, DIRS = 32, 3


def to_bf16(x: np.ndarray) -> bytes:
    """Nearest, ties to even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    if not np.isfinite(x).all():
        raise SystemExit("a value is not finite")
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2").tobytes()


def undo_parts(path: pathlib.Path, pattern: str):
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    get = lambda k: np.frombuffer(raw[8 + n:][slice(*head[k]["data_offsets"])], "<f4").reshape(head[k]["shape"])
    mixers = [i for i, c in enumerate(pattern) if c in "M*"]
    parts, strengths = [], set()
    for b in sorted(int(k[2:]) for k in head if k.startswith("B.")):
        B = get(f"B.{b}")
        if B.shape[1] != DIRS or np.abs(B.T.astype(np.float64) @ B - np.eye(DIRS)).max() > 1e-4:
            raise SystemExit(f"B.{b}: not {DIRS} orthonormal directions")
        strengths.add(round(float(get(f"s.{b}").ravel()[0]), 6))
        parts.append((f"blk.{mixers[b]}.undo", "F32", list(B.shape), B.astype("<f4").tobytes()))
    if len(strengths) != 1:
        raise SystemExit(f"one strength for every block, not {sorted(strengths)}")
    return parts, {"strength": str(strengths.pop())}, f"{len(parts)} blocks"


def write(a, parts, meta, what):
    h = hashlib.sha256()
    for _, _, _, b in parts:
        h.update(b)
    out, at = {"__metadata__": {"format": "mistral5-lora 1", "name": a.name, "id": h.hexdigest()[:16], **meta}}, 0
    for name, dt, shape, b in parts:
        out[name] = {"dtype": dt, "shape": shape, "data_offsets": [at, at + len(b)]}
        at += len(b)
    text = json.dumps(out, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(a.out, "xb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for _, _, _, b in parts:
            f.write(b)
    print(f"{what}, {at / 2**20:.0f} MiB, id {out['__metadata__']['id']} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--name", required=True)
    ap.add_argument("--undo", metavar="PATTERN")
    a = ap.parse_args()
    d = pathlib.Path(a.adapter)
    if a.undo:
        return write(a, *undo_parts(d, a.undo))
    cfg = json.loads((d / "adapter_config.json").read_text())
    if cfg.get("r") != RANK or cfg.get("fan_in_fan_out") or cfg.get("bias", "none") != "none" or cfg.get("use_dora"):
        raise SystemExit(f"a plain LoRA of rank {RANK} only")
    scale = cfg["lora_alpha"] / (RANK ** 0.5 if cfg.get("use_rslora") else RANK)
    raw = (d / "adapter_model.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    layers: dict[int, dict] = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        m = re.fullmatch(r"base_model\.model\.layers\.(\d+)\.attention\.(wq|wk|wv|wo)\.lora_([AB])\.weight", name)
        if not m or t["dtype"] != "F32":
            raise SystemExit(f"{name}: not an attention projection's F32 factor")
        lo, hi = t["data_offsets"]
        layers.setdefault(int(m[1]), {})[m[2] + m[3]] = np.frombuffer(raw[8 + n + lo:8 + n + hi], "<f4").reshape(t["shape"])
    parts = []
    for i in sorted(layers):
        t = layers[i]
        for side, names in (("in", ("wq", "wk", "wv")), ("out", ("wo",))):
            missing = [k + f for k in names for f in "AB" if k + f not in t]
            if missing:
                raise SystemExit(f"layer {i} lacks {missing}")
            A, B = np.concatenate([t[k + "A"] for k in names]), np.concatenate([t[k + "B"] for k in names])
            parts.append((f"blk.{i}.{side}.a", "U8", [A.shape[0], A.shape[1] // 128 * 132], M5.mxfp8_scaled(A, None)))
            parts.append((f"blk.{i}.{side}.b", "BF16", list(B.shape), to_bf16(B * np.float32(scale))))
    write(a, parts, {}, f"{len(layers)} layers")


if __name__ == "__main__":
    main()
