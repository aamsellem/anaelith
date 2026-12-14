#!/usr/bin/env python3
"""Rewrite a GGUF with some Q8_0 tensors widened, the rest byte for byte: the DSpark drafter of Xylolabs' DeepSeek-V4.1
1214 GGUF stores its hyper-connection matrices and Markov tables as Q8_0, where the engine's drafter reads fp32
(`hc_attn_fn`, `hc_ffn_fn`) and bf16 (`markov_w1`, `markov_w2`).

    python3 tools/convert/gguf_retype.py IN.gguf OUT.gguf --f32 'hc_(attn|ffn)_fn\\.weight$' --bf16 '^markov_w[12]\\.weight$'

A Q8_0 value (an fp16 scale times an int8) is exact in fp32, so --f32 loses nothing; --bf16 rounds each value once
(round to nearest even) and the run prints the error against the Q8_0 values. Metadata, tensor order and every other
tensor are copied as they are; the data streams, so memory stays at about the largest widened tensor.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from gguf_reader import GGUF_MAGIC, GGUFFile  # noqa: E402
from gguf_writer import TYPE_IDS, GGUFWriter  # noqa: E402

Q8_0, F32, BF16 = 8, 0, 30
COPY = 64 << 20


def q8_0_values(raw: bytes) -> np.ndarray:
    """Q8_0 blocks (fp16 scale, 32 int8) as float32, as ggml's dequantize_row_q8_0 computes them (exact)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view("<f2").astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, round to nearest even (no NaN in a Q8_0 tensor)."""
    u = x.astype("<f4").view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def bf16_values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def retype(src: pathlib.Path, dst: pathlib.Path, f32: str | None, bf16: str | None) -> dict:
    g = GGUFFile(src)
    f32_re = re.compile(f32) if f32 else None
    bf16_re = re.compile(bf16) if bf16 else None
    plan, stats = [], {}
    for t in g.tensors:      # the directory's order
        new = None
        if f32_re is not None and f32_re.search(t.name):
            new = "F32"
        elif bf16_re is not None and bf16_re.search(t.name):
            new = "BF16"
        if new is not None and t.type_id != Q8_0:
            raise SystemExit(f"{t.name} is {t.type_name}, not Q8_0")
        n = t.elements
        size = n * 4 if new == "F32" else n * 2 if new == "BF16" else t.expected_bytes()
        if size is None:
            raise SystemExit(f"{t.name}: {t.type_name} has no size this reader knows")
        plan.append((t, new, size))
    if not any(new for _, new, _ in plan):
        raise SystemExit("no tensor matches --f32 or --bf16")
    w = GGUFWriter(alignment=g.alignment)
    for k, v in g.metadata.items():
        w.add(k, v, g.meta_types[k])
    head = bytearray(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(plan), len(w.metadata)))
    for k, (ty, v) in w.metadata.items():
        head += w._kv_bytes(k, ty, v)
    off, offsets = 0, []
    for t, new, size in plan:
        nb = t.name.encode()
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.shape))
        head += struct.pack(f"<{len(t.shape)}Q", *t.shape)
        head += struct.pack("<IQ", TYPE_IDS[new] if new else t.type_id, off)
        offsets.append(off)
        off = (off + size + g.alignment - 1) // g.alignment * g.alignment
    head += b"\0" * ((-len(head)) % g.alignment)
    tmp = dst.with_name(dst.name + ".partial")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(head)
        base = len(head)
        for (t, new, size), o in zip(plan, offsets):
            fo.write(b"\0" * (base + o - fo.tell()))
            fi.seek(g.data_start + t.offset)
            if new is None:
                left = size
                while left:
                    b = fi.read(min(COPY, left))
                    if not b:
                        raise SystemExit(f"{src}: {t.name} short")
                    fo.write(b)
                    left -= len(b)
                continue
            vals = q8_0_values(fi.read(t.expected_bytes()))
            if new == "F32":
                fo.write(vals.astype("<f4").tobytes())
                stats[t.name] = {"to": "F32", "values": int(vals.size), "exact": True}
            else:
                bits = to_bf16(vals)
                back = bf16_values(bits)
                err = np.abs(back - vals)
                nz = vals != 0
                rel = err[nz] / np.abs(vals[nz])
                stats[t.name] = {"to": "BF16", "values": int(vals.size),
                                 "changed": int(np.count_nonzero(back != vals)),
                                 "max_abs_err": float(err.max()), "max_abs_value": float(np.abs(vals).max()),
                                 "max_rel_err": float(rel.max()) if rel.size else 0.0,
                                 "rms_rel_err": float(np.sqrt(np.mean(rel.astype(np.float64) ** 2))) if rel.size else 0.0,
                                 "rel_rms_of_tensor": float(np.sqrt(np.mean(((back - vals).astype(np.float64)) ** 2)) /
                                                            max(1e-30, np.sqrt(np.mean(vals.astype(np.float64) ** 2))))}
                fo.write(bits.tobytes())
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, dst)
    # read back: every copied tensor equal, every widened one equal to its values
    h = GGUFFile(dst)
    assert [x.name for x in h.tensors] == [t.name for t, _, _ in plan]
    with open(src, "rb") as fi, open(dst, "rb") as fo:
        for (t, new, size), x in zip(plan, h.tensors):
            fo.seek(h.data_start + x.offset)
            got = fo.read(size)
            fi.seek(g.data_start + t.offset)
            if new is None:
                assert got == fi.read(size), t.name
            elif new == "F32":
                assert got == q8_0_values(fi.read(t.expected_bytes())).astype("<f4").tobytes(), t.name
            else:
                assert got == to_bf16(q8_0_values(fi.read(t.expected_bytes()))).tobytes(), t.name
    assert h.metadata == g.metadata
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("dst", type=pathlib.Path)
    ap.add_argument("--f32", help="regex: the Q8_0 tensors to widen to F32 (exact)")
    ap.add_argument("--bf16", help="regex: the Q8_0 tensors to store as BF16 (rounded once)")
    a = ap.parse_args(argv)
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists")
    import json
    print(json.dumps(retype(a.src, a.dst, a.f32, a.bf16), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
