"""An ergo pack (Amazon Ergo) from an ergo GGUF (`general.architecture = ergo`), for tools/convert/convert.py.

  experts             the routed experts of each MoE layer (1 .. block_count - 1), one blob per expert, [up | down] as
                      stored: Ergo's experts have no gate (h = relu(up . x)^2). A layer's up and down each keep the GGUF's
                      type (IQ2_XXS up; IQ2_XXS or Q2_K down in the Compact release), read in place by the engine's
                      native expert kernels.
  experts.layout      a header line, then one `layer up_type d_type offset blob_bytes n_expert` line per MoE layer: the
                      layers were pruned to different expert counts (ergo.layer_expert_counts).
  gguf                every other tensor as stored, in the GGUF's names and types (Q8_0 attention, dense layer and head,
                      Q4_K shared expert, BF16 router, F32 norms, scales and biases), and the GGUF's metadata as typed.
  tokenizer/*, meta   extracted from the source GGUF (the release's SentencePiece tokenizer with its scores.json;
                      add_tokenizer() adds them to a pack converted before).

Needs numpy.
"""
from __future__ import annotations

import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import hy4flash_bf16 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = "ergo"
EXPERTS_PER_JOB = 8
# Expert encodings the native kernels read in place (CPU cpu::native_fmt_relu2): GGUF block types without a scale tail.
STORED_UP_TYPES = frozenset({"Q8_0", "Q4_K", "Q3_K", "Q2_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
                             "IQ3_S", "IQ4_XS"})
STORED_DOWN_TYPES = STORED_UP_TYPES | frozenset({"Q6_K", "Q5_K", "IQ4_NL"})
EXPERT_RE = re.compile(r"^blk\.(\d+)\.(ffn_up_exps|ffn_down_exps)\.weight$")
SKIP_KV = ("split.", "general.alignment")


def _row_bytes(type_name: str, cols: int) -> int:
    if type_name not in BLOCK_GEOMETRY:
        raise S.ConvertError(f"unknown tensor type {type_name}")
    be, bb = BLOCK_GEOMETRY[type_name]
    if cols % be:
        raise S.ConvertError(f"{cols} values are not whole {type_name} blocks of {be}")
    return cols // be * bb


def _expert_job(args):
    """Experts [e0, e1) of one layer as stored: [up | down] blobs."""
    up_path, up_off, up_eb, dn_path, dn_off, dn_eb, e0, e1 = args
    out = []
    for e in range(e0, e1):
        out.append(bytes(H.pread(up_path, up_off + e * up_eb, up_eb)))
        out.append(bytes(H.pread(dn_path, dn_off + e * dn_eb, dn_eb)))
    return b"".join(out)


def expert_counts(kv: dict, n_layers: int) -> list[int]:
    """Each layer's routed expert count: ergo.layer_expert_counts, else expert_count (an array or one number)."""
    v = kv.get(ARCH + ".layer_expert_counts", kv.get(ARCH + ".expert_count"))
    if v is None:
        raise S.ConvertError("missing ergo.expert_count")
    counts = [int(x) for x in v] if isinstance(v, list) else [int(v)] * n_layers
    if len(counts) != n_layers:
        raise S.ConvertError(f"{len(counts)} expert counts for {n_layers} layers")
    return counts


def tokenizer_files(kv: dict, first: pathlib.Path, tmp_dir: pathlib.Path, export_tokenizer) -> list[pathlib.Path]:
    """The tokenizer/ files of an Ergo GGUF: a byte-level BPE one as any model's, a SentencePiece one by scores (the
    release's) under the "ergo" rule."""
    if kv.get("tokenizer.ggml.model") == "gpt2" and "tokenizer.ggml.merges" in kv:
        return export_tokenizer(first, tmp_dir)
    if kv.get("tokenizer.ggml.model") == "llama":
        import tokenizer
        tokenizer.extract_metadata(kv, tmp_dir, pre=ARCH)
        return sorted(p for p in (tmp_dir / "tokenizer").iterdir() if p.is_file())
    return []


def add_tokenizer(pack: pathlib.Path, gguf: pathlib.Path, undo_dir: pathlib.Path) -> None:
    """Adds the tokenizer/ sections to a pack converted without them (no other section moves): each one goes past the
    file's end with the meta after it (model_file.append_section; undo_dir/<n> keeps what undo_append restores)."""
    from model_file import ModelFile, append_section
    kv = GGUFFile(gguf).metadata
    with tempfile.TemporaryDirectory(prefix="basalt_ergo_tok_") as tmp:
        files = tokenizer_files(kv, gguf, pathlib.Path(tmp), None)
        if not files:
            raise S.ConvertError(f"{gguf}: no tokenizer this pack can carry")
        for i, f in enumerate(files):
            name = "tokenizer/" + f.name
            if name in ModelFile(str(pack)).sections:
                continue
            meta = ModelFile(str(pack)).read("meta")
            append_section(str(pack), name, str(f), meta, str(undo_dir / str(i)))
            print(f"{pack.name}: + {name} ({f.stat().st_size} bytes)")


def build(a, Job, source_paths, export_tokenizer, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    shards = [GGUFFile(p) for p in paths]
    src_kv, src_types = shards[0].metadata, shards[0].meta_types
    if src_kv.get("general.architecture") != ARCH:
        die(f"{paths[0].name}: expected architecture {ARCH}, got {src_kv.get('general.architecture')!r}")
    name = a.name or src_kv.get("general.name") or paths[0].stem
    P = ARCH + "."
    try:
        n_layers = int(src_kv[P + "block_count"])
        hidden = int(src_kv[P + "embedding_length"])
        inter = int(src_kv[P + "expert_feed_forward_length"])
        n_dense = int(src_kv.get(P + "leading_dense_block_count", 0))
        counts = expert_counts(src_kv, n_layers)
    except (KeyError, S.ConvertError) as e:
        die(f"ergo metadata: {e}")

    ups: dict[int, tuple[str, TensorInfo, int]] = {}
    downs: dict[int, tuple[str, TensorInfo, int]] = {}
    dense: list[tuple[str, TensorInfo, int]] = []
    for sh in shards:
        for ti in sh.tensors:
            foff = sh.data_start + ti.offset
            m = EXPERT_RE.match(ti.name)
            if m:
                (ups if m.group(2) == "ffn_up_exps" else downs)[int(m.group(1))] = (str(sh.path), ti, foff)
            else:
                dense.append((str(sh.path), ti, foff))
    moe = [l for l in range(n_layers) if l >= n_dense]
    if sorted(ups) != moe or sorted(downs) != moe:
        die(f"expected routed experts on layers {n_dense}..{n_layers - 1}, found up {sorted(ups)[:3]}... "
            f"down {sorted(downs)[:3]}...")

    layers = []   # (layer, up type, down type, up bytes, down bytes, n_expert)
    for l in moe:
        ut, dt = ups[l][1].type_name, downs[l][1].type_name
        if ut not in STORED_UP_TYPES or dt not in STORED_DOWN_TYPES:
            die(f"layer {l} experts are {ut} up / {dt} down; the ergo pack keeps "
                f"{', '.join(sorted(STORED_UP_TYPES))} up and {', '.join(sorted(STORED_DOWN_TYPES))} down")
        try:
            up_eb, dn_eb = inter * _row_bytes(ut, hidden), hidden * _row_bytes(dt, inter)
        except S.ConvertError as e:
            die(f"layer {l} experts: {e}")
        n = counts[l]
        if n <= 0:
            die(f"layer {l} has no routed experts")
        for kind, (_, ti, _), eb in (("up", ups[l], up_eb), ("down", downs[l], dn_eb)):
            if ti.expected_bytes() != n * eb:
                die(f"layer {l} {kind} experts: {ti.expected_bytes()} bytes, expected {n} x {eb}")
        layers.append((l, ups[l][1].type_id, downs[l][1].type_id, up_eb, dn_eb, n))

    t0 = time.monotonic()
    workers = max(1, a.workers)
    with tempfile.TemporaryDirectory(prefix="basalt_ergo_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        # The release's tokenizer is SentencePiece by scores (tokenizer.ggml.model "llama": pieces and scores, no
        # merges): tokenizer/ gets its pieces, types and scores.json under the "ergo" rule (tools/tokenizer.py).
        tok_files = tokenizer_files(src_kv, paths[0], tmp_dir, export_tokenizer)
        partial, mw = S.stage_pack(out)
        try:
            job = Job(mw)
            for p in tok_files:
                job.file(f"tokenizer/{p.name}", p)

            lines, offset = [], 0
            for l, ut, dt, up_eb, dn_eb, n in layers:
                lines.append(f"{l} {ut} {dt} {offset} {up_eb + dn_eb} {n}\n")
                offset += n * (up_eb + dn_eb)
            total = offset

            def chunks():
                with multiprocessing.Pool(workers) as pool:
                    for l, _, _, up_eb, dn_eb, n in layers:
                        up_p, _, up_off = ups[l]
                        dn_p, _, dn_off = downs[l]
                        tasks = [(up_p, up_off, up_eb, dn_p, dn_off, dn_eb, e0, min(e0 + EXPERTS_PER_JOB, n))
                                 for e0 in range(0, n, EXPERTS_PER_JOB)]
                        yield from pool.imap(_expert_job, tasks)

            job.chunks("experts", chunks(), total)
            hdr = f"# experts ergo v1: layer up_type d_type offset blob_bytes n_expert (relu2, total {total})\n"
            job.bytes("experts.layout", (hdr + "".join(lines)).encode("utf-8"))

            gw = GGUFWriter()
            for k, v in src_kv.items():
                if k.startswith(SKIP_KV):
                    continue
                gw.add(k, v, src_types.get(k))
            gw.add("general.name", name, "string")
            for path, ti, foff in dense:
                gw.add_slice(ti.name, list(ti.shape), ti.type_name, path, foff, ti.expected_bytes())
            gguf_tmp = tmp_dir / "model.gguf"
            gw.write(gguf_tmp)
            g_out = GGUFFile(gguf_tmp)
            tensors = {ti.name: {"type": ti.type_name, "type_id": ti.type_id, "shape": list(ti.shape),
                                 "bytes": ti.expected_bytes(), "offset": g_out.data_start + ti.offset}
                       for ti in g_out.tensors}
            job.file("gguf", gguf_tmp)

            kv_meta = {k: v for k, v in src_kv.items() if not k.startswith(SKIP_KV)}
            kv_meta["general.name"] = name
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [fingerprint(p) for p in paths],
                "gguf_kv": kv_meta,
                "tensors": tensors,
                "license": {"name": str(src_kv.get("general.license", "ergo-license"))},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            mw.close()
        except BaseException:
            try:
                mw.f.close()
            finally:
                partial.unlink(missing_ok=True)
            raise
        S.publish_pack(partial, out, a.force)
    print(f"done: {out} ({out.stat().st_size / (1 << 30):.2f} GiB) in {time.monotonic() - t0:.1f} s")


if __name__ == "__main__":
    # python tools/convert/ergo_gguf.py --add-tokenizer PACK FIRST_GGUF UNDO_DIR
    if len(sys.argv) != 5 or sys.argv[1] != "--add-tokenizer":
        sys.exit("usage: ergo_gguf.py --add-tokenizer PACK FIRST_GGUF UNDO_DIR")
    add_tokenizer(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4]))
