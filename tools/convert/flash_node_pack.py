"""A node's mistral5 pack of Mistral 5 Flash (NemoChonk-Flash-422B-A24B) for a two-node run, read over HTTP ranges from two
Hugging Face repositories, with no local copy of either:

  --checkpoint URL   Mistral's consolidated release (its resolve/<rev>/ base URL): every tensor but the routed experts
                     of the trunk, converted as tools/convert/checkpoint_mistral5.py converts Nano's (BF16 to MXFP8 with
                     one rounding, BF16 and F32 as stored), and the MTP block's MXFP4 experts repacked bit-exact
  --experts-gguf URL a GGUF of the same model (its first shard's URL, ...-00001-of-0000N.gguf): the trunk's routed
                     experts as its quantizer left them (per layer: the up and the down types, IQ3_XXS or Q3_K for the
                     Xylolabs IQ3_XXS set), each expert's blob [up rows | down rows] cut from its two tensors

  --node master|worker, --cut M   the node's half: the master the sublayers before MoE layer M's mixer, the embedding and
                     the vision tower; the worker the rest, the readout and head, the MTP block. experts.layout lists
                     every layer (the other node's with no bytes in this pack) so both packs read the same geometry.

  --plan             print the layers' expert types and the node's bytes, write nothing.

Needs numpy. Run from tools/convert (imports checkpoint_mistral5).
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
import pathlib
import struct
import sys
import tempfile
import time
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint_mistral5 as M5  # noqa: E402
import model_sections as S  # noqa: E402
from convert_job import Job, die  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

UA = {"User-Agent": "basalt-convert"}
# ggml types: (values a block, bytes a block)
GGML_BLOCK = {8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66),
              17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 110), 23: (256, 136),
              29: (256, 56), 39: (32, 17)}


def row_bytes(t: int, cols: int) -> int:
    qk, b = GGML_BLOCK[t]
    if cols % qk:
        raise S.ConvertError(f"type {t}: {cols} columns are not whole blocks of {qk}")
    return cols // qk * b


# ---- ranges

def http_pread(url: str, off: int, n: int) -> bytes:
    if n == 0:
        return b""
    last = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=dict(UA, Range=f"bytes={off}-{off + n - 1}"))
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            if len(b) == n:
                return b
            last = f"{len(b)} of {n} bytes"
        except Exception as e:  # noqa: BLE001 - a dropped connection is retried
            last = str(e)
        time.sleep(min(30, 2 ** attempt))
    raise S.ConvertError(f"{url} [{off}+{n}]: {last}")


_local_pread = M5._pread


def any_pread(path: str, off: int, n: int) -> bytes:
    return http_pread(path, off, n) if path.startswith(("http://", "https://")) else _local_pread(path, off, n)


M5._pread = any_pread   # before the pool forks: its workers read the same way


def fetch(url: str, dest: pathlib.Path) -> pathlib.Path:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    return dest


# ---- the release, read remotely

class RemoteCheckpoint(M5.Checkpoint):
    def __init__(self, base: str, cache: pathlib.Path):
        self.base = base.rstrip("/") + "/"
        self.dir = cache
        for f in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
            if not (cache / f).is_file():
                fetch(self.base + f, cache / f)
        self.params = json.loads((cache / "params.json").read_text(encoding="utf-8"))
        index = json.loads((cache / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
        self.files = [self.base + s for s in shards]
        self.t = {}
        for url in self.files:
            n = struct.unpack("<Q", http_pread(url, 0, 8))[0]
            head = json.loads(http_pread(url, 8, n))
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.t[k] = (url, 8 + n + a, v["dtype"], list(v["shape"]), b - a)


# ---- the experts' GGUF, read remotely

class Gguf:
    """The tensors of a split GGUF: name -> (url, absolute offset, type, dims)."""

    def __init__(self, first: str):
        if "-00001-of-" not in first:
            raise S.ConvertError("--experts-gguf names the first shard (...-00001-of-0000N.gguf)")
        n = int(first.rsplit("-of-", 1)[1].split(".")[0])
        self.t = {}
        self.kv = {}
        for i in range(1, n + 1):
            url = first.replace("-00001-of-", f"-{i:05d}-of-")
            self._read(url, i == 1)

    def _read(self, url: str, keep_kv: bool):
        size = 1 << 22
        while True:
            b = http_pread(url, 0, size)
            try:
                self._parse(url, b, keep_kv)
                return
            except (struct.error, IndexError, UnicodeDecodeError):
                size *= 4
                if size > 1 << 30:
                    raise S.ConvertError(f"{url}: a GGUF header larger than 1 GiB")

    def _parse(self, url: str, b: bytes, keep_kv: bool):
        o = 0

        def rd(fmt):
            nonlocal o
            v = struct.unpack_from("<" + fmt, b, o)
            o += struct.calcsize("<" + fmt)
            return v[0]

        def rs():
            nonlocal o
            n = rd("Q")
            s = b[o:o + n].decode("utf-8")
            if len(s.encode()) != n:
                raise IndexError
            o += n
            return s
        size = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def val(t):
            if t == 8:
                return rs()
            if t == 9:
                at, n = rd("I"), rd("Q")
                return [val(at) for _ in range(n)]
            return rd(size[t])
        if b[:4] != b"GGUF":
            raise S.ConvertError(f"{url}: not a GGUF")
        o = 4
        _, nt, nkv = rd("I"), rd("Q"), rd("Q")
        kv = {}
        for _ in range(nkv):
            k = rs()
            kv[k] = val(rd("I"))
        infos = []
        for _ in range(nt):
            name = rs()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            infos.append((name, dims, rd("I"), rd("Q")))
        align = int(kv.get("general.alignment", 32))
        data = (o + align - 1) // align * align
        if keep_kv:
            self.kv = {k: v for k, v in kv.items() if not k.startswith("tokenizer.")}
        for name, dims, t, off in infos:
            self.t[name] = (url, data + off, t, dims)


# ---- the node's half

def node_sublayers(g, node: str, cut: int) -> tuple[set[int], int]:
    """The pattern indices of the node's sublayers, and the first sublayer of the worker (MoE layer `cut`'s mixer)."""
    if not 1 <= cut < len(g.moe):
        raise S.ConvertError(f"--cut {cut}: a MoE layer from 1 to {len(g.moe) - 1}")
    first = g.moe[cut]
    subs = set(range(len(g.pattern)))
    mine = {i for i in subs if (i < first) == (node == "master")}
    return mine, first


def keep_item(name: str, node: str, mine: set[int]) -> bool:
    if name.startswith("blk."):
        return int(name.split(".")[1]) in mine
    if name.startswith("v."):
        return node == "master"
    if name.startswith("mtp.") or name in ("output", "output_norm", "readout"):
        return node == "worker"
    return True   # token_embd: the master embeds, the worker's drafter reads it too


class GgufExperts:
    """The experts section: the node's MoE layers' blobs from the GGUF (and the MTP block's MXFP4 from the release)."""

    def __init__(self, gg: Gguf, ck, g, node: str, cut: int):
        self.gg, self.ck, self.g = gg, ck, g
        # the GGUF's blocks are the pattern's mixers in order; those that carry experts are the MoE layers
        blocks = sorted({int(k.split(".")[1]) for k in gg.t if k.startswith("blk.") and k.endswith("ffn_up_exps.weight")})
        if len(blocks) != len(g.moe):
            raise S.ConvertError(f"the GGUF has experts in {len(blocks)} blocks, the release in {len(g.moe)} layers")
        for li, b in enumerate(blocks):
            if g.mixers[b] != g.moe[li]:
                raise S.ConvertError(f"GGUF block {b} is not MoE layer {li}'s mixer")
        self.blocks = blocks
        self.layers = []   # (layer, up type, down type, blob bytes, local)
        n_moe = len(g.moe)
        for li, b in enumerate(blocks):
            _, _, tu, du = gg.t[f"blk.{b}.ffn_up_exps.weight"]
            _, _, td, dd = gg.t[f"blk.{b}.ffn_down_exps.weight"]
            if du[:3] != [g.latent, g.ff_exp, g.n_expert] or dd[:3] != [g.ff_exp, g.latent, g.n_expert] or any(x != 1 for x in du[3:] + dd[3:]):
                raise S.ConvertError(f"GGUF block {b}: expert shapes {du} / {dd}")
            up, down = g.ff_exp * row_bytes(tu, g.latent), g.latent * row_bytes(td, g.ff_exp)
            local = (li < cut) == (node == "master")
            self.layers.append((li, tu, td, up, down, local))
        self.mtp = bool(g.mtp) and node == "worker"
        self.mtp_blob = g.ff_exp * (g.latent // 32 * 17) + g.latent * (g.ff_exp // 32 * 17)
        self.n_moe = n_moe
        off = 0
        self.offsets = {}
        for li, tu, td, up, down, local in self.layers:
            self.offsets[li] = off if local else 0
            if local:
                off += (up + down) * g.n_expert
        if g.mtp:
            self.offsets[n_moe] = off if self.mtp else 0
            if self.mtp:
                off += self.mtp_blob * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        g = self.g
        lines = [f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {g.n_expert}, total {self.total}; blob [up | down], "
                 "no gate; a layer of the other node: offset 0, no bytes here)\n"]
        for li, tu, td, up, down, local in self.layers:
            lines.append(f"{li} {tu} {td} {self.offsets[li]} {up + down}\n")
        if g.mtp:
            lines.append(f"{self.n_moe} {M5.MXFP4} {M5.MXFP4} {self.offsets[self.n_moe]} {self.mtp_blob}\n")
        return "".join(lines).encode()

    def jobs(self):
        g = self.g
        for li, tu, td, up, down, local in self.layers:
            if not local:
                continue
            b = self.blocks[li]
            uu, uo, _, _ = self.gg.t[f"blk.{b}.ffn_up_exps.weight"]
            du_, do, _, _ = self.gg.t[f"blk.{b}.ffn_down_exps.weight"]
            for e0 in range(0, g.n_expert, M5.EXPERTS_PER_JOB):
                e1 = min(g.n_expert, e0 + M5.EXPERTS_PER_JOB)
                yield ("gguf_experts", (uu, uo + e0 * up, up), (du_, do + e0 * down, down), e1 - e0)
        if self.mtp:
            p = "mtp_layers.0."
            for e0 in range(0, g.n_expert, M5.EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + M5.EXPERTS_PER_JOB)):
                    spec = []
                    for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                        wp, woff, _, _, _ = self.ck.t[f"{p}experts.{e}.{role}.weight"]
                        sp, soff, _, _, _ = self.ck.t[f"{p}experts.{e}.{role}.weight_scale"]
                        spec.append(((wp, woff), (sp, soff), rows, cols))
                    batch.append((f"{p}expert {e}", spec))
                yield ("experts", batch)


def _job(args):
    if args[0] == "gguf_experts":
        _, (uu, uo, up), (du, do, down), n = args
        ub = http_pread(uu, uo, up * n)
        db = http_pread(du, do, down * n)
        return b"".join(ub[i * up:(i + 1) * up] + db[i * down:(i + 1) * down] for i in range(n))
    return M5._job(args)


def flash_geometry(prm: dict):
    """checkpoint_mistral5's Geometry, past its Nano-only checks (the logit-space router bias, the GDP decay's floor),
    with those two and the MTP block's shortcut kept beside it."""
    p2 = copy.deepcopy(prm)
    bias = p2["moe"].get("router_bias_space")
    floor = (p2["gdp"].get("decay") or {}).get("lower_bound")
    p2["moe"]["router_bias_space"] = "score"
    if p2["gdp"].get("decay"):
        p2["gdp"]["decay"]["lower_bound"] = None
    g = M5.Geometry(p2)
    g.bias_logit = bias == "logit"
    g.decay_floor = float(floor) if floor else 0.0
    g.mtp_shortcut = bool((prm.get("mtp") or {}).get("shortcut_moe"))
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--experts-gguf", required=True)
    ap.add_argument("--node", choices=("master", "worker"), required=True)
    ap.add_argument("--cut", type=int, required=True)
    ap.add_argument("--out")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/basalt-flash"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--name", default="NemoChonk-Flash-422B-A24B-Preview IQ3_XXS experts")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cache = pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    vision = not a.no_vision
    try:
        t0 = time.time()
        ck = RemoteCheckpoint(a.checkpoint, cache)
        g = flash_geometry(ck.params)
        mine, first = node_sublayers(g, a.node, a.cut)
        gg = Gguf(a.experts_gguf)
        print(f"headers read in {time.time() - t0:.1f} s: release {len(ck.t)} tensors, GGUF {len(gg.t)}", flush=True)
        plan = M5.Plan.__new__(M5.Plan)
        if not g.mtp_shortcut and g.mtp:
            # the MTP block routes the post-attention norm's rows: its moe_norm is the ffn_norm (the engine reads the
            # flag, nextn_shortcut_moe, and takes the rows themselves)
            name = "mtp_layers.0.shortcut_moe_pre_norm.weight"
            ck.t[name] = ck.t["mtp_layers.0.ffn_norm.weight"]
        # the release stores no FP8 scales (no quantization block, unlike Nano's): every MXFP8 matrix takes the smallest
        # power-of-two scale of each 32 values, one rounding from BF16
        plain_mx = M5.Plan.mx
        plan.mx = lambda name, srcs, rows, cols, own=False: plain_mx(plan, name, srcs, rows, cols, own=True)
        M5.Plan.__init__(plan, ck, g, vision and a.node == "master")
        plan.items = [it for it in plan.items if keep_item(it[0], a.node, mine)]
        experts = GgufExperts(gg, ck, g, a.node, a.cut)
        gbytes = sum(M5.Plan.type_bytes(t, s) for _, t, s, _, _ in plan.items)
        types = {}
        for li, tu, td, up, down, local in experts.layers:
            types.setdefault((tu, td), []).append(li)
        print(f"{a.node}: sublayers {min(mine)}-{max(mine)} of {len(g.pattern)} (worker from {first}), MoE layers "
              f"{[l for l, *_, loc in experts.layers if loc][:1]}..{[l for l, *_, loc in experts.layers if loc][-1:]}"
              f"{' + MTP' if experts.mtp else ''}")
        for (tu, td), ls in sorted(types.items()):
            print(f"  experts up {tu} down {td}: layers {ls}")
        print(f"  experts {experts.total / 2**30:.2f} GiB, other tensors {gbytes / 2**30:.2f} GiB ({len(plan.items)})", flush=True)
        if a.plan:
            return
        kv = M5.model_kv(ck, g, a.name, vision)
        A = M5.ARCH + "."
        kv[A + "expert_router_bias_on_logits"] = bool(g.bias_logit)
        kv[A + "gdp.decay_floor"] = M5.C.f32(g.decay_floor)
        kv[A + "nextn_shortcut_moe"] = bool(g.mtp_shortcut)
        kv[A + "node.role"] = a.node
        kv[A + "node.cut"] = a.cut
    except S.ConvertError as e:
        die(str(e))
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force)")
    import tokenizer
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                done, t1 = 0, time.time()
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 2 * a.workers):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    done += len(blob)
                    if done // (4 << 30) != (done - len(blob)) // (4 << 30):
                        print(f"  experts {done / 2**30:.1f} of {experts.total / 2**30:.1f} GiB, "
                              f"{done / 2**20 / (time.time() - t1):.0f} MiB/s", flush=True)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, tens = [], {}
            for name_, type_name, shape, fn, how in plan.items:
                nbytes = M5.Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    def mx_chunks(spec=fn, nm=name_):
                        for blob in S.bounded_imap(pool, _job, plan.mx_jobs(spec), 2 * a.workers):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{nm}: {blob}")
                            yield blob
                    parts.append(Stream(nbytes, mx_chunks()))
                else:
                    data = fn()
                    if len(data) != nbytes:
                        raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                    parts.append(data)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for (name_, type_name, shape, _, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": M5.TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": M5.Plan.type_bytes(type_name, shape), "offset": off, "how": how}
            meta = {
                "format": "basalt", "version": 2, "name": a.name, "arch": M5.ARCH,
                "converter": {"tool": "tools/convert/flash_node_pack.py", "node": a.node, "cut": a.cut},
                "sources": [{"checkpoint": a.checkpoint, "experts_gguf": a.experts_gguf}],
                "gguf_kv": kv, "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
                "params": ck.params,
                "experts_gguf_kv": gg.kv,
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {out.stat().st_size / (1 << 30):.2f} GiB in {time.time() - job.t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
