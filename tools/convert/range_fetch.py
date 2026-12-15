#!/usr/bin/env python3
"""Fetch only the bytes a conversion reads from a remote GGUF split or .basalt pack, into sparse local files of the full
size, so a base pack is built without the routed experts ever reaching the disk.

    python3 tools/convert/range_fetch.py gguf URL/MODEL-00001-of-0000N.gguf [URL/MODEL-0000k-of-0000N.gguf ...] --out DIR
    python3 tools/convert/range_fetch.py basalt URL/PACK.basalt --sections 'dspark/*,vision/*,meta' --out DIR
    python3 tools/convert/range_fetch.py fill URL/MODEL-0000k-of-0000N.gguf --pack BASE.basalt [--section engram]

  gguf     every shard's header and every tensor that is not a routed expert (model_sections.EXPERT_RE; --experts
           takes those too), each from its offset up to the next tensor's (padding included), plus the first and last
           64 MiB convert.py's source
           fingerprint reads; the routed experts stay holes (they read as zeros). With `convert.py --no-experts` the
           pack built from these files is byte for byte the one the whole files give, minus `experts` / `experts.layout`.
  basalt   the 64 KiB header, the named sections (comma-separated fnmatch patterns; `meta` is always fetched) and the
           fingerprint ranges, each fetched section checked against the SHA-256 the header records. Enough for
           `convert.py --sections-from` (it copies vision/*, dspark/* and mtp/* and reads meta).
  fill     the tensor of a section `convert.py --hole SECTION` left empty (engram: per_layer_token_embd.weight), read
           from the shard at URL straight into the pack's section, then hashed and its digest written into the pack's
           header. With `gguf --skip` leaving that tensor out of the shard, the table reaches the disk once.

URL is an https URL of the file (Hugging Face: https://huggingface.co/REPO/resolve/REVISION/PATH). The files land in
--out under their own names, so a split's shards sit side by side as convert.py expects. A run that stops resumes: the
pieces already written are kept in `NAME.fetch.json` next to the file, and `"complete": true` marks a finished file.
--only REGEX (gguf) limits the tensors to those it matches, for tests; --skip REGEX leaves the matching tensors out too.
Needs no numpy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ENTRY, HEADER, HEADER_BYTES, MAGIC, UNFILLED, ModelFile, fill_digest  # noqa: E402

# kept equal to model_sections.EXPERT_RE and convert_job.FINGERPRINT_BYTES (test_range_fetch.py checks both); copied so
# this tool runs on a host without numpy
EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.(weight|scale|input_scale)$")
FINGERPRINT_BYTES = 64 << 20
PIECE = 256 << 20          # one HTTP range request at most
MERGE_GAP = 4 << 20        # two wanted ranges closer than this are fetched as one
READ = 8 << 20
USER_AGENT = "basalt-range-fetch/1"


class FetchError(Exception):
    pass


# ------------------------------------------------------------------ HTTP
def _request(url: str, a: int, b: int):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=120)


def remote_size(url: str, tries: int = 5) -> int:
    for i in range(tries):
        try:
            with _request(url, 0, 0) as r:
                cr = r.headers.get("Content-Range", "")
                m = re.match(r"bytes 0-0/(\d+)$", cr)
                if r.status != 206 or not m:
                    raise FetchError(f"{url}: no byte ranges (status {r.status}, Content-Range {cr!r})")
                return int(m.group(1))
        except (urllib.error.URLError, OSError) as e:
            if i == tries - 1:
                raise FetchError(f"{url}: {e}") from e
            time.sleep(2 ** i)
    raise AssertionError


def fetch_range(url: str, a: int, b: int, sink, tries: int = 6) -> None:
    """Bytes a..b (inclusive) to sink(offset, data), retrying from where a dropped connection stopped."""
    pos = a
    for i in range(tries):
        try:
            with _request(url, pos, b) as r:
                cr = r.headers.get("Content-Range", "")
                if r.status != 206 or not cr.startswith(f"bytes {pos}-{b}/"):
                    raise FetchError(f"{url}: asked {pos}-{b}, got status {r.status} Content-Range {cr!r}")
                while pos <= b:
                    data = r.read(min(READ, b - pos + 1))
                    if not data:
                        break
                    sink(pos, data)
                    pos += len(data)
            if pos > b:
                return
        except (urllib.error.URLError, OSError) as e:
            if i == tries - 1:
                raise FetchError(f"{url}: range {pos}-{b}: {e}") from e
        time.sleep(min(60, 2 ** i))
    raise FetchError(f"{url}: range {a}-{b} stopped at {pos}")


def fetch_bytes(url: str, a: int, n: int) -> bytes:
    parts = []
    fetch_range(url, a, a + n - 1, lambda off, d: parts.append(d))
    return b"".join(parts)


# ------------------------------------------------------------------ planning
def merge(ranges, gap: int | None = None, size: int | None = None) -> list[tuple[int, int]]:
    """[a, b) ranges sorted and joined where they overlap or lie closer than `gap` (MERGE_GAP), clipped to [0, size)."""
    gap = MERGE_GAP if gap is None else gap
    out: list[list[int]] = []
    for a, b in sorted((max(0, a), b if size is None else min(b, size)) for a, b in ranges):
        if b <= a:
            continue
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def pieces(ranges, piece: int | None = None) -> list[tuple[int, int]]:
    piece = piece or PIECE
    return [(a, min(b, a + piece)) for r0, b in ranges for a in range(r0, b, piece)]


def fingerprint_ranges(size: int) -> list[tuple[int, int]]:
    return [(0, min(size, FINGERPRINT_BYTES)), (max(0, size - FINGERPRINT_BYTES), size)]


def parse_gguf_header(head: bytes, whole: bool = False) -> GGUFFile | None:
    """The GGUF whose first bytes are `head`, or None when its header runs past them (`whole`: head is the file)."""
    with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
        f.write(head)
        f.flush()
        try:
            g = GGUFFile(pathlib.Path(f.name))
        except (struct.error, UnicodeDecodeError, MemoryError, OverflowError):
            return None
    # a string cut by the end of `head` reads short without an error: only a header that ends inside `head` counts
    return g if g.data_start <= len(head) or whole else None


def gguf_header(url: str, size: int) -> tuple[GGUFFile, bytes]:
    n = 4 << 20
    while True:
        n = min(n, size)
        head = fetch_bytes(url, 0, n)
        g = parse_gguf_header(head, whole=n == size)
        if g is not None:
            return g, head
        if n == size:
            raise FetchError(f"{url}: not a GGUF this reader parses")
        n *= 4


def gguf_plan(g: GGUFFile, size: int, only: str | None = None, skip: str | None = None,
              experts: bool = False) -> tuple[list[tuple[int, int]], dict]:
    """The [a, b) ranges of one shard to fetch, and what they hold."""
    ts = sorted(g.tensors, key=lambda t: t.offset)
    starts = [g.data_start + t.offset for t in ts] + [size]
    want, kept, skipped, kept_bytes, skipped_bytes = [(0, g.data_start)], 0, 0, 0, 0
    only_re = re.compile(only) if only else None
    skip_re = re.compile(skip) if skip else None
    for i, t in enumerate(ts):
        a, b = starts[i], starts[i + 1]
        if b > size:
            raise FetchError(f"tensor {t.name} starts past the end of the file")
        if (EXPERT_RE.match(t.name) and not experts) or (only_re is not None and not only_re.search(t.name)) \
                or (skip_re is not None and skip_re.search(t.name)):
            skipped += 1
            skipped_bytes += b - a
            continue
        want.append((a, b))
        kept += 1
        kept_bytes += b - a
    want += fingerprint_ranges(size)
    return merge(want, size=size), {"tensors": kept, "tensor_bytes": kept_bytes, "skipped": skipped,
                                    "skipped_bytes": skipped_bytes}


def basalt_sections(head: bytes) -> dict[str, tuple[int, int, bytes]]:
    magic, _version, n, _file_bytes, *rest = HEADER.unpack_from(head, 0)
    if magic != MAGIC:
        raise FetchError("not a .basalt model file")
    if rest[0] or rest[1]:    # part, extra parts (.basalt v3): the offsets below are inside one file only
        raise FetchError("a .basalt pack in parts: fetch its parts as plain files")
    out = {}
    for i in range(n):
        name, off, size, digest, *_ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        out[name.rstrip(b"\0").decode()] = (off, size, digest)
    return out


def basalt_plan(head: bytes, size: int, patterns: list[str]) -> tuple[list[tuple[int, int]], dict]:
    secs = basalt_sections(head)
    chosen = [n for n in secs if n == "meta" or any(fnmatch.fnmatchcase(n, p) for p in patterns)]
    missing = [p for p in patterns if not any(fnmatch.fnmatchcase(n, p) for n in secs)]
    if missing:
        raise FetchError(f"no section matches {', '.join(missing)} (sections: {', '.join(secs)})")
    want = [(0, HEADER_BYTES)] + [(secs[n][0], secs[n][0] + secs[n][1]) for n in chosen] + fingerprint_ranges(size)
    return merge(want, size=size), {"sections": chosen, "section_bytes": sum(secs[n][1] for n in chosen)}


# ------------------------------------------------------------------ the fetch
class Target:
    """One sparse local file of the remote's size and the record of what is in it."""

    def __init__(self, url: str, out_dir: pathlib.Path, size: int, path: pathlib.Path | None = None,
                 state: pathlib.Path | None = None, shift: int = 0):
        """`path`/`state`: write into this existing file (fill) and keep the record there; remote byte x goes to
        local offset x + shift."""
        self.url, self.size, self.shift = url, size, shift
        self.path = path or out_dir / pathlib.PurePosixPath(urllib.request.urlparse(url).path).name
        self.state_path = state or self.path.with_name(self.path.name + ".fetch.json")
        self.lock = threading.Lock()
        self.state = {"url": url, "size": size, "done": [], "complete": False}
        if self.state_path.exists():
            old = json.loads(self.state_path.read_text())
            if old.get("url") != url or old.get("size") != size:
                raise FetchError(f"{self.state_path}: a fetch of another file ({old.get('url')}, {old.get('size')} bytes)")
            self.state = old
        elif self.path.exists() and path is None:
            raise FetchError(f"{self.path} exists without {self.state_path.name}: not touching it")
        self.fd = os.open(self.path, os.O_RDWR | (0 if path is not None else os.O_CREAT), 0o644)
        if path is None and os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, size)

    def write(self, off: int, data: bytes) -> None:
        mv, done = memoryview(data), 0
        off += self.shift
        while done < len(data):
            done += os.pwrite(self.fd, mv[done:], off + done)

    def mark(self, a: int, b: int) -> None:
        with self.lock:
            self.state["done"] = [list(r) for r in merge([tuple(r) for r in self.state["done"]] + [(a, b)], gap=0)]
            self._save()

    def _save(self) -> None:
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.state_path)

    def todo(self, plan: list[tuple[int, int]]) -> list[tuple[int, int]]:
        done = [tuple(r) for r in self.state["done"]]
        out = []
        for a, b in plan:
            cur = a
            for da, db in done:
                if db <= cur or da >= b:
                    continue
                if da > cur:
                    out.append((cur, da))
                cur = max(cur, db)
            if cur < b:
                out.append((cur, b))
        return out

    def finish(self) -> None:
        os.fsync(self.fd)
        os.close(self.fd)
        self.state["complete"] = True
        self._save()


def allocated(path: pathlib.Path) -> int:
    return os.stat(path).st_blocks * 512


def run_fetch(t: Target, plan, workers: int, min_free: int, keep_pct: float = 0.0) -> None:
    """`min_free` bytes and `keep_pct` % of the filesystem stay free afterwards (kubelet evicts pods below 10 %)."""
    todo = pieces(t.todo(plan))
    need = sum(b - a for a, b in todo)
    st = os.statvfs(t.path.parent)
    free = st.f_bavail * st.f_frsize
    keep = max(min_free, int(st.f_blocks * st.f_frsize * keep_pct / 100))
    if need + keep > free:
        raise FetchError(f"{t.path.name}: {need / 2**30:.2f} GiB still to fetch, {free / 2**30:.2f} GiB free "
                         f"(keeping {keep / 2**30:.1f} GiB)")
    print(f"{t.path.name}: {sum(b - a for a, b in plan) / 2**30:.3f} GiB wanted of {t.size / 2**30:.3f} GiB, "
          f"{need / 2**30:.3f} GiB to fetch in {len(todo)} pieces", flush=True)
    t0, got = time.time(), [0]

    def one(r):
        a, b = r
        fetch_range(t.url, a, b - 1, t.write)
        t.mark(a, b)
        with t.lock:
            got[0] += b - a
            dt = max(1e-6, time.time() - t0)
            print(f"  {t.path.name}: {got[0] / 2**30:8.2f} / {need / 2**30:.2f} GiB  {got[0] / dt / 2**20:7.1f} MiB/s",
                  flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(one, r) for r in todo]):
            f.result()


def verify_sections(t: Target, names) -> None:
    with open(t.path, "rb") as f:
        secs = basalt_sections(f.read(HEADER_BYTES))
        for n in names:
            off, size, digest = secs[n]
            h, left = hashlib.sha256(), size
            f.seek(off)
            while left:
                d = f.read(min(64 << 20, left))
                if not d:
                    raise FetchError(f"{t.path}: section {n} short")
                h.update(d)
                left -= len(d)
            if h.digest() != digest:
                raise FetchError(f"{t.path}: section {n} does not match the SHA-256 in its header")
            print(f"  {t.path.name}: section {n} ({size / 2**20:.1f} MiB) sha256 ok", flush=True)


def fill(url: str, pack: pathlib.Path, section: str, tensor: str, workers: int, min_free: int = 0,
         keep_pct: float = 0.0) -> None:
    mf = ModelFile(str(pack))
    if section not in mf.sections:
        raise FetchError(f"{pack}: no section {section}")
    off, size, digest = mf.sections[section]
    meta = json.loads(mf.read("meta"))
    want = meta.get("tensors", {}).get(tensor, {})
    if want.get("section") != section or want.get("bytes") != size:
        raise FetchError(f"{pack}: meta does not place {tensor} ({size} bytes) in section {section}")
    rsize = remote_size(url)
    g, _ = gguf_header(url, rsize)
    t = next((x for x in g.tensors if x.name == tensor), None)
    if t is None or (t.type_id, [int(d) for d in t.shape]) != (want["type_id"], want["shape"]):
        raise FetchError(f"{url}: {tensor} missing or not the type and shape {pack.name} records")
    a = g.data_start + t.offset
    if a + size > rsize:
        raise FetchError(f"{url}: {tensor} needs {size} bytes from {a}, the file has {rsize}")
    state = pack.with_name(pack.name + f".fill-{section.replace('/', '_')}.json")
    if digest != UNFILLED and not state.exists():
        raise FetchError(f"{pack}: section {section} is not one convert.py --hole left to fill")
    tg = Target(url, pack.parent, rsize, path=pack, state=state, shift=off - a)
    if not tg.state.get("complete"):
        run_fetch(tg, [(a, a + size)], workers, min_free, keep_pct)
        os.fsync(tg.fd)
        tg.state["complete"] = True
        tg._save()
    os.close(tg.fd)
    print(f"{pack.name}: hashing section {section} ...", flush=True)
    print(f"{pack.name}: section {section} sha256 {fill_digest(str(pack), section).hex()}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("gguf", "basalt", "fill"))
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--out", type=pathlib.Path, help="gguf, basalt: a directory (created if missing)")
    ap.add_argument("--pack", type=pathlib.Path, help="fill: the pack whose section to fill")
    ap.add_argument("--section", default="engram", help="fill: the section (default engram)")
    ap.add_argument("--tensor", default="per_layer_token_embd.weight", help="fill: the tensor it holds")
    ap.add_argument("--skip", help="gguf: also leave the non-expert tensors whose name matches this regex out")
    ap.add_argument("--experts", action="store_true",
                    help="gguf: fetch the routed experts too (a pack that keeps the GGUF's own experts)")
    ap.add_argument("--sections", default="", help="basalt: comma-separated section name patterns (meta is always fetched)")
    ap.add_argument("--only", help="gguf: fetch only the non-expert tensors whose name matches this regex (tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gib", type=float, default=8.0, help="refuse to start when less would stay free")
    ap.add_argument("--keep-free-pct", type=float, default=11.0,
                    help="refuse to start when less than this share of the filesystem would stay free (kubelet's "
                         "nodefs eviction line is 10 %%)")
    ap.add_argument("--plan", action="store_true", help="print what would be fetched (headers only) and stop")
    a = ap.parse_args(argv)
    if a.kind == "fill":
        if a.pack is None or len(a.urls) != 1:
            ap.error("fill takes one URL and --pack")
        try:
            fill(a.urls[0], a.pack, a.section, a.tensor, a.workers, int(a.min_free_gib * 2**30), a.keep_free_pct)
        except FetchError as e:
            print(f"range_fetch: {e}", file=sys.stderr)
            return 1
        return 0
    if a.out is None:
        ap.error("--out is required")
    a.out.mkdir(parents=True, exist_ok=True)
    total_want = total_size = 0
    try:
        for url in a.urls:
            size = remote_size(url)
            if a.kind == "gguf":
                g, head = gguf_header(url, size)
                plan, info = gguf_plan(g, size, a.only, a.skip, a.experts)
            else:
                head = fetch_bytes(url, 0, min(size, HEADER_BYTES))
                plan, info = basalt_plan(head, size, [p for p in a.sections.split(",") if p])
            want = sum(b - a_ for a_, b in plan)
            total_want += want
            total_size += size
            print(f"{url.rsplit('/', 1)[-1]}: {json.dumps(info)}; {want / 2**30:.3f} of {size / 2**30:.3f} GiB", flush=True)
            if a.plan:
                continue
            t = Target(url, a.out, size)
            if t.state.get("complete"):
                print(f"{t.path.name}: complete", flush=True)
                os.close(t.fd)
                continue
            hdr = head[:g.data_start] if a.kind == "gguf" else head    # the header bytes are already here
            t.write(0, hdr)
            t.mark(0, len(hdr))
            run_fetch(t, plan, a.workers, int(a.min_free_gib * 2**30), a.keep_free_pct)
            if a.kind == "basalt":
                verify_sections(t, info["sections"])
            t.finish()
            print(f"{t.path.name}: done, {allocated(t.path) / 2**30:.3f} GiB on disk", flush=True)
    except FetchError as e:
        print(f"range_fetch: {e}", file=sys.stderr)
        return 1
    print(f"total: {total_want / 2**30:.3f} GiB of {total_size / 2**30:.3f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
