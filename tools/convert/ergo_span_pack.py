"""A copy of an ergo pack that keeps the routed experts of blocks [A, B) only, for the machine of a two-node run that
runs those blocks: every other section as it is, the experts of the span back to back, their layout lines moved.

    python3 tools/convert/ergo_span_pack.py PACK A:B OUT
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402


def build(src: str, first: int, end: int, out: pathlib.Path, force: bool = False) -> None:
    m = ModelFile(src)
    layout = m.read("experts.layout").decode().splitlines()
    head = [ln for ln in layout if ln.startswith("#")]
    rows = [ln.split() for ln in layout if ln and not ln.startswith("#")]
    keep = [r for r in rows if first <= int(r[0]) < end]
    if not keep:
        raise SystemExit(f"no routed block in [{first}, {end})")
    exp_off, _ = m.section("experts")
    partial, mw = S.stage_pack(out)
    try:
        for name in m.names():
            if name in ("experts", "experts.layout"):
                continue
            off, size = m.section(name)
            mw.add_file(name, src, off, size)
        lines, at = [], 0
        for r in keep:
            nb = int(r[4]) * int(r[5])
            lines.append(f"{r[0]} {r[1]} {r[2]} {at} {r[4]} {r[5]}\n")
            at += nb

        def chunks():
            with open(src, "rb") as f:
                for r in keep:
                    f.seek(exp_off + int(r[3]))
                    left = int(r[4]) * int(r[5])
                    while left:
                        b = f.read(min(left, 64 << 20))
                        if not b:
                            raise OSError("short read in the experts section")
                        left -= len(b)
                        yield b

        mw.add_chunks("experts", chunks())
        hdr = head[0] if head else "# experts ergo v1"
        mw.add_bytes("experts.layout", (hdr + f" (blocks {first} to {end - 1} only)\n" + "".join(lines)).encode())
        mw.close()
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, force)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pack")
    ap.add_argument("span", help="A:B, the blocks whose experts are kept")
    ap.add_argument("out")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    first, end = (int(x) for x in a.span.split(":"))
    build(a.pack, first, end, pathlib.Path(a.out), a.force)
    print(f"done: {a.out}")


if __name__ == "__main__":
    main()
