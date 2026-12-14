"""Offline oracle over a two-node DeepSeek trace (BASALT_DUO_TRACE=FILE on both nodes, src/models/deepseek41/duo_trace.hpp).

    python3 tools/duo_oracle.py DIR REQUESTS.json

DIR holds m.trace (the master's file) and w.trace (the worker's); REQUESTS.json is a list of {"label": ...}, one per
request in the order they were sent (labels sharing their letters form a category: think0, think1 -> think).
It prints, by category and draft step, the chance that a draft is kept under three verify rules (the model's own draw
must be the drafter's best token; min(1, p/q) on drawn drafts; Gumbel-coupled draws), the stated chances, what the
proposal's second and third tokens would add, what a block drafted without the rows of the window before keeps, and
how often a window is kept whole with the block's next draft right (what a window run ahead needs).
"""
import struct
TOP = 64
def read_top(buf, off):
    logz = struct.unpack_from("<f", buf, off)[0]
    ids = struct.unpack_from(f"<{TOP}i", buf, off + 4); lg = struct.unpack_from(f"<{TOP}f", buf, off + 4 + 4 * TOP)
    return (logz, ids, lg), off + 4 + 8 * TOP
def read(path):
    buf = open(path, "rb").read(); off = 0; out = []
    while off < len(buf):
        tag = chr(buf[off]); off += 1
        if tag in "DS":
            pos, anchor, n, drawn, gap = struct.unpack_from("<qiiii", buf, off); off += 24
            tok = list(struct.unpack_from("<8i", buf, off)); off += 32
            conf = list(struct.unpack_from("<8f", buf, off)); off += 32
            tops = []
            for _ in range(n):
                t, off = read_top(buf, off); tops.append(t)
            out.append(dict(tag=tag, pos=pos, anchor=anchor, n=n, drawn=drawn, gap=gap, tok=tok[:n], conf=conf[:n], tops=tops))
        elif tag == "T":
            pos, T, head, n_drawn, greedy, top_k, chain = struct.unpack_from("<qiiiiii", buf, off); off += 32
            temp, top_p, min_p, think_t = struct.unpack_from("<4f", buf, off); off += 16
            seed, counter = struct.unpack_from("<QQ", buf, off); off += 16
            tok = list(struct.unpack_from(f"<{T}i", buf, off)); off += 4 * T
            pick = list(struct.unpack_from(f"<{head}i", buf, off)); off += 4 * head
            dr = None
            if n_drawn > 0:
                d = list(struct.unpack_from("<5i", buf, off)); off += 20
                qi = [struct.unpack_from(f"<{TOP}i", buf, off + 4 * TOP * i) for i in range(5)]; off += 20 * TOP
                qp = [struct.unpack_from(f"<{TOP}f", buf, off + 4 * TOP * i) for i in range(5)]; off += 20 * TOP
                dr = (d, qi, qp)
            tops = []
            for _ in range(head):
                t, off = read_top(buf, off); tops.append(t)
            out.append(dict(tag=tag, pos=pos, T=T, head=head, n_drawn=n_drawn, greedy=greedy, top_k=top_k, chain=chain, temp=temp, top_p=top_p, min_p=min_p, think_t=think_t, seed=seed, counter=counter, tok=tok, pick=pick, drawn=dr, tops=tops))
        else:
            raise SystemExit(f"bad tag {tag!r} at {off}")
    return out
import sys, json, math, collections
D = sys.argv[1]; recs = json.load(open(sys.argv[2]))
M = read(D + "/m.trace"); W = read(D + "/w.trace")
def dist(top):   # raw softmax at T=1 over the kept list: {id: p}, tail mass
    logz, ids, lg = top
    d = {i: math.exp(l - logz) for i, l in zip(ids, lg) if i >= 0}
    return d, max(0.0, 1.0 - sum(d.values()))
# ---- link D (and the S before it) to the worker's window of the same anchor position
blocks = []; s_pending = None
for r in M:
    if r["tag"] == "S": s_pending = r
    else:
        blocks.append(dict(D=r, S=s_pending if s_pending and s_pending["pos"] == r["pos"] and s_pending["anchor"] == r["anchor"] else None)); s_pending = None
ti = 0
for b in blocks:
    d = b["D"]; b["T"] = None
    for j in range(ti, min(ti + 600, len(W))):
        w = W[j]
        if w["pos"] == d["pos"] and w["tok"][0] == d["anchor"] and w["head"] == w["T"]:
            b["T"] = w; b["ti"] = j; ti = j + 1; break
linked = [b for b in blocks if b["T"]]
print(f"blocks {len(blocks)}, linked to a window {len(linked)}, worker windows {len(W)}")
# ---- requests: the linked windows in order split where pos falls back; realized text and target rows by position
segs = []; cur = None; last = -1
for b in linked:
    w = b["T"]
    if cur is None or w["pos"] < last: cur = dict(blocks=[], real={}, tgt={}); segs.append(cur)
    last = w["pos"]; cur["blocks"].append(b); b["seg"] = cur
    acc = 0
    for i in range(w["T"]):
        if i > 0 and w["tok"][i] != w["pick"][i - 1]: break
        cur["real"][w["pos"] + i] = w["tok"][i]; cur["tgt"][w["pos"] + i + 1] = w["tops"][i]; cur["real"][w["pos"] + i + 1] = w["pick"][i]; acc = i
    b["k"] = w["T"] - 1; b["acc"] = acc; b["own"] = w["tok"][1:] == b["D"]["tok"][:w["T"] - 1]
# labels: decode segments in order = the requests of trace_run in order (those that generated)
labels = [r["label"] for r in recs]
print(f"segments {len(segs)} for {len(labels)} requests: sizes {[len(s['blocks']) for s in segs]}")
if len(segs) != len(labels): print("WARNING: segment/request mismatch"); labels = (labels + ["?"] * len(segs))[:len(segs)]
def cat(l): return "".join(c for c in l if not c.isdigit())
for s, l in zip(segs, labels): s["cat"] = cat(l)
cats = list(dict.fromkeys(s["cat"] for s in segs))
def gumbel(p, pt, q, qt):   # P(argmax(log p + g) == argmax(log q + g)), tail treated conservatively
    tot = 0.0; keys = set(p) | set(q)
    for x in keys:
        px, qx = p.get(x, 0.0), q.get(x, 0.0)
        if px <= 0 or qx <= 0: continue
        den = sum(max(p.get(y, 0.0) / px, q.get(y, 0.0) / qx) for y in keys) + pt / px + qt / qx
        tot += 1.0 / den
    return tot
def steps(b, which):   # per valid step j of block `which` (D or S): metrics
    blk = b[which]; s = b["seg"]; out = []
    if blk is None: return out
    for j in range(blk["n"]):
        x = blk["pos"] + 1 + j
        if x not in s["tgt"] or x not in s["real"]: break
        p, pt = dist(s["tgt"][x]); q, qt = dist(blk["tops"][j])
        qs = sorted(q.items(), key=lambda kv: -kv[1]); ps = sorted(p.items(), key=lambda kv: -kv[1])
        d1 = qs[0][0]; d2 = qs[1][0] if len(qs) > 1 else -1; d3 = qs[2][0] if len(qs) > 2 else -1
        real = s["real"][x]
        out.append(dict(j=j, a_arg=p.get(d1, 0.0), a_greedy=1.0 if ps[0][0] == d1 else 0.0, a_min=sum(min(p.get(t, 0.0), v) for t, v in q.items()),
                        a_gum=gumbel(p, pt, q, qt), a_top2=p.get(d2, 0.0), a_top3=p.get(d3, 0.0), pd=p.get(d1, 0.0), pmax=ps[0][1], q1=qs[0][1], q2=qs[1][1] if len(qs) > 1 else 0.0,
                        hit=1.0 if blk["tok"][j] == real else 0.0, hit_arg=1.0 if d1 == real else 0.0, conf=blk["conf"][j], drawn=blk["drawn"], qtail=qt, ptail=pt,
                        ent=-sum(v * math.log(v) for v in p.values() if v > 0)))
        if blk["tok"][j] != real: break   # the next step's proposal follows a draft the text did not take
    return out
def mean(v): return sum(v) / len(v) if v else float("nan")
print("\n== per-step acceptance, drafter block with the window's features (D). arg = today's rule on a seeded request (model's own draw must be the best draft); min = min(1,p/q) on drawn drafts; gum = Gumbel-coupled")
res = {}
for c in cats:
    bl = [b for s in segs if s["cat"] == c for b in s["blocks"]]
    st = [x for b in bl for x in steps(b, "D")]
    res[c] = dict(bl=bl, st=st)
    print(f"-- {c}: {len(bl)} windows, mean rows {1 + mean([b['k'] for b in bl]):.2f}, tokens/window {1 + mean([b['acc'] for b in bl]):.2f}, own drafts {100 * mean([1.0 if b['own'] else 0.0 for b in bl]):.0f} %, drawn {100 * mean([float(b['D']['drawn']) for b in bl]):.0f} %")
    for j in range(5):
        sj = [x for x in st if x["j"] == j]
        if len(sj) < 5: continue
        print(f"   step {j + 1}: n={len(sj):5d} arg {mean([x['a_arg'] for x in sj]):.3f} greedy {mean([x['a_greedy'] for x in sj]):.3f} min {mean([x['a_min'] for x in sj]):.3f} gum {mean([x['a_gum'] for x in sj]):.3f} | real {mean([x['hit'] for x in sj]):.3f} conf {mean([x['conf'] for x in sj]):.3f} | top2 {mean([x['a_top2'] for x in sj]):.3f} top3 {mean([x['a_top3'] for x in sj]):.3f} | p_max {mean([x['pmax'] for x in sj]):.3f} q1 {mean([x['q1'] for x in sj]):.3f} H(p) {mean([x['ent'] for x in sj]):.2f} | typ>=.1 {mean([1.0 if x['pd'] >= 0.1 else 0.0 for x in sj]):.3f} >=.3 {mean([1.0 if x['pd'] >= 0.3 else 0.0 for x in sj]):.3f}")
json.dump({c: [dict((k, v) for k, v in x.items()) for x in res[c]["st"]] for c in cats}, open(D + "/steps.json", "w"))
print("\n== stale block (S: drafted without the rows of the window before, true anchor) against the fresh one, same anchors")
for c in cats:
    bl = res[c]["bl"]
    def run(b, which, cap=5):
        blk = b[which]; s = b["seg"]; n = 0
        if blk is None: return None
        for j in range(min(blk["n"], cap)):
            x = blk["pos"] + 1 + j
            if x not in s["real"]: return None if j == 0 else n
            if blk["tok"][j] != s["real"][x]: break
            n += 1
        return n
    pairs = [(run(b, "S"), run(b, "D"), b) for b in bl if b["S"] is not None and not b["D"]["drawn"]]
    pairs = [(a, d, b) for a, d, b in pairs if a is not None and d is not None]
    if not pairs: print(f"-- {c}: (drawn blocks: compare by steps)"); 
    sS = [x for b in bl for x in steps(b, "S")]; sD = res[c]["st"]
    line = f"-- {c}: "
    for j in range(5):
        a = [x for x in sS if x["j"] == j]; d = [x for x in sD if x["j"] == j]
        if len(a) >= 5: line += f"s{j + 1} stale arg {mean([x['a_arg'] for x in a]):.3f}/min {mean([x['a_min'] for x in a]):.3f} (fresh {mean([x['a_arg'] for x in d]):.3f}/{mean([x['a_min'] for x in d]):.3f}) "
    print(line)
    if pairs:
        print(f"      greedy-run windows n={len(pairs)}: matched drafts (5 made) stale {mean([a for a, d, b in pairs]):.2f} fresh {mean([d for a, d, b in pairs]):.2f}; by gap: " +
              " ".join(f"g{g}: {mean([a for a, d, b in pairs if b['S']['gap'] == g]):.2f}/{mean([d for a, d, b in pairs if b['S']['gap'] == g]):.2f} (n={sum(1 for a, d, b in pairs if b['S']['gap'] == g)})" for g in range(1, 7)))
print("\n== windows: kept whole, and the next anchor guessed by the block's next draft (what a window run ahead needs)")
for c in cats:
    bl = [b for b in res[c]["bl"] if b["own"]]
    n = len(bl); full = [b for b in bl if b["acc"] == b["k"]]
    hit = []
    for b in full:
        d = b["D"]; w = b["T"]
        if b["k"] < d["n"] and d["tok"][b["k"]] == w["pick"][w["T"] - 1]: hit.append(b)
    byk = collections.Counter(b["k"] for b in bl)
    print(f"-- {c}: n={n} k dist {dict(sorted(byk.items()))}; kept whole {100 * len(full) / max(n, 1):.0f} %; whole + next draft right {100 * len(hit) / max(n, 1):.0f} %; " +
          "by k: " + " ".join(f"k{k}: {100 * sum(1 for b in hit if b['k'] == k) / max(byk[k], 1):.0f}%" for k in sorted(byk)))
    res[c]["own"] = bl; res[c]["hit"] = hit
json.dump({c: dict(n=len(res[c]["own"]), hit=len(res[c]["hit"])) for c in cats}, open(D + "/win.json", "w"))
