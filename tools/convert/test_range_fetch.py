"""range_fetch.py against a local HTTP server that serves byte ranges: a synthetic deepseek41 GGUF fetched without its
routed experts converts with --no-experts to the pack the whole file gives; a .basalt's sections are fetched and checked."""
import http.server
import json
import os
import re
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import convert_job  # noqa: E402
import model_sections as S  # noqa: E402
import range_fetch as R  # noqa: E402
import stq_pack  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile  # noqa: E402
import test_convert_deepseek41 as T  # noqa: E402  (a module import: its TestCase is not collected here)


class RangeHandler(http.server.BaseHTTPRequestHandler):
    root: Path = None
    requests: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        p = self.root / self.path.lstrip("/")
        m = re.match(r"bytes=(\d+)-(\d+)$", self.headers.get("Range", ""))
        if not p.is_file() or not m:
            self.send_error(404 if not p.is_file() else 400)
            return
        size = p.stat().st_size
        a, b = int(m.group(1)), min(int(m.group(2)), size - 1)
        type(self).requests.append((p.name, a, b))
        with p.open("rb") as f:
            f.seek(a)
            data = f.read(b - a + 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RangeFetchTest(unittest.TestCase):
    engram_type = "Q5_K"     # the 1017 and 1214 packs' Engram type
    write_model = T.DeepSeek41Test.write_model
    args = T.DeepSeek41Test.args

    def setUp(self):
        T.DeepSeek41Test.setUp(self)      # a temporary directory, the tiny GGUF and the tokenizer stand-in
        self.src = self.t / "src"
        self.src.mkdir()
        self.gguf = self.write_model(self.src / "ds-00001-of-00001.gguf")
        RangeHandler.root, RangeHandler.requests = self.src, []
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._saved = (R.FINGERPRINT_BYTES, R.MERGE_GAP, R.PIECE)
        R.FINGERPRINT_BYTES, R.MERGE_GAP, R.PIECE = 64, 0, 100     # a tiny file: keep the experts out of every range

    def tearDown(self):
        R.FINGERPRINT_BYTES, R.MERGE_GAP, R.PIECE = self._saved
        self.httpd.shutdown()
        self.httpd.server_close()
        T.DeepSeek41Test.tearDown(self)

    def test_constants_match_the_converter(self):
        self.assertEqual(self._saved[0], convert_job.FINGERPRINT_BYTES)
        self.assertEqual(R.EXPERT_RE.pattern, S.EXPERT_RE.pattern)

    def test_gguf_without_experts(self):
        out = self.t / "fetched"
        self.assertEqual(R.main(["gguf", f"{self.url}/{self.gguf.name}", "--out", str(out), "--min-free-gib", "0", "--keep-free-pct", "0"]), 0)
        got, want = (out / self.gguf.name).read_bytes(), self.gguf.read_bytes()
        g = GGUFFile(self.gguf)
        self.assertEqual(len(got), len(want))
        self.assertEqual(got, self.fetched_reference(g))
        self.assertGreater(sum(S.is_expert(t.name) for t in g.tensors), 0)
        self.assertNotEqual(got, want)
        self.assertTrue(json.loads((out / (self.gguf.name + ".fetch.json")).read_text())["complete"])
        # the base from the fetched shard is the base from the whole shard
        packs = {}
        for name, src in (("whole", self.gguf), ("fetched", out / self.gguf.name)):
            packs[name] = self.t / f"{name}.basalt"
            convert.convert(self.args(gguf=[str(src)], out=str(packs[name]), no_experts=True))
        a, b = ModelFile(str(packs["whole"])), ModelFile(str(packs["fetched"]))
        self.assertEqual(a.names(), b.names())
        for n in a.names():
            if n != "meta":
                self.assertEqual(a.sections[n][2], b.sections[n][2], n)
        # a second run has nothing left to fetch
        RangeHandler.requests = []
        self.assertEqual(R.main(["gguf", f"{self.url}/{self.gguf.name}", "--out", str(out), "--min-free-gib", "0", "--keep-free-pct", "0"]), 0)
        self.assertTrue(all(a == 0 and b <= 4 << 20 for _, a, b in RangeHandler.requests), RangeHandler.requests)

    def test_a_stopped_fetch_resumes(self):
        out = self.t / "fetched"
        out.mkdir()
        size = self.gguf.stat().st_size
        g = GGUFFile(self.gguf)
        plan, _ = R.gguf_plan(g, size)
        t = R.Target(f"{self.url}/{self.gguf.name}", out, size)
        first = R.pieces(plan)[: len(R.pieces(plan)) // 2]
        self.assertTrue(first)
        for a, b in first:
            R.fetch_range(t.url, a, b - 1, t.write)
            t.mark(a, b)
        os.close(t.fd)
        RangeHandler.requests = []
        self.assertEqual(R.main(["gguf", t.url, "--out", str(out), "--min-free-gib", "0", "--keep-free-pct", "0"]), 0)
        later = [(a, b + 1) for _, a, b in RangeHandler.requests if a != 0]     # not the size probe or the header
        self.assertTrue(later)
        self.assertFalse([r for r in later for f in first if r[0] < f[1] and f[0] < r[1]])
        self.assertEqual((out / self.gguf.name).read_bytes(), self.fetched_reference(g))

    def test_engram_hole_filled_in_place(self):
        """--hole engram, then fill: the pack the whole shard gives, the table fetched once, into the pack."""
        out = self.t / "fetched"
        self.assertEqual(R.main(["gguf", f"{self.url}/{self.gguf.name}", "--out", str(out), "--skip",
                                 r"^per_layer_token_embd\.weight$", "--min-free-gib", "0", "--keep-free-pct", "0"]), 0)
        g = GGUFFile(self.gguf)
        t = next(x for x in g.tensors if x.name == "per_layer_token_embd.weight")
        a = g.data_start + t.offset
        self.assertEqual((out / self.gguf.name).read_bytes()[a + 64:a + 128], bytes(64))     # not fetched
        whole, holed = self.t / "whole.basalt", self.t / "holed.basalt"
        convert.convert(self.args(gguf=[str(self.gguf)], out=str(whole), no_experts=True))
        convert.convert(self.args(gguf=[str(out / self.gguf.name)], out=str(holed), no_experts=True, hole=["engram"]))
        h = ModelFile(str(holed))
        self.assertEqual(h.sections["engram"][2], bytes(32))
        self.assertFalse(h.verify("engram"))
        with self.assertRaises(ValueError):
            stq_pack.plan_pack(holed, self.t, None, "none")
        args = ["fill", f"{self.url}/{self.gguf.name}", "--pack", str(holed), "--min-free-gib", "0", "--keep-free-pct", "0"]
        self.assertEqual(R.main(args), 0)
        w, h = ModelFile(str(whole)), ModelFile(str(holed))
        for n in w.names():
            if n != "meta":
                self.assertEqual(h.sections[n], w.sections[n], n)
        self.assertTrue(h.verify("engram"))
        self.assertEqual(R.main(args), 0)                        # done already: only hashed again
        self.assertEqual(R.main(["fill", f"{self.url}/{self.gguf.name}", "--pack", str(whole), "--min-free-gib", "0",
                                 "--keep-free-pct", "0"]), 1)    # not a hole

    def fetched_reference(self, g):
        """The source with every routed expert zeroed, except where the fingerprint's first and last bytes lie."""
        src = self.gguf.read_bytes()
        data = bytearray(src)
        for t in g.tensors:
            if S.is_expert(t.name):
                a = g.data_start + t.offset
                data[a:a + t.expected_bytes()] = bytes(t.expected_bytes())
        for a, b in R.fingerprint_ranges(len(src)):
            data[a:b] = src[a:b]
        return bytes(data)

    def test_basalt_sections(self):
        pack = self.src / "full.basalt"
        convert.convert(self.args(gguf=[str(self.gguf)], out=str(pack)))
        out = self.t / "fetched"
        self.assertEqual(R.main(["basalt", f"{self.url}/full.basalt", "--sections", "dense*,engram", "--out", str(out),
                                 "--min-free-gib", "0", "--keep-free-pct", "0"]), 0)
        m, src = ModelFile(str(out / "full.basalt")), ModelFile(str(pack))
        for n in ("dense", "dense.index", "engram", "meta"):
            self.assertTrue(m.verify(n), n)
        self.assertNotEqual(m.read("experts"), src.read("experts"))    # left as a hole
        self.assertEqual(R.main(["basalt", f"{self.url}/full.basalt", "--sections", "nothing*", "--out",
                                 str(self.t / "x"), "--min-free-gib", "0", "--keep-free-pct", "0"]), 1)


if __name__ == "__main__":
    unittest.main()
