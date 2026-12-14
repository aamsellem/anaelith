#!/usr/bin/env python3
"""The Ergo tokenizer's golden ids, from llama.cpp's own tokenizer.

usage: ergo_tokenizer_golden.py LLAMA_TOKENIZE VOCAB_GGUF TOKENIZER_DIR OUT

LLAMA_TOKENIZE is llama.cpp's llama-tokenize (the Ergo branch), VOCAB_GGUF an Ergo GGUF (its first shard, or a copy of
its metadata alone: llama-tokenize loads the vocabulary only), TOKENIZER_DIR the tokenizer/ files the converter writes
(tools/tokenizer.py extract_metadata(..., pre="ergo")). Each case is tokenized by llama-tokenize with and without
parse_special and by tools/tokenizer.py, which must agree; OUT gets the golden file tokenizer_test reads:

    tokenizer_test TOKENIZER_DIR tests/data/ergo/tokenizer_golden.txt
"""
import json
import pathlib
import random
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

LOG = "\n".join(
    f"2026-12-13T21:{i // 60:02d}:{i % 60:02d}Z worker-{i % 7} job={1000 + i} status={'ok' if i % 13 else 'FAIL code=E' + str(i % 5)} latency_ms={(i * 37) % 900 + 20}"
    for i in range(260))
PROMPTS = [
    ("code", "Write a Python function that merges overlapping intervals, with type hints and three doctests. Code only."),
    ("fr", "Explique en français, en un paragraphe, pourquoi un modèle MoE est plus rapide qu'un modèle dense de même taille."),
    ("reason", "A train leaves at 14:35 and arrives at 18:10 the same day. A second train takes 25 minutes less. How long does the second train take, in minutes? Give the number then one line of justification."),
    ("read4k", "Here is a log:\n" + LOG + "\n\nHow many lines have status FAIL? Answer with the number, then list the three FAIL error codes that appear most often."),
]
FIXED = {
    "emoji": "🚀🎉 👨‍👩‍👧‍👦 flags 🇫🇷🇺🇸 ❤️✅ 😀😃😄 🤖 and text 🙂",
    "french": "Où est l'élève ? Ça coûte 12,50 € — déjà vu, naïve, Noël, œuvre, À bientôt ! « Guillemets » et ÉCOLE, garçon, ïle, ù.",
    "spaces_lead": "   leading spaces",
    "spaces_multi": "a  b   c    d     e      f                                   g",
    "spaces_trail": "trailing   ",
    "spaces_only": "     ",
    "one_space": " ",
    "tabs": "\tx\t\ty\t\t\t\tz \t mixed",
    "newlines": "a\nb\n\nc\n\n\nd" + "\n" * 33 + "e\n",
    "crlf": "line1\r\nline2\r\n\r\nline3\r",
    "nl_space": "\n \n  \n   x  \n",
    "ctrl": "<ctrl0><ctrl1>x<ctrl2>y<ctrl99><ctrl100><ctrl101><ctrl<ctrl3>",
    "ctrl_call": '<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>',
    "specials_misc": "<bos><eos><pad><unk><mask><start_of_turn>user\nHi<end_of_turn>[@BOS@]<2mass>",
    "html": "<table><tr><td>a</td></tr></table><h1>T</h1><strong>b</strong><code>x</code></s><s>",
    "u2581": "▁ word ▁▁ two ▁▁▁▁",
    "code": "def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    \"\"\"Merge.\n\n    >>> merge([(1, 3), (2, 6)])\n    [(1, 6)]\n    \"\"\"\n    out = []\n    for a, b in sorted(intervals):\n        if out and a <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], b))\n        else:\n            out.append((a, b))\n    return out\n",
    "cjk": "你好，世界！日本語のテキスト。한국어 텍스트.",
    "arabic": "مرحبا بالعالم",
    "numbers": "1234567890 3.14159 1e-10 0x1F 12,50 € 2026-12-14T21:00:00Z",
    "combining": "é́ combining à  nbsp​zw",
    "controls": "\x00\x01\x7f\x1b[0m bell\x07",
    "empty_like": "a",
}
POOLS = ["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \t\n\r  ", "'.,;:!?-_/\\()[]{}<>|@#$%^&*+=~`\"",
         "éèêàçùûôîœÉÀ", "你好世界あア가", "🚀😀❤️✅🇫🇷", "▁", "<ctrl0>", "<ctrl100>", "<ctrl3>", "\n\n", "<td>"]


def cases(tdir: pathlib.Path):
    from serve.models.ergo import _Renderer
    render = _Renderer((tdir / "chat_template.jinja").read_text(encoding="utf-8")).render
    out = []
    for name, p in PROMPTS:   # the API's form: the chat template's prompt (parse_special); the long one only so
        chat = render([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=True)
        if name != "read4k":
            out += [("prompt_" + name, p, False), ("prompt_" + name, p, True), ("chat_" + name, chat, False)]
        out.append(("chat_" + name, chat, True))
    tools = [{"name": "get_weather", "description": "Weather of a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
    chat = render([{"role": "system", "content": "Tu es un assistant."}, {"role": "user", "content": "Quel temps fait-il à Paris ?"}],
                  tools=tools, add_generation_prompt=True, enable_thinking=True)
    out += [("chat_tools", chat, False), ("chat_tools", chat, True)]
    for k, v in FIXED.items():
        out += [(k, v, False), (k, v, True)]
    rng = random.Random(7)
    for n in range(40):
        s = "".join(rng.choice(rng.choice(POOLS)) for _ in range(rng.choice([3, 8, 20, 60, 200])))
        out += [("fuzz%d" % n, s, False), ("fuzz%d" % n, s, True)]
    return out


def main() -> int:
    exe, gguf, tdir, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
    import tokenizer as ST
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for k, i in vocab.items():
        tokens[i] = k
    tk = ST.Tokenizer(tokens, [], json.loads((tdir / "token_type.json").read_text()), pre="ergo",
                      scores=json.loads((tdir / "scores.json").read_text()))
    bad = 0
    with tempfile.TemporaryDirectory() as d, open(out, "wb") as g:
        for name, text, special in cases(tdir):
            f = pathlib.Path(d) / "case.txt"
            f.write_bytes(text.encode("utf-8"))
            cmd = [exe, "-m", gguf, "-f", str(f), "--ids", "--no-escape", "--log-disable"] + ([] if special else ["--no-parse-special"])
            ref = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip())
            if tk.encode(text, parse_special=special) != ref:
                print("tools/tokenizer.py differs from llama.cpp on", name, special)
                bad += 1
            raw = text.encode("utf-8")
            g.write(("CASE %s %d %d %d 0\n" % (name + ("_sp" if special else ""), int(special), len(raw), len(ref))).encode())
            g.write(raw + b"\n\n\n" + (",".join(map(str, ref)) + "\n").encode())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
