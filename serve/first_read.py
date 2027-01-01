"""First read: the answer to a question about a long text before all of that text is read.

A cold prompt of 200,000 tokens takes 10 to 80 seconds to read. Most questions about it need a few passages. So the parts
that share words with the question are read first, in their order, each gap marked; the system prompt says what the marks mean and that
the model must write READ_ALL where those parts do not settle the question. Then, and only then, the whole prompt is read and answered
as without this. When the short read did answer, the whole prompt is read at rest, and gives way to any request: the next question finds it
in memory. The client sends and receives what it always did.

BASALT_FIRST_READ=TOKENS turns it on for prompts at least that long ("32768,NAME=80000": another length for the model NAME, one that
reads quicker); BASALT_FIRST_READ_SIZE is what is read first (6000). With
BASALT_FIRST_READ_SWITCH=FILE the page has a switch for it, kept in that file ({"on": true}), and it is off until it is turned on."""
from __future__ import annotations

import collections
import json
import math
import os
import re
import threading
import time
from contextlib import closing

REQUEST_KEY = "_first_read"
ASK = "READ_ALL"
MARK = "[... not read yet ...]"
NOTE = ("The user's long texts are only read in part so far: the parts that share words with the question. Everything at a mark "
        f"{MARK} exists and is unread. If the parts read state the answer, answer as usual and do not mention the marks. If they do not "
        "state it, or if the question is about the texts as a whole (a count, a list of all, a summary, a review, a translation, an order, "
        "a comparison of everything, whether something is absent), you cannot know yet: then reply with exactly "
        f"{ASK} and nothing else. Never guess.")
LONG = 6000            # characters from which a text is read in part
EDGE = 1200            # characters kept at both ends of one: a question often stands there
WINDOW = 420           # characters of a passage, in whole lines where they are short
REST = 1.0             # seconds without a request before the rest is read
PIECE_S = 4.0          # seconds a piece of that read takes, about: what a request that comes in makes it lose
LAST = 768             # tokens of the last piece
CHARS = 3.7            # characters a token, before any was counted


def words(text: str) -> list[str]:
    """Lowercase words of any script; camelCase and snake_case names in their parts. Scripts written without spaces give pairs of characters."""
    out = []
    for w in re.findall(r"\w+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text.replace("_", " ")).lower()):
        if len(w) > 1 and "぀" <= w[0] <= "鿿":
            out += [w[i:i + 2] for i in range(len(w) - 1)]
        else:
            out.append(w)
    return out


def passages(text: str) -> list[tuple[int, int]]:
    """[a, b) of each passage: whole lines up to about WINDOW characters, longer lines cut."""
    out, a = [], 0
    for m in re.finditer(r"[^\n]*\n|[^\n]+\Z", text):
        x, y = m.span()
        while y - x > 2 * WINDOW:
            out.append((a, x + WINDOW))
            a = x = x + WINDOW
        if y - a >= WINDOW:
            out.append((a, y))
            a = y
    if a < len(text):
        out.append((a, len(text)))
    return out


def heading(text: str, at: int) -> str:
    """The line above `at` that names its stretch: a markdown or `===` heading, a file's name, at most 20,000 characters back."""
    best = None
    for m in re.finditer(r"^(?:#{1,4} .{1,160}|=== ?.{1,160}|<(?:file|document)\b[^>\n]{1,160}>|(?:diff --git|File:) .{1,160})$",
                         text[max(0, at - 20000):at], re.M):
        best = m.group()
    return best + "\n" if best else ""


def excerpts(texts: list[str], questions: list[str], budget: int) -> list[str]:
    """Each text cut down to its two ends and the passages that share the rarest words with a question, `budget` characters in all."""
    spans = [(t, a, b) for t, text in enumerate(texts) for a, b in passages(text)]
    counts = [collections.Counter(words(texts[t][a:b])) for t, a, b in spans]
    sizes = [sum(c.values()) for c in counts]
    mean = max(1.0, sum(sizes) / max(1, len(sizes)))
    held = collections.defaultdict(list)
    for i, c in enumerate(counts):
        for w, k in c.items():
            held[w].append((i, k))
    n = len(spans)
    ranked = []
    for q in questions:
        score = collections.defaultdict(float)
        for w in set(words(q)):
            if w in held:
                rare = math.log(1 + (n - len(held[w]) + .5) / (len(held[w]) + .5))
                for i, k in held[w]:
                    score[i] += rare * k * 2.2 / (k + 1.2 * (.25 + .75 * sizes[i] / mean))
        near = {i: v + .3 * (score.get(i - 1, 0) + score.get(i + 1, 0)) for i, v in score.items()}
        ranked.append(sorted(near, key=lambda i: (-near[i], i)))
    keep = {i for i, (t, a, b) in enumerate(spans) if a < EDGE or b > len(texts[t]) - EDGE}
    used = 0
    for turn in range(max((len(r) for r in ranked), default=0)):
        for r in ranked:
            if turn < len(r) and used < budget:
                i = r[turn]
                for j in (i, i - 1, i + 1):        # a passage with the lines around it
                    if 0 <= j < n and spans[j][0] == spans[i][0] and j not in keep:
                        keep.add(j)
                        used += spans[j][2] - spans[j][1]
    out = [[] for _ in texts]
    before = -1
    for i in sorted(keep):
        t, a, b = spans[i]
        if a > 0 and i != before + 1:
            out[t].append(f"\n{MARK}\n" + heading(texts[t], a))
        out[t].append(texts[t][a:b])
        before = i
    return ["".join(x) for x in out]


def text_parts(message) -> list[tuple[int | None, str]]:
    content = message.get("content")
    if isinstance(content, str):
        return [(None, content)]
    if isinstance(content, list):
        return [(i, p["text"]) for i, p in enumerate(content) if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return []


def asked(text: str) -> list[str]:
    """Where a message asks: all of a short one, else its last and its first paragraph."""
    text = text.strip()
    if len(text) <= EDGE:
        return [text]
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [parts[-1][-EDGE // 2:], parts[0][:EDGE // 2]]


def shortened(messages: list[dict], budget: int) -> tuple[list[dict], str] | None:
    """(the messages with their long texts cut down and the note, those texts whole), or None where there is nothing to cut."""
    if not messages or messages[-1].get("role") != "user":
        return None
    for m in messages:
        if m.get("tool_calls") or m.get("role") == "tool":
            return None                            # an agent at work: what it read is its work, not a text to look things up in
        if isinstance(m.get("content"), list) and not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in m["content"]):
            return None
    last = text_parts(messages[-1])
    if not last:
        return None
    short = [t for _, t in last if len(t) < LONG and t.strip()]
    questions = asked(short[-1]) if short else asked(last[-1][1])
    where = [(i, j, t) for i, m in enumerate(messages) if m.get("role") == "user" for j, t in text_parts(m) if len(t) >= LONG]
    if not where:
        return None
    cut = excerpts([t for _, _, t in where], questions, budget)
    out = [dict(m) for m in messages]
    for (i, j, _), t in zip(where, cut):
        if j is None:
            out[i]["content"] = t
        else:
            out[i]["content"] = list(out[i]["content"])
            out[i]["content"][j] = {**out[i]["content"][j], "text": t}
    if out[0].get("role") in ("system", "developer") and isinstance(out[0].get("content"), str):
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + NOTE
    else:
        out.insert(0, {"role": "system", "content": NOTE})
    return out, "\0".join(t for _, _, t in where)


def shared(a: str, b: str) -> int:
    """The characters two texts start with alike."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def least_of(model: str | None) -> int:
    """The tokens from which that model's prompts are read in part first; 0: never."""
    every, *own = [w.strip() for w in (os.environ.get("BASALT_FIRST_READ") or "0").split(",")]
    named = dict(w.rsplit("=", 1) for w in own if "=" in w)
    return int(named.get(model or "", every) or 0)


def switched_on() -> bool | None:
    """What the page's switch says; None without one."""
    path = os.environ.get("BASALT_FIRST_READ_SWITCH")
    if not path or least_of(None) <= 0:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            kept = json.load(f)
        return isinstance(kept, dict) and kept.get("on") is True
    except (OSError, ValueError):
        return False


def switch(req: dict) -> dict | None:
    """The page's choice, {"on": true or false}, kept for the next starts too; it counts from the next request. None without a switch."""
    if switched_on() is None:
        return None
    if set(req) != {"on"} or type(req["on"]) is not bool:
        raise ValueError("on: true or false")
    path = os.environ["BASALT_FIRST_READ_SWITCH"]
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(req, f)
    os.replace(path + ".tmp", path)
    return {"status": "on" if req["on"] else "off"}


class Whole:
    """Stands for a long prompt that was not rendered: its length, from the short one's tokens a character."""

    def __init__(self, total: int):
        self.total = total

    def __len__(self) -> int:
        return self.total


class Plan:
    """A request that may be answered from a first read: its short prompt, and how to make the whole one again."""

    def __init__(self, ids, thinking, max_new, text: str, total: int, again):
        self.ids, self.thinking, self.max_new, self.text, self.total, self.again = ids, thinking, max_new, text, total, again
        self.whole, self.gen, self.at, self.piece, self.spent = None, None, 0, 16384, 0.0     # the read at rest: the ids, how many are read, the next piece


class FirstRead:
    def __init__(self, svc):
        self.svc = svc
        self.size = int(os.environ.get("BASALT_FIRST_READ_SIZE") or 6000)
        self.lock = threading.Condition()
        self.running = 0                           # requests in Service.run, the reads at rest left out
        self.ended = time.monotonic()
        self.whole = collections.deque(maxlen=8)   # (the engine's generation, a text it has read whole)
        self.pending = None                        # the plan whose whole prompt is to be read at rest
        self.reading = None                        # the cancel event of the read at rest
        self.held = False                          # the router took the card for another model: nothing is read until this one is back
        self.thread = None

    @property
    def least(self) -> int:
        return least_of(getattr(self.svc, "model", None))

    def offer(self, req, messages, tools, kwargs, max_new, force, image_access):
        """(a stand-in for the prompt's ids, thinking, max_new) with a plan put into `req`, where the prompt is long, asks something and
        has not been read yet; None where the request goes its usual way. The long prompt itself is not rendered here."""
        if self.least <= 0 or req.get("first_read") is False or tools or force or req.get("response_format") or req.get("_grammar"):
            return None
        chars = sum(len(t) for m in messages for _, t in text_parts(m))
        if chars < self.least * CHARS or switched_on() is False:
            return None
        t0 = time.monotonic()
        made = shortened(messages, int(self.size * CHARS))
        if made is None or self.has_read(made[1]):
            return None
        cut, text = made
        left = sum(len(t) for m in cut for _, t in text_parts(m))
        if left * 2 > chars:
            return None
        short, thinking, room = self.svc.prepare(cut, None, kwargs, max_new, image_access=image_access)
        total = int(chars * len(short) / max(1, left))
        again = lambda: self.svc.prepare(messages, tools, kwargs, max_new, force=force, image_access=image_access)
        req[REQUEST_KEY] = Plan(short, thinking, room, text, total, again)
        print(f"[server] first read: about {len(short)} of {total} tokens chosen in {1000 * (time.monotonic() - t0):.0f} ms", flush=True)
        return Whole(total), thinking, room

    # ---- requests -------------------------------------------------------------------------------------------------

    def enter(self) -> None:
        with self.lock:
            self.running += 1
            if self.reading is not None:
                self.reading.set()                 # the read at rest gives way

    def leave(self) -> None:
        with self.lock:
            self.running -= 1
            self.ended = time.monotonic()
            self.lock.notify_all()

    def run(self, plan: Plan, tools, sampling, cancel, **kw):
        """Service.run's events: the reply from the first read, or, where the model asks for the rest, from the whole prompt."""
        svc, held, text, done, open_ = self.svc, [], "", None, False
        with closing(svc.run(plan.ids, plan.thinking, tools, plan.max_new, sampling, cancel, **kw)) as events:
            for kind, x in events:
                if kind == "done":
                    done = x
                    break
                if open_ or kind == "ping":
                    yield kind, x
                elif kind == "event" and x.kind == "content":
                    text += x.text or ""
                    held.append((kind, x))
                    if not ASK.startswith(text.strip()[:len(ASK)]):
                        open_ = True
                        yield from held
                        held = []
                elif held:
                    held.append((kind, x))
                else:
                    yield kind, x                  # the thinking goes out as it comes
        if done is not None and not open_ and text.strip().startswith(ASK) and not cancel.is_set():
            print(f"[server] first read: the model asks for the rest: {plan.total} tokens are read", flush=True)
            ids, thinking, max_new = plan.again()
            yield from svc.run(ids, thinking, tools, max_new, sampling, cancel, **kw)
            self.note(plan.text)
            return
        yield from held
        if done is not None:
            if done.get("finish") != "cancel":
                self.later(plan)
            yield "done", done

    def has_read(self, text: str) -> bool:
        """Whether the engine has read this text whole, but for a last question in it."""
        gen = getattr(self.svc.engine, "gen", None)
        with self.lock:
            return any(g == gen and len(text) - shared(t, text) < LONG for g, t in self.whole)

    def note(self, text: str) -> None:
        with self.lock:
            self.whole.append((getattr(self.svc.engine, "gen", None), text))

    def hold(self) -> None:
        """Before this model leaves the card: the read at rest is not a request the router waits for, so it ends here, and none begins while
        another model has the card (it would wake or start this one beside it)."""
        with self.lock:
            self.held = True
            end = time.monotonic() + 30
            while self.reading is not None and time.monotonic() < end:
                self.reading.set()
                self.lock.wait(timeout=.5)

    def release(self) -> None:
        """This model has the card again."""
        with self.lock:
            self.held = False
            self.ended = time.monotonic()
            self.lock.notify_all()

    # ---- the rest, when nobody waits ------------------------------------------------------------------------------

    def later(self, plan: Plan) -> None:
        with self.lock:
            self.pending = plan
            if self.thread is None:
                self.thread = threading.Thread(target=self._rest, name="first-read", daemon=True)
                self.thread.start()
            self.lock.notify_all()

    def _rest(self) -> None:
        while not self.svc.stopping.is_set():
            with self.lock:
                wait = REST - (time.monotonic() - self.ended)
                if self.pending is None or self.running or self.held or wait > 0 or getattr(self.svc.engine, "asleep", False) is True:
                    self.lock.wait(timeout=max(.05, wait) if self.pending is not None and not self.running and wait > 0 else 5.0)
                    continue
                plan = self.pending
                stop = self.reading = threading.Event()
            try:
                whole = self._piece(plan, stop)
            except Exception as e:                 # a read nobody asked for never breaks anything: the next question reads
                print(f"[server] first read: the rest was not read ({e})", flush=True)
                with self.lock:
                    self.pending = self.reading = None
                    self.lock.notify_all()
                continue
            with self.lock:
                self.reading = None
                self.lock.notify_all()
                if whole and self.pending is plan:
                    self.pending = None
            if whole:
                self.note(plan.text)
                print(f"[server] first read: all {len(plan.whole)} tokens were read at rest, in {plan.spent:.1f} s", flush=True)
                plan.whole = None

    def _piece(self, plan: Plan, stop) -> bool:
        """Read the next piece of the whole prompt; True once all of it is read. A piece is a request of its own, so what one read stays
        when a request stops the next."""
        engine = self.svc.engine
        if getattr(engine, "gen", None) is None or not engine.alive():
            raise RuntimeError("the engine is not running")
        if plan.whole is None or plan.gen != engine.gen:
            ids, _, _ = plan.again()
            plan.whole, plan.at, plan.gen = (ids.ids() if hasattr(ids, "ids") else list(ids)), 0, engine.gen
        t0, last = time.monotonic(), None
        n = len(plan.whole)
        end = min(n, plan.at + plan.piece)
        if n - LAST - 2048 < end < n or (plan.at < n - LAST < end):
            end = n - LAST                         # a stop close before the question: the next one is read on from there
        with closing(self.svc.run(plan.whole[:end], False, None, 1, {"temperature": 0}, stop, at_rest=True)) as events:
            for kind, x in events:
                if kind == "done":
                    last = x
        took = time.monotonic() - t0
        plan.spent += took
        if last is None or last.get("finish") == "cancel" or stop.is_set():
            return False
        rate = (end - plan.at) / max(took, .01)
        plan.at, plan.piece = end, max(4096, min(65536, int(rate * PIECE_S) // 2048 * 2048))
        return end == n
