"""The first read (serve/first_read.py): what is read of a long text, who answers, and the read at rest. No engine, no pack."""
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from serve import first_read as F
from serve.tool_calls import Event


def library(n=60):
    return "\n\n".join(f"=== File notes/{i}.md ===\n" + f"The harbour of Port{i} was opened in {1700 + i}.\n" +
                       "Nothing else of interest is said in this line of the file.\n" * 30 for i in range(n))


class Engine:
    gen = 1

    def alive(self):
        return True


class Svc:
    """Answers from what it is given: the year where the line was read, READ_ALL where it was not."""

    def __init__(self, think=False):
        self.engine, self.stopping, self.runs, self.think = Engine(), threading.Event(), [], think
        self.slow = 0.0

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None):
        return list("\n".join(m["content"] if isinstance(m["content"], str) else "".join(p["text"] for p in m["content"])
                              for m in messages)), False, max_new or 100

    def run(self, ids, thinking, tools, max_new, sampling, cancel, at_rest=False, **kw):
        text = "".join(ids)
        self.runs.append((len(ids), at_rest))
        end = time.monotonic() + (self.slow if at_rest else 0)
        while time.monotonic() < end:
            if cancel.is_set():
                yield "done", {"finish": "cancel"}
                return
            time.sleep(.01)
        if self.think:
            yield "event", Event("reasoning", "hm")
        for piece in (("17", "42.") if "Port42 was opened in 1742" in text else ("REA", "D_ALL")):
            yield "event", Event("content", piece)
        yield "done", {"finish": "stop"}


def answer(svc, first, question, body=None, req=None, **kw):
    req = {} if req is None else req
    messages = [{"role": "user", "content": (body or library()) + "\n\n" + question}]
    stand_in = first.offer(req, messages, kw.get("tools"), {}, 100, kw.get("force"), None)
    plan = req.get(F.REQUEST_KEY)
    if plan is None:
        assert stand_in is None
        return None
    total = len(messages[0]["content"])
    assert abs(len(stand_in[0]) - total) < total / 4
    first.enter()
    try:
        return list(first.run(plan, None, {}, threading.Event()))
    finally:
        first.leave()


def said(events):
    return "".join(x.text for k, x in events if k == "event" and x.kind == "content")


class TestChoice(unittest.TestCase):
    def test_the_passage_its_heading_and_the_marks(self):
        out = F.excerpts([library()], ["When was the harbour of Port42 opened?"], 3000)[0]
        self.assertIn("Port42 was opened in 1742", out)
        self.assertRegex(out, r"(?s)not read yet \.\.\.\]\n=== File notes/4[12]\.md.*Port42")
        self.assertLess(len(out), 9000)
        self.assertTrue(out.startswith("=== File notes/0.md"))      # the ends stay

    def test_order_and_text_are_kept(self):
        text = library()
        out = F.excerpts([text], ["Port9 Port50"], 6000)[0]
        self.assertLess(out.index("Port9 "), out.index("Port50 "))
        for piece in out.split("\n" + F.MARK + "\n"):
            self.assertIn(piece if text.startswith(piece) else piece.split("\n", 1)[1], text)     # the heading, then the text as it is

    def test_words_of_names_and_of_scripts_without_spaces(self):
        self.assertEqual(F.words("loadRank max_queue"), ["load", "rank", "max", "queue"])
        self.assertEqual(F.words("港口开放"), ["港口", "口开", "开放"])

    def test_a_question_first_or_last_or_alone(self):
        body = library()
        for messages in ([{"role": "user", "content": "When was Port42 opened?\n\n" + body}],
                         [{"role": "user", "content": body + "\n\nWhen was Port42 opened?"}],
                         [{"role": "user", "content": body}, {"role": "assistant", "content": "Read."},
                          {"role": "user", "content": "When was Port42 opened?"}],
                         [{"role": "user", "content": [{"type": "text", "text": body}, {"type": "text", "text": "When was Port42 opened?"}]}]):
            cut, _ = F.shortened(messages, 3000)
            self.assertIn("1742", str(cut))
            self.assertLess(len(str(cut)), 12000)
            self.assertEqual(cut[0]["role"], "system")

    def test_the_callers_messages_are_left_alone(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": library() + "\n\nPort42?"}]
        before = repr(messages)
        cut, _ = F.shortened(messages, 3000)
        self.assertEqual(repr(messages), before)
        self.assertTrue(cut[0]["content"].startswith("Be brief.\n\n"))

    def test_an_agent_a_picture_and_a_short_prompt_are_read_as_they_are(self):
        body = {"role": "user", "content": library()}
        for messages in ([body, {"role": "assistant", "content": "", "tool_calls": [{}]}, {"role": "tool", "content": "x"}],
                         [{"role": "user", "content": [{"type": "text", "text": library()}, {"type": "image_url"}]}],
                         [{"role": "user", "content": "Hello"}], [body, {"role": "assistant", "content": "x"}], []):
            self.assertIsNone(F.shortened(messages, 3000))


class TestReply(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"BASALT_FIRST_READ": "5000", "BASALT_FIRST_READ_SIZE": "1000"})
        self.env.start()
        self.addCleanup(self.env.stop)
        mock.patch.object(F, "REST", .05).start()
        self.addCleanup(mock.patch.stopall)

    def until(self, what, s=5):
        end = time.monotonic() + s
        while not what() and time.monotonic() < end:
            time.sleep(.01)
        self.assertTrue(what())

    def test_answered_at_once_then_read_whole_at_rest(self):
        svc = Svc()
        first = F.FirstRead(svc)
        events = answer(svc, first, "When was Port42 opened?")
        self.assertEqual(said(events), "1742.")
        self.assertEqual([k for k, _ in events].count("done"), 1)
        self.assertLess(svc.runs[0][0], 20000)
        self.until(lambda: first.whole)
        self.assertEqual(svc.runs[-1], (len(library()) + 2 + len("When was Port42 opened?"), True))
        sizes = [n for n, rest in svc.runs if rest]
        self.assertEqual(sizes, sorted(sizes))                      # each piece goes on from the one before
        self.assertIsNone(answer(svc, first, "And Port43?"))        # in memory now: read as it is
        svc.stopping.set()

    def test_the_model_asks_for_the_rest(self):
        svc = Svc(think=True)
        first = F.FirstRead(svc)
        body = library().replace("Port42 was", "Port42 was ", 1).replace("Port42 was  opened", "Port42 was opened")
        with mock.patch.object(F, "excerpts", lambda texts, q, b: [t[:500] for t in texts]):    # a choice that misses
            events = answer(svc, first, "When was Port42 opened?", body)
        self.assertEqual(said(events), "1742.")                     # READ_ALL never reaches the client
        self.assertEqual([k for k, _ in events].count("done"), 1)
        self.assertGreater(svc.runs[1][0], 20000)
        self.assertIsNone(first.pending)
        self.assertIn(True, [True for _ in first.whole])

    def test_a_request_stops_the_read_at_rest_which_starts_again(self):
        svc = Svc()
        svc.slow = .6
        first = F.FirstRead(svc)
        answer(svc, first, "When was Port42 opened?")
        self.until(lambda: len(svc.runs) == 3)                      # a piece is read, the second runs
        first.enter()
        self.until(lambda: first.reading is None)
        self.assertFalse(first.whole)
        time.sleep(.2)
        self.assertEqual(len(svc.runs), 3)                          # not while the request runs
        svc.slow = 0
        first.leave()
        self.until(lambda: first.whole)
        self.assertEqual(svc.runs[3], svc.runs[2])                  # from where it stood, not from the start
        svc.stopping.set()

    def test_nothing_is_read_while_another_model_has_the_card(self):
        svc = Svc()
        svc.slow = .6
        first = F.FirstRead(svc)
        answer(svc, first, "When was Port42 opened?")
        self.until(lambda: first.reading is not None)
        t0 = time.monotonic()
        first.hold()                                                # what the router does before it parks or ends the model
        self.assertIsNone(first.reading)
        self.assertLess(time.monotonic() - t0, .5)
        runs = len(svc.runs)
        time.sleep(.3)
        self.assertEqual(len(svc.runs), runs)
        svc.slow, svc.engine.asleep = 0, True
        first.release()
        time.sleep(.3)
        self.assertEqual(len(svc.runs), runs)                       # asleep: a read would wake it
        svc.engine.asleep = False
        first.release()
        self.until(lambda: first.whole)
        svc.stopping.set()

    def test_off_tools_and_a_refusal(self):
        svc = Svc()
        first = F.FirstRead(svc)
        self.assertIsNone(answer(svc, first, "Port42?", tools=[{"name": "x"}]))
        self.assertIsNone(answer(svc, first, "Port42?", req={"first_read": False}))
        self.assertIsNone(answer(svc, first, "Port42?", req={"response_format": {"type": "json_object"}}))
        with mock.patch.dict(os.environ, {"BASALT_FIRST_READ": "0"}):
            self.assertIsNone(answer(svc, first, "Port42?"))

    def test_an_engine_that_restarted_has_read_nothing(self):
        svc = Svc()
        first = F.FirstRead(svc)
        answer(svc, first, "When was Port42 opened?")
        self.until(lambda: first.whole)
        svc.engine.gen = 2
        self.assertIsNotNone(answer(svc, first, "When was Port42 opened?"))
        svc.stopping.set()

    def test_a_length_of_its_own_for_a_model(self):
        with mock.patch.dict(os.environ, {"BASALT_FIRST_READ": "32768, Quick-1=80000"}):
            self.assertEqual([F.least_of(m) for m in (None, "Other", "Quick-1")], [32768, 32768, 80000])
        with mock.patch.dict(os.environ, {"BASALT_FIRST_READ": ""}):
            self.assertEqual(F.least_of("Quick-1"), 0)

    def test_the_pages_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "first_read.json")
            self.assertIsNone(F.switched_on())
            self.assertIsNone(F.switch({"on": True}))
            with mock.patch.dict(os.environ, {"BASALT_FIRST_READ_SWITCH": path}):
                svc = Svc()
                first = F.FirstRead(svc)
                self.assertIs(F.switched_on(), False)               # off until it is turned on
                self.assertIsNone(answer(svc, first, "Port42?"))
                self.assertEqual(F.switch({"on": True}), {"status": "on"})
                self.assertIsNotNone(answer(svc, first, "Port42?"))  # from the next request, without a start
                self.assertEqual(F.switch({"on": False}), {"status": "off"})
                self.assertIsNone(answer(svc, first, "Port43?"))
                for bad in ({}, {"on": 1}, {"on": True, "x": 1}):
                    with self.assertRaises(ValueError):
                        F.switch(bad)
                svc.stopping.set()


if __name__ == "__main__":
    unittest.main()
