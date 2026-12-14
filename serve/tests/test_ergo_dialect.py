"""The Ergo dialect: the release's chat template rendered with the server's Jinja settings, the streamed reply parsed
into reasoning, answer and calls, and the architecture's place in the registry. Text only: no engine, no pack."""
import json
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.ergo import CALL, CALL_END, END_TURN, THINK, THINK_END, TURN, Ergo, ErgoParser

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "ergo_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}}]


def parse(text, thinking=True, tools=TOOLS, cuts=()):
    parser = ErgoParser(thinking=thinking, tools=tools)
    events, last = [], 0
    for at in sorted(set(c for c in cuts if 0 < c < len(text))):
        events += parser.feed(text[last:at])
        last = at
    events += parser.feed(text[last:]) + parser.finish()
    return ("".join(e.text for e in events if e.kind == "reasoning"),
            "".join(e.text for e in events if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
            "".join(e.text for e in events if e.kind == "tool_args"))


def render(messages, tools=None, **kwargs):
    d = Ergo()
    return d.template(TEMPLATE).render(messages, tools=tools, **d.template_kwargs(kwargs))


class Registry(unittest.TestCase):
    def test_the_architecture_selects_it(self):
        self.assertIsInstance(dialect_for("ergo"), Ergo)

    def test_stops_and_close(self):
        d = dialect_for("ergo")
        self.assertEqual(d.stop_texts, (END_TURN, "<eos>"))
        self.assertEqual(d.reasoning_close, THINK_END)


class Template(unittest.TestCase):
    def test_default_system_and_generation_prompt(self):
        text = render([{"role": "user", "content": "Hi"}])
        self.assertTrue(text.startswith("System" + TURN + "You are Ergo"))
        self.assertIn("\nUser" + TURN + "Hi" + END_TURN, text)
        self.assertTrue(text.endswith("\nAssistant" + TURN + THINK))

    def test_thinking_off_closes_the_block(self):
        text = render([{"role": "user", "content": "Hi"}], enable_thinking=False)
        self.assertTrue(text.endswith("\nAssistant" + TURN + THINK + THINK_END))

    def test_tools_and_a_call_round_trip(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "r",
                 "tool_calls": [{"id": "a", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "tool_call_id": "a", "content": "sunny"}]
        text = render(msgs, tools=TOOLS)
        self.assertIn("The tool definition is:", text)
        self.assertIn("\"name\":\"get_weather\"", text)
        written = THINK + "r" + THINK_END + CALL + '{"name":"get_weather","arguments":{"city":"Paris"}}' + CALL_END
        self.assertIn("Assistant" + TURN + written + END_TURN, text)
        self.assertIn("\nCodeExecutor" + TURN + "sunny" + END_TURN, text)


class Parser(unittest.TestCase):
    REPLY = ("think hard" + THINK_END + "Let me check." + CALL + '{"name":"get_weather","arguments":{"city":"Paris",'
             '"days":2}}' + CALL_END)

    def test_reasoning_answer_call(self):
        reasoning, answer, calls, args = parse(self.REPLY)
        self.assertEqual(reasoning, "think hard")
        self.assertEqual(answer, "Let me check.")
        self.assertEqual(calls, [("get_weather", {"city": "Paris", "days": 2})])
        self.assertEqual(json.loads(args), {"city": "Paris", "days": 2})

    def test_every_cut_gives_the_same(self):
        whole = parse(self.REPLY)
        for cut in range(1, len(self.REPLY)):
            self.assertEqual(parse(self.REPLY, cuts=(cut,)), whole, cut)

    def test_opening_written_by_the_model(self):
        self.assertEqual(parse(THINK + self.REPLY)[:2], ("think hard", "Let me check."))

    def test_thinking_off(self):
        reasoning, answer, calls, _ = parse("Hello", thinking=False)
        self.assertEqual((reasoning, answer, calls), ("", "Hello", []))

    def test_no_tools_keeps_the_marker_as_text(self):
        _, answer, calls, _ = parse("a" + CALL + "b", thinking=False, tools=None)
        self.assertEqual((answer, calls), ("a" + CALL + "b", []))

    def test_broken_call_is_dropped(self):
        _, answer, calls, _ = parse("x" + CALL + "{not json" + CALL_END + "y", thinking=False)
        self.assertEqual((answer, calls), ("xy", []))

    def test_string_arguments(self):
        _, _, calls, _ = parse(CALL + '{"name":"f","arguments":"{\\"a\\":1}"}' + CALL_END, thinking=False)
        self.assertEqual(calls, [("f", {"a": 1})])


if __name__ == "__main__":
    unittest.main()
