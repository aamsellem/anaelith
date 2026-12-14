"""The DeepSeek-V4.1 parser's tolerant reading, for a request that offers tools: call markup that lost its block
header, its DSML marker or a `string` attribute still becomes tool calls, and prose never does. The malformed replies
are ones DeepSeek-V4.1-Flash-1214 (2-bit experts) wrote on two Olares Ones. Text only: no engine, no pack."""
import json
import unittest

from serve.models.deepseek41 import DeepseekParser
from serve.tests.test_deepseek41_dialect import CALLS, CALLS_END, invoke, parse

TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
         {"name": "set_mode", "parameters": {"type": "object", "properties": {
             "mode": {"type": "string"}, "level": {"type": "integer"}, "zones": {"type": "array", "items": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
BODY = "def handler_0(request, db):\n    row = db.get(0, request.user)\n    if row is None:\n        raise NotFound('item 0')\n    return row\n"
# a reply as written: a line of noise, then the call without the block header and without the DSML marker
BARE = ("\n\n            <limit applies to the file content? I'm pushing the exact content verbatim to /tmp/handlers.py.>\n"
        '    <invoke name="write_file">\n        <parameter name="path">/tmp/handlers.py</parameter>\n'
        '        <parameter name="content">' + BODY + "</parameter>\n    </invoke>")
NO_HEADER = ('I\'ll apply an unusual "silent" mode.\n\n<｜DSML｜ invoke name="set_mode">\n'
             '<｜DSML｜ parameter name="mode" string="true">silent</｜DSML｜ parameter>\n'
             '<｜DSML｜ parameter name="level" string="false">3</｜DSML｜ parameter>\n'
             '<｜DSML｜ parameter name="zones" string="false">["north", "west"]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n' + CALLS_END)
OTHER_DIALECT = ('<function_calls>\n<invoke name="get_weather">\n<parameter name="city">Paris</parameter>\n</invoke>\n'
                 '<invoke name="get_weather">\n<parameter name="city">Lyon</parameter>\n</invoke>\n</function_calls>')
# replies with no call in them, as written
NOISE = ("\n\n9678325/1111111≈8.71\n\nI couldn’t work out a valid wind-direction mapping from the tool, so I left it unset "
         "rather than claim something unsupported.")
SCRATCH = ("\n\n potentially harmful? No, just writing code. Use write_file with exact content. Need include unchanged. "
           "Let's call. \nWait tool call commentary. Let's call write_file. \n")


def calls_of(text, tools=TOOLS, thinking=False, cuts=None):
    _, content, calls, streamed = parse(text, thinking, cuts, tools)
    return content, [(c.name, c.arguments) for c in calls], streamed


class Tolerant(unittest.TestCase):
    def every_split(self, text, want_calls, want_content=None):
        for cuts in ([], [7, 40, 90], list(range(1, len(text)))):
            content, calls, streamed = calls_of(text, cuts=[c for c in cuts if c < len(text)])
            self.assertEqual(calls, want_calls, cuts[:3])
            self.assertEqual([json.loads(s) for s in streamed], [a for _, a in want_calls], cuts[:3])   # the streamed JSON is the call's
            if want_content is not None:
                self.assertEqual(content.rstrip(), want_content, cuts[:3])   # a gap already streamed stays

    def test_bare_invoke_after_a_line_of_noise(self):
        self.every_split(BARE, [("write_file", {"path": "/tmp/handlers.py", "content": BODY})])
        self.assertIn("<limit applies", calls_of(BARE)[0])          # the noise stays text

    def test_invoke_without_the_block_header(self):
        self.every_split(NO_HEADER, [("set_mode", {"mode": "silent", "level": 3, "zones": ["north", "west"]})],
                         'I\'ll apply an unusual "silent" mode.')

    def test_another_dialects_block(self):
        self.every_split(OTHER_DIALECT, [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Lyon"})])
        self.assertEqual(calls_of(OTHER_DIALECT)[0], "")             # in one piece the foreign header is dropped

    def test_bare_invokes_inside_a_dsml_block(self):
        text = CALLS + '<invoke name="get_weather">\n<parameter name="city">Nice</parameter>\n</invoke>\n' + CALLS_END + "Done."
        self.every_split(text, [("get_weather", {"city": "Nice"})], "Done.")

    def test_missing_string_attribute_is_typed_by_the_schema(self):
        text = CALLS + ('<｜DSML｜ invoke name="set_mode">\n<｜DSML｜ parameter name="mode">eco</｜DSML｜ parameter>\n'
                        '<｜DSML｜ parameter name="level">4</｜DSML｜ parameter>\n<parameter name="zones">["south"]</parameter>\n'
                        '<｜DSML｜ parameter name="note">hello</｜DSML｜ parameter>\n<parameter name="count"> 5 </parameter>\n'
                        '</｜DSML｜ invoke>\n') + CALLS_END
        self.every_split(text, [("set_mode", {"mode": "eco", "level": 4, "zones": ["south"], "note": "hello", "count": 5})])

    def test_a_declared_string_stays_a_string(self):
        text = '<invoke name="write_file">\n<parameter name="path">42</parameter>\n<parameter name="content">{"a": 1}</parameter>\n</invoke>'
        self.every_split(text, [("write_file", {"path": "42", "content": '{"a": 1}'})])

    def test_dsml_value_keeps_bare_markup(self):
        inner = 'see <invoke name="write_file"> and </parameter> and </invoke>'
        text = CALLS + invoke("write_file", path="/tmp/x.md", content=inner) + CALLS_END
        self.every_split(text, [("write_file", {"path": "/tmp/x.md", "content": inner})])

    def test_well_formed_replies_read_the_same_with_and_without_tools(self):
        for text in ("Plain answer.", "Text\n\n" + CALLS + invoke("set_mode", mode="eco", level=("2", False)) + CALLS_END,
                     CALLS + invoke("get_weather", city="Paris") + invoke("get_weather", city="Lyon") + CALLS_END + "After.",
                     "thinking</think>Answer\n\n" + CALLS + invoke("write_file", path="a", content="b\n<c>") + CALLS_END):
            thinking = "</think>" in text
            for cuts in ([], list(range(1, len(text)))):
                a, b = parse(text, thinking, cuts, TOOLS), parse(text, thinking, cuts, None)
                self.assertEqual((a[0], a[1], [(c.name, c.arguments) for c in a[2]], a[3]),
                                 (b[0], b[1], [(c.name, c.arguments) for c in b[2]], b[3]), text[:30])

    # ---------------------------------------------------------------- prose stays prose
    def test_without_tools_nothing_changes(self):
        for text in (BARE, OTHER_DIALECT, NO_HEADER):
            content, calls, _ = calls_of(text, tools=None)
            self.assertEqual(calls, [])
            self.assertIn("invoke name=", content)

    def test_a_tool_the_request_does_not_offer(self):
        text = '<invoke name="delete_everything">\n<parameter name="path">/</parameter>\n</invoke>'
        for cuts in ([], list(range(1, len(text)))):
            content, calls, _ = calls_of(text, cuts=cuts)
            self.assertEqual((content, calls), (text, []), cuts[:3])

    def test_an_example_in_a_fence_or_in_a_sentence(self):
        fenced = 'The old format was:\n```xml\n<invoke name="write_file">\n<parameter name="path">a</parameter>\n</invoke>\n```\nIt is gone.'
        inline = 'Use <invoke name="write_file"> to write, then close it with </invoke>.'
        listed = '- step one\n- then <invoke name="get_weather">\n<parameter name="city">Paris</parameter>\n</invoke>'
        for text in (fenced, inline, listed):
            for cuts in ([], list(range(1, len(text)))):
                content, calls, _ = calls_of(text, cuts=cuts)
                self.assertEqual((content, calls), (text, []), (text[:20], cuts[:3]))

    def test_replies_without_markup(self):
        for text in (NOISE, SCRATCH, "A </parameter> and a </invoke> alone, and <parameter name=\"x\">1</parameter>."):
            for cuts in ([], list(range(1, len(text)))):
                content, calls, _ = calls_of(text, cuts=cuts)
                self.assertEqual((content, calls), (text, []), cuts[:3])

    def test_a_cut_off_bare_call_is_no_call(self):
        text = '<invoke name="write_file">\n<parameter name="path">/tmp/a</parameter>\n<parameter name="content">def f():'
        for cuts in ([], list(range(1, len(text)))):
            self.assertEqual(calls_of(text, cuts=cuts)[1], [], cuts[:3])

    def test_noise_inside_a_bare_invoke_closes_it_without_a_call(self):
        text = '<invoke name="write_file">\nActually, never mind.\nHere is the answer.'
        content, calls, _ = calls_of(text)
        self.assertEqual(calls, [])
        self.assertIn("Here is the answer.", content)


if __name__ == "__main__":
    unittest.main()
