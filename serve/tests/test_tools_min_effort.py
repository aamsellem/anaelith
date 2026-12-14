"""--tools-min-effort: a request that offers tools and turns thinking off thinks at that effort instead. No engine."""
import unittest

from serve.service import Service

TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


class ToolsMinEffort(unittest.TestCase):
    """--tools-min-effort: thinking off becomes that effort when the request offers tools, and only then."""

    def effort(self, level, tools, kwargs, force=None):
        svc = Service.__new__(Service)
        svc.tools_min_effort = level
        return Service.tools_effort(svc, tools, kwargs, force)

    def test_thinking_off_with_tools(self):
        off = {"enable_thinking": False}
        self.assertEqual(self.effort("low", TOOLS, off), {"reasoning_effort": "low"})
        self.assertEqual(self.effort("20", TOOLS, {**off, "drop_thinking": False}), {"drop_thinking": False, "reasoning_effort": 20})

    def test_left_as_asked(self):
        off = {"enable_thinking": False}
        self.assertEqual(self.effort(None, TOOLS, off), off)                                  # the option is not set
        self.assertEqual(self.effort("low", None, off), off)                                  # no tools
        self.assertEqual(self.effort("low", TOOLS, {"reasoning_effort": "max"}), {"reasoning_effort": "max"})   # thinking on
        self.assertEqual(self.effort("low", TOOLS, {}), {})                                   # the model's default
        self.assertEqual(self.effort("low", TOOLS, off, force="<call"), off)                  # a forced call


if __name__ == "__main__":
    unittest.main()
