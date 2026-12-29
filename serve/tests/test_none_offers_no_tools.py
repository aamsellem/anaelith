"""tool_choice "none" takes the tools out of the prompt here (upstream keeps them, ServicePrompt.none_keeps_tools)."""
import unittest
from unittest import mock

from serve.service_prompt import ServicePrompt
from serve.tests.test_mistral5_calls import ANSWER, TOOLS, Base, Replies


class NoneOffersNoTools(Base):
    def prompt_for(self, keeps: bool) -> str:
        with mock.patch.object(ServicePrompt, "none_keeps_tools", keeps):
            self.serve(ANSWER)
            self.post({"messages": Replies.MSG, "tools": TOOLS, "tool_choice": "none"})
            return self.prompt()

    def test_the_declarations_leave_the_prompt(self):
        self.assertNotIn("[AVAILABLE_TOOLS]", self.prompt_for(False))
        self.assertNotIn("Do not call tools", self.prompt_for(False))
        self.assertIn("[AVAILABLE_TOOLS]", self.prompt_for(True))


del Base

if __name__ == "__main__":
    unittest.main()
