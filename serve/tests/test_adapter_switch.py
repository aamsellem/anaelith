"""The adapter switch ("uncensored", "control_vector"): the request line's `adapter=@on|@off`, which runs the request with the
engine's unnamed --adapter or with the base model."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = "experimental_speed_projection"   # its first name


class Http(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok", max_context=4096)
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def sent(self, **extra) -> str:
        """The sampling keys of the one request the engine was sent for this body."""
        self.engine.requests.clear()
        body = {"model": "basalt", "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": "hi"}], **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
        return ProcessEngine.sampling_keys(self.engine.requests[0][1])

    def test_false_asks_for_the_base_model(self):
        self.assertIn(" adapter=@off", self.sent(**{KEY: False}))
        self.assertIn(" adapter=@on", self.sent(**{KEY: True}))

    def test_absent_sends_no_adapter_key(self):
        for extra in ({}, {KEY: None}):
            with self.subTest(extra=extra):
                self.assertNotIn("adapter=", self.sent(**extra))


    def test_plain_names(self):
        for name in ("uncensored", "control_vector"):
            with self.subTest(name=name):
                self.assertIn(" adapter=@off", self.sent(**{name: False}))
                self.assertIn(" adapter=@on", self.sent(**{name: True}))

    def test_inside_chat_template_kwargs(self):
        for name in (KEY, "uncensored", "control_vector"):
            with self.subTest(name=name):
                self.assertIn(" adapter=@off", self.sent(chat_template_kwargs={name: False}))
                self.assertIn(" adapter=@on", self.sent(chat_template_kwargs={name: True}))

    def test_top_level_wins_over_template_kwargs(self):
        self.assertIn(" adapter=@on", self.sent(uncensored=True, chat_template_kwargs={"uncensored": False}))

    def test_disagreeing_names_or_a_non_boolean_are_refused(self):
        for extra in ({"uncensored": True, KEY: False}, {"uncensored": "no"},
                      {"chat_template_kwargs": {"uncensored": False, "control_vector": True}}):
            with self.subTest(extra=extra):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.sent(**extra)
                self.assertEqual(e.exception.code, 400)

if __name__ == "__main__":
    unittest.main()
