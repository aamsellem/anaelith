"""A request names the model it wants. With one model configured, a request with no name or any non-blank name gets that
model (#456), while an empty/blank name is a 404; with several, a missing or unknown name is a 404 (mock engines)."""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve import startup  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ALIAS, FILE = "Qwen 3.8 FN", "Qwen3.8-FN-NVFP4.basalt"
MSGS = [{"role": "user", "content": "hi"}]
PATHS = {"/v1/chat/completions": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages/count_tokens": {"messages": MSGS},
         "/v1/responses": {"input": "hi", "max_output_tokens": 8}}


class Base(unittest.TestCase):
    """One server per subclass: the models it serves are `MODELS`, one entry per model file."""
    MODELS = ((ALIAS, FILE),)

    def setUp(self):
        tok = ByteTokenizer()
        svcs = []
        for alias, file in self.MODELS:
            engine = MockEngine(tok, ["Hello."], max_context=4096)
            engine.model_path = "/packs/" + file
            svcs.append(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=alias))
        self.httpd = serve(svcs[0] if len(svcs) == 1 else Router(svcs), port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def assert_name_404(self, path, name):
        """A name of its own that serves nothing: the 404 in the shape of the API called."""
        status, raw = self.post(path, {"model": name, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        want = f"model: {name}" if path.startswith("/v1/messages") else f"The model '{name}' does not exist"
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err, {"type": "error", "error": {"type": "not_found_error", "message": want}})
        else:
            self.assertEqual(err, {"error": {"message": want, "type": "invalid_request_error",
                                             "param": "model", "code": "model_not_found"}})

    def assert_no_name_404(self, path, body):
        """No name of any kind: the request says which model it wants, and here it does not."""
        status, raw = self.post(path, {**body, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err["error"], {"type": "not_found_error", "message": "model: required"})
        else:
            self.assertEqual(err["error"]["message"], "model is required")
            self.assertEqual(err["error"]["param"], "model")


class ModelName(Base):
    def test_the_listed_name_and_the_file_name_are_served(self):
        for path, body in PATHS.items():
            for name in (ALIAS, FILE):
                with self.subTest(path=path, name=name):
                    status, _ = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200)

    def test_an_unknown_name_is_served_by_the_one_model(self):
        # #456: one model loaded cannot route anywhere else, so any non-blank name is served by it, as Strata does.
        for path, body in PATHS.items():
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "本机-anything", **body})
                self.assertEqual(status, 200, raw)

    def test_the_fallback_reply_names_the_served_model_not_the_requested(self):
        _, raw = self.post("/v1/chat/completions", {"model": "gpt-x", **PATHS["/v1/chat/completions"]})
        self.assertIn(f'"model": "{ALIAS}"', raw)
        self.assertNotIn("gpt-x", raw)
        _, raw = self.post("/v1/messages", {"model": "gpt-x", **PATHS["/v1/messages"]})
        self.assertIn(f'"model": "{ALIAS}"', raw)
        self.assertNotIn("gpt-x", raw)

    def test_blank_is_404_in_the_api_shape(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "  ")

    def test_an_empty_name_is_not_a_name(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "")

    def test_no_name_or_a_null_one_goes_to_the_only_model(self):
        for path, body in PATHS.items():
            for extra in ({}, {"model": None}):
                with self.subTest(path=path, extra=extra):
                    status, raw = self.post(path, {**extra, **body})
                    self.assertEqual(status, 200, raw)
                    if path != "/v1/messages/count_tokens":     # it answers a count, not a message
                        self.assertIn(f'"model": "{ALIAS}"', raw)

    def test_the_response_names_the_served_model(self):
        for stream in (False, True):
            _, raw = self.post("/v1/chat/completions", {"model": FILE, "stream": stream, **PATHS["/v1/chat/completions"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/messages", {"model": FILE, "stream": stream, **PATHS["/v1/messages"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/responses", {"model": FILE, "stream": stream, **PATHS["/v1/responses"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)


class SeveralModels(Base):
    MODELS = (("First", "first.basalt"), ("Second", "second.basalt"))

    def test_every_name_still_routes(self):
        for path, body in PATHS.items():
            for name in ("First", "second.basalt"):
                with self.subTest(path=path, name=name):
                    status, raw = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200, raw)

    def test_missing_or_null_is_404(self):
        for path in PATHS:
            for body in ({}, {"model": None}):
                with self.subTest(path=path, body=body):
                    self.assert_no_name_404(path, body)

    def test_an_empty_name_is_not_a_name(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "")


class ModelToCome(Base):
    """A model that BASALT_COMING names is answered with its reason, not by the one model served."""

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "coming.json"
        env = mock.patch.dict(os.environ, {"BASALT_COMING": str(self.file)})
        env.start()
        self.addCleanup(env.stop)

    def test_its_reason_is_a_503_and_other_names_are_served(self):
        self.file.write_text(json.dumps({"Second": "downloading, 43 %", ALIAS: "never read: it is served"}))
        for path, body in PATHS.items():
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "Second", **body})
                self.assertEqual(status, 503, raw)
                self.assertEqual(json.loads(raw)["error"]["message"], "Second is not ready: downloading, 43 %")
                for name in (ALIAS, "another-name"):
                    self.assertEqual(self.post(path, {"model": name, **body})[0], 200)

    def test_without_the_file_or_with_a_broken_one_nothing_changes(self):
        path = "/v1/chat/completions"
        for text in (None, "", "[]", '{"Second": 3}'):
            if text is not None:
                self.file.write_text(text)
            self.assertEqual(self.post(path, {"model": "Second", **PATHS[path]})[0], 200, text)


class CurrentName(Base):
    """BASALT_CURRENT_NAME: one more name, for the model on the card. A request under it switches nothing, and it is listed with what every model can do."""
    MODELS = (("One", "one.basalt"), ("Two", "two.basalt"))

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.once = Path(folder.name) / "card"
        env = mock.patch.dict(os.environ, {"BASALT_CURRENT_NAME": "Anaelith", "BASALT_CARD_ONCE": str(self.once)})
        env.start()
        self.addCleanup(env.stop)

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_it_answers_with_the_model_on_the_card(self):
        path = "/v1/chat/completions"
        for name in ("Two", "One", "Two"):
            self.assertEqual(self.post(path, {"model": name, **PATHS[path]})[0], 200)
            for p, body in PATHS.items():
                status, raw = self.post(p, {"model": "Anaelith", **body})
                self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(self.post(path, {"model": "Anaelith", **PATHS[path]})[1])["model"], name)
            self.assertEqual(self.get("/health")[1]["model"], name)
        self.assertEqual(self.post(path, {"model": "Three", **PATHS[path]})[0], 404)

    def test_it_is_listed_last_and_not_on_the_page(self):
        rows = self.get("/v1/models")[1]["data"]
        self.assertEqual([r["id"] for r in rows], ["One", "Two", "Anaelith"])
        self.assertEqual(rows[-1]["context_length"], min(r["context_length"] for r in rows[:-1]))
        self.assertEqual([r["id"] for r in self.get("/metrics?format=json")[1]["models"]], ["One", "Two"])

    def test_its_card_is_given_once(self):
        status, card = self.get("/api/model-spec")
        self.assertEqual((status, card["name"], card["mode"]), (200, "Anaelith", "chat"))
        self.assertTrue(card["supports"]["supports_function_calling"])
        self.assertNotIn("supports_vision", card["supports"])               # these models read text only
        self.assertEqual(self.get("/api/model-spec")[0], 404)
        self.once.write_text("Anaelith\n")                                  # an older server's file, or a card that said something else
        self.assertEqual(self.get("/api/model-spec"), (200, card))
        self.assertEqual(self.get("/api/model-spec")[0], 404)
        self.once.unlink()
        with mock.patch.dict(os.environ, {"BASALT_CURRENT_NAME": ""}):
            self.assertEqual(self.get("/api/model-spec")[0], 404)
            self.assertEqual(len(self.get("/v1/models")[1]["data"]), 2)
        self.assertFalse(self.once.exists())

    def test_no_card_before_every_model_is_checked(self):
        row = lambda name, state, **k: {"id": name, "status": {"value": state}, "context_length": 1000, **k}
        sees = {"architecture": {"input_modalities": ["text", "image"]}}
        self.assertIsNone(startup.card_once([row("One", "loaded", **sees), row("Two", startup.STARTING)]))
        self.assertFalse(self.once.exists())
        card = startup.card_once([row("One", "loaded", **sees), row("Two", startup.FAILED)])         # one that cannot run says nothing
        self.assertTrue(card["supports"]["supports_vision"])
        self.assertIsNone(startup.card_once([row("One", "unloaded", **sees)]))

    def test_it_tells_the_router_it_is_ready(self):
        self.assertEqual(self.get("/api/progress"), (200, {"phase": "ready"}))


if __name__ == "__main__":
    unittest.main()
