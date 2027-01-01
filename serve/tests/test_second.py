"""A model split over two machines, as the server knows it: what it says of the second one, the choice to use it, the engine's own variables, and a model whose
other half is away is refused while the one on the card stays."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import startup  # noqa: E402
from serve.engine.vision_env import child_env  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.tests.test_model_name import PATHS, Base  # noqa: E402

CHAT = "/v1/chat/completions"


class Second(Base):
    MODELS = (("One", "one.basalt"), ("Two", "two.basalt"))

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = {k: Path(folder.name) / k.lower() for k in ("SECOND", "HOLD", "ENGINE_ENV", "PAIR", "SHELF")}
        env = mock.patch.dict(os.environ, {f"BASALT_{k}": str(p) for k, p in self.at.items()} | {"BASALT_CURRENT_NAME": "Anaelith"})
        env.start()
        self.addCleanup(env.stop)

    def test_a_held_model_is_refused_and_the_other_stays(self):
        self.assertEqual(self.post(CHAT, {"model": "One", **PATHS[CHAT]})[0], 200)
        self.at["HOLD"].write_text(json.dumps({"Two": "the second One does not answer"}))
        loaded = mock.patch.object(Service, "loaded", lambda svc: svc.model != "Two")      # the mock engine always is
        loaded.start()
        self.addCleanup(mock.patch.stopall)
        for path, body in {**PATHS, "/v1/load": {}}.items():
            status, raw = self.post(path, {"model": "Two", **body})
            self.assertEqual((status, json.loads(raw)["error"]["message"]), (503, "Two cannot be loaded now: the second One does not answer"), path)
        for name in ("One", "Anaelith"):
            self.assertEqual(json.loads(self.post(CHAT, {"model": name, **PATHS[CHAT]})[1])["model"], "One")
        loaded.stop()
        self.at["HOLD"].write_text("{}")
        self.assertEqual(self.post(CHAT, {"model": "Two", **PATHS[CHAT]})[0], 200)
        self.at["HOLD"].write_text(json.dumps({"Two": "gone"}))               # one that is loaded goes on: its engine says what is wrong
        self.assertEqual(self.post(CHAT, {"model": "Two", **PATHS[CHAT]})[0], 200)

    def test_an_engine_that_waits_for_the_other_half_is_ended(self):
        """The second machine leaves: a start is refused before the engine runs, and one that already waits, silent, is ended without another try."""
        from serve.engine.errors import EngineHeld
        from serve.engine.process import ProcessEngine
        silent = Path(self.at["HOLD"]).with_name("engine.sh")
        silent.write_text("#!/bin/sh\necho run >> \"$0.runs\"\nexec sleep 30\n")
        silent.chmod(0o755)
        runs = lambda: len(Path(f"{silent}.runs").read_text().split()) if Path(f"{silent}.runs").exists() else 0
        engine = ProcessEngine(str(silent), [], lazy=True)
        self.addCleanup(engine.close)
        engine.held = lambda: startup.hold_reason("Two")
        self.at["HOLD"].write_text(json.dumps({"Two": "gone"}))
        with self.assertRaisesRegex(EngineHeld, "^gone$"):
            engine.restart()
        self.assertEqual(runs(), 0)
        self.at["HOLD"].write_text("{}")
        threading.Timer(1.5, lambda: self.at["HOLD"].write_text(json.dumps({"Two": "gone"}))).start()
        at = time.monotonic()
        with self.assertRaisesRegex(EngineHeld, "^gone$"):
            engine.restart()
        self.assertLess(time.monotonic() - at, 8)
        self.assertEqual(runs(), 1)
        self.assertIsNotNone(engine.proc.poll())
        self.assertFalse(engine.starting)

    def test_the_choice_is_kept_beside_what_the_starter_notes(self):
        self.at["PAIR"].write_text(json.dumps({"ready": {"flash": True}, "key": "k"}))
        self.assertEqual(json.loads(self.post("/api/second", {"on": True})[1]), {"status": "on"})
        self.assertEqual(json.loads(self.at["PAIR"].read_text()), {"ready": {"flash": True}, "key": "k", "on": True})
        self.assertEqual(json.loads(self.post("/api/second", {"on": False})[1]), {"status": "off"})
        self.assertEqual(self.at["PAIR"].stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.at["PAIR"].read_text()), {"ready": {"flash": True}, "key": "k", "on": False})
        self.assertEqual(self.post("/api/second", {"network": True})[0], 200)
        self.assertEqual(json.loads(self.at["PAIR"].read_text())["network"], True)
        self.assertEqual(self.post("/api/second", {"network": False})[0], 200)
        for bad in ({}, {"network": "x"}, {"key": "x"}, {"on": 1}, {"on": True, "forget": True}, {"forget": False}):
            self.assertEqual(self.post("/api/second", bad)[0], 400, bad)
        self.assertEqual(self.post("/api/second", {"forget": True})[0], 200)
        self.assertEqual(json.loads(self.at["PAIR"].read_text()), {"ready": {"flash": True}, "on": False, "network": False})
        with mock.patch.dict(os.environ, {"BASALT_PAIR": ""}):
            self.assertEqual(self.post("/api/second", {"on": True})[0], 404)

    def test_an_engine_has_its_own_variables(self):
        self.at["ENGINE_ENV"].write_text(json.dumps({"Two": {"BASALT_NODE_PACK_ID": "x", "BAD": 3}}))
        self.assertEqual(child_env({"model_name": "Two"})["BASALT_NODE_PACK_ID"], "x")
        self.assertNotIn("BAD", child_env({"model_name": "Two"}))
        self.assertNotIn("BASALT_NODE_PACK_ID", child_env({"model_name": "One"}))

    def test_a_split_model_does_not_lower_the_common_card(self):
        row = lambda name, n, **k: {"id": name, "status": {"value": "unloaded"}, "context_length": n, "architecture": {"input_modalities": ["text"]}, **k}
        rows = [row("One", 1000), row("Two", 100), row("Two-Uncensored", 100, parent="Two")]
        self.assertEqual(startup.current_row(rows)["context_length"], 100)
        self.at["SHELF"].write_text(json.dumps({"Two": {"duo": True}}))
        self.assertEqual(startup.current_row(rows)["context_length"], 1000)
        self.assertEqual(startup.current_row(rows[1:])["context_length"], 100)

    def test_what_is_said_of_it(self):
        self.assertEqual(startup.second(), {})
        self.at["SECOND"].write_text(json.dumps({"state": "ok", "ms": .8}))
        self.assertEqual(startup.second()["ms"], .8)
        self.at["SECOND"].write_text("[]")
        self.assertEqual(startup.second(), {})


if __name__ == "__main__":
    unittest.main()
