"""POST /api/model-settings: the home page's settings of one model, written for whoever starts the server (startup.choose_settings)."""
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import handler
from serve.router import Router
from serve.startup import choose_download, choose_settings

USUAL = {"context": 262144, "pictures": True, "kv": None, "slots": 1, "effort": None, "temperature": None, "cache_mib": 0}
OFFERS = {"kv": ["fp16", "int8"], "effort": ["high", "low", "none"]}


class ModelSettings(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        row = {"now": USUAL, "usual": USUAL, "max": 1048576, "sees": True, "slots": True, "cache": False}
        blind = {**USUAL, "pictures": False}
        self.rows = {"A": {"set": row}, "Blind": {"set": {**row, "now": blind, "usual": blind, "sees": False, "slots": False}}, "Half": {"no": ["half", ""]}}
        self.write()
        env = mock.patch.dict(os.environ, {"BASALT_SHELF": str(self.dir / "shelf.json"), "BASALT_CHOICES": str(self.dir / "choices.json")})
        env.start()
        self.addCleanup(env.stop)

    def write(self):
        (self.dir / "shelf.json").write_text(json.dumps(self.rows))

    def kept(self):
        return json.loads((self.dir / "choices.json").read_text())

    def test_kept_and_reset(self):
        self.assertEqual(choose_settings({"model": "A", "context": 65536, "kv": "int8"}, OFFERS), {"model": "A", **USUAL, "context": 65536, "kv": "int8", "live": False})
        choose_settings({"model": "Blind", "context": 32768})
        self.assertEqual(self.kept(), {"A": {"context": 65536, "kv": "int8"}, "Blind": {"context": 32768}, "last": "Blind"})
        self.assertEqual(choose_settings({"model": "A", "reset": True})["context"], 262144)
        self.assertEqual(self.kept(), {"Blind": {"context": 32768}, "last": "A"})
        choose_settings({"model": "Blind", "context": 262144})                      # the usual ones, by hand: nothing to keep
        self.assertEqual(self.kept(), {"last": "Blind"})

    def test_what_a_request_can_name_needs_no_restart(self):
        self.assertTrue(choose_settings({"model": "A", "effort": "low", "temperature": .3}, OFFERS)["live"])
        self.assertFalse(choose_settings({"model": "A", "effort": "low", "slots": 4}, OFFERS)["live"])
        self.rows["A"]["set"]["now"] = {**USUAL, "context": 65536, "effort": "low"}
        self.write()
        self.assertTrue(choose_settings({"model": "A", "effort": None})["live"])
        self.assertEqual(self.kept()["A"], {"context": 65536})
        self.assertFalse(choose_settings({"model": "A", "reset": True})["live"])

    def test_refused(self):
        for bad in ({"context": 2048}, {"context": 2 << 20}, {"context": True}, {"context": "65536"}, {"pictures": 1}, {"kv": "fp8"}, {"effort": "max"}, {"slots": 0}, {"slots": 99},
                    {"temperature": 3}, {"temperature": True}, {"cache_mib": 4096}, {"spec": 3}, {"context": None}):
            with self.subTest(bad), self.assertRaises(ValueError):
                choose_settings({"model": "A", **bad}, OFFERS)
        for bad in ({"pictures": True}, {"slots": 2}, {"kv": "int8"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                choose_settings({"model": "Blind", **bad})
        for name in ("Half", "Nobody", None, ["A"]):
            self.assertIsNone(choose_settings({"model": name}))
        with mock.patch.dict(os.environ, {"BASALT_CHOICES": ""}):
            self.assertIsNone(choose_settings({"model": "A"}))
        self.assertFalse((self.dir / "choices.json").exists())

    def test_a_download_asked_for_and_stopped(self):
        self.rows.update(Away={"offer": {"gib": 18, "asked": False}}, Other={"offer": {"gib": 55}}, Big={"offer": {"gib": 900, "short": 12}})
        self.write()
        kept = lambda: json.loads((self.dir / "gets.json").read_text())
        with mock.patch.dict(os.environ, {"BASALT_GETS": str(self.dir / "gets.json")}):
            self.assertEqual(choose_download({"model": "Other"}), {"model": "Other", "status": "asked"})
            choose_download({"model": "Away"})
            self.assertEqual(list(kept()), ["Other", "Away"], "in the order asked")
            self.assertEqual(choose_download({"model": "Other", "stop": True})["status"], "stopped")
            self.assertEqual(kept(), {"Away": True})
            for name in ("A", "Nobody", None, ["A"]):
                self.assertIsNone(choose_download({"model": name}))
            for bad in ({"model": "Big"}, {"model": "Away", "stop": 1}, {"model": "Away", "repo": "x/y"}):
                with self.subTest(bad), self.assertRaises(ValueError):
                    choose_download(bad)
        self.assertIsNone(choose_download({"model": "Away"}), "nobody to download it")

    def test_the_defaults_change_on_the_running_model(self):
        svc = types.SimpleNamespace(sampling_defaults={"temperature": .5, "top_p": .9}, own_temperature=1.0, reasoning_effort=None)
        other = types.SimpleNamespace(sampling_defaults={"temperature": .5}, own_temperature=1.0, reasoning_effort=None)
        router = types.SimpleNamespace(services=[svc, other], adapted=[])
        Router.request_defaults(router, svc, "low", .3)
        self.assertEqual((svc.reasoning_effort, svc.sampling_defaults), ("low", {"temperature": .3, "top_p": .9}))
        Router.request_defaults(router, svc, None, None)                            # the model file's own, not the one the start was given
        self.assertEqual((svc.reasoning_effort, svc.sampling_defaults["temperature"], other.sampling_defaults["temperature"]), (None, 1.0, .5))

    def test_the_route_is_the_pages_own(self):
        self.assertIn("/api/model-settings", handler.OWN_PAGE_ROUTES)
        self.assertIn("/api/model-settings", handler.WEB_PATHS)
        self.assertIn("/api/model-download", handler.OWN_PAGE_ROUTES)
        self.assertIn("/api/model-download", handler.WEB_PATHS)


if __name__ == "__main__":
    unittest.main()
