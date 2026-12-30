"""POST /api/model-settings: the home page's settings of one model, written for whoever starts the server (startup.choose_settings)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import handler
from serve.startup import choose_settings


class ModelSettings(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        row = {"context": 262144, "usual": 262144, "max": 1048576, "pictures": True, "usual_pictures": True, "sees": True}
        (self.dir / "shelf.json").write_text(json.dumps({"A": {"set": row}, "Blind": {"set": {**row, "pictures": False, "usual_pictures": False, "sees": False}}, "Half": {"no": ["half", ""]}}))
        env = mock.patch.dict(os.environ, {"BASALT_SHELF": str(self.dir / "shelf.json"), "BASALT_CHOICES": str(self.dir / "choices.json")})
        env.start()
        self.addCleanup(env.stop)

    def kept(self):
        return json.loads((self.dir / "choices.json").read_text())

    def test_kept_and_reset(self):
        self.assertEqual(choose_settings({"model": "A", "context": 65536}), {"model": "A", "context": 65536, "pictures": True})
        choose_settings({"model": "Blind", "context": 32768})
        self.assertEqual(self.kept(), {"A": {"context": 65536, "pictures": True}, "Blind": {"context": 32768, "pictures": False}, "last": "Blind"})
        self.assertEqual(choose_settings({"model": "A", "reset": True})["context"], 262144)
        self.assertEqual(self.kept(), {"Blind": {"context": 32768, "pictures": False}, "last": "A"})
        choose_settings({"model": "Blind", "context": 262144})                      # the usual ones, by hand: nothing to keep
        self.assertEqual(self.kept(), {"last": "Blind"})

    def test_refused(self):
        for bad in ({"context": 2048}, {"context": 2 << 20}, {"context": True}, {"context": "65536"}, {"pictures": 1}, {"kv": "int8"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                choose_settings({"model": "A", **bad})
        with self.assertRaises(ValueError):
            choose_settings({"model": "Blind", "pictures": True})
        for name in ("Half", "Nobody", None, ["A"]):
            self.assertIsNone(choose_settings({"model": name}))
        with mock.patch.dict(os.environ, {"BASALT_CHOICES": ""}):
            self.assertIsNone(choose_settings({"model": "A"}))
        self.assertFalse((self.dir / "choices.json").exists())

    def test_the_route_is_the_pages_own(self):
        self.assertIn("/api/model-settings", handler.OWN_PAGE_ROUTES)
        self.assertIn("/api/model-settings", handler.WEB_PATHS)


if __name__ == "__main__":
    unittest.main()
