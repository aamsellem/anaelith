"""The next model's file read while the last one leaves (serve/read_ahead.py). No engine, no pack."""
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import read_ahead as R


@unittest.skipUnless(hasattr(os, "preadv"), "no positioned vector reads here")
class TestReadAhead(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        mock.patch.object(R, "BLOCK", 65536).start()
        mock.patch.object(R, "available_ram_mib", lambda: 1 << 20).start()
        self.addCleanup(mock.patch.stopall)

    def file(self, name, size):
        path = os.path.join(self.folder.name, name)
        with open(path, "wb") as f:
            f.truncate(size)
        return path

    def service(self, path, **status):
        return SimpleNamespace(engine=SimpleNamespace(model_path=path, load_status=status))

    def test_every_file_once_and_to_its_end(self):
        a, b = self.file("a", 1_000_003), self.file("b", 70_000)
        ahead = R.start([self.service(a), self.service(b), self.service(a)])
        ahead.watch.join(10)
        self.assertEqual(ahead.stop(), 1_070_003)

    def test_it_stops_when_the_engine_reads(self):
        svc = self.service(self.file("a", 64 << 20))
        gate = threading.Event()
        whole = os.preadv
        with mock.patch.object(R.os, "preadv", lambda *a: (gate.wait(.02), whole(*a))[1]):
            ahead = R.start([svc])
            svc.engine.load_status = {"percent": 1, "gib": .5}
            ahead.watch.join(10)
        self.assertFalse(ahead.watch.is_alive())
        self.assertLess(ahead.stop(), 64 << 20)

    def test_it_stops_when_ram_runs_out_and_when_told(self):
        slow = os.preadv
        with mock.patch.object(R.os, "preadv", lambda *a: (time.sleep(.01), slow(*a))[1]):
            with mock.patch.object(R, "available_ram_mib", lambda: R.LEAVE_MIB - 1):
                ahead = R.start([self.service(self.file("a", 64 << 20))])
                ahead.watch.join(10)
                self.assertLess(ahead.stop(), 64 << 20)
            ahead = R.start([self.service(self.file("b", 64 << 20))])
            self.assertLess(ahead.stop(), 64 << 20)
            self.assertFalse(any(t.is_alive() for t in ahead.threads))

    def test_only_a_model_for_the_card_alone(self):
        with mock.patch.object(R, "WHOLE", 100_000):
            self.assertIsNone(R.start([self.service(self.file("a", 100_001))]))
            ahead = R.start([self.service(self.file("b", 100_000))])
            ahead.watch.join(10)
            self.assertEqual(ahead.stop(), 100_000)

    def test_nothing_to_read(self):
        self.assertIsNone(R.start([]))
        self.assertIsNone(R.start([self.service("/nowhere/x.basalt")]))
        self.assertIsNone(R.start([SimpleNamespace(engine=SimpleNamespace())]))
        with mock.patch.dict(os.environ, {"BASALT_READ_AHEAD": "0"}):
            self.assertIsNone(R.start([self.service(self.file("a", 10))]))


if __name__ == "__main__":
    unittest.main()
