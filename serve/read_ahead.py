"""The next model's file, read into the system's cache while the last model still leaves the card.

A switch ends or parks one model, then starts the next one's engine, which plans for a second to five before it reads its first
byte: the disk stands still all that time. So it reads at once. The engine's loader takes what the cache holds from there
(pread_cached) and the rest from the disk; this stops as soon as the engine reads, so the two do not ask for the same bytes.
The cache gives way to whatever needs the RAM. Only for a model that goes to the card whole: one that also fills the RAM keeps the
disk and the memory busy itself from its first second on, and starts later with this beside it (measured). BASALT_READ_AHEAD=0 turns
it off."""
from __future__ import annotations

import mmap
import os
import threading
import time

from serve.service_sleep import available_ram_mib

BLOCK = 4 << 20
THREADS = 12                # what fills an NVMe disk with buffered reads
LEAVE_MIB = 8192            # available RAM below which nothing more is read
WHOLE = 24 << 30            # a file of at most this many bytes is a model for the card alone


class ReadAhead:
    """Reads the files of `paths` in order, until they end, `stop()` is called or `busy()` says the engine reads."""

    def __init__(self, paths: list[str], busy=lambda: False):
        self.paths, self.busy = paths, busy
        self.lock = threading.Lock()
        self.ended = threading.Event()
        self.at = (0, 0)                            # (file, offset) of the next block
        self.read = 0
        self.began, self.until = time.monotonic(), None
        self.sizes = [os.path.getsize(p) for p in paths]
        self.files = [os.open(p, os.O_RDONLY) for p in paths]
        self.threads = [threading.Thread(target=self._read, daemon=True, name="read-ahead") for _ in range(THREADS)]
        self.watch = threading.Thread(target=self._watch, daemon=True, name="read-ahead-watch")
        for t in (*self.threads, self.watch):
            t.start()

    def _next(self):
        with self.lock:
            file, offset = self.at
            while file < len(self.files) and offset >= self.sizes[file]:
                file, offset = file + 1, 0
            self.at = (file, offset + BLOCK)
        return (self.files[file], offset) if file < len(self.files) else None

    def _read(self) -> None:
        buf = mmap.mmap(-1, BLOCK)
        try:
            while not self.ended.is_set() and (block := self._next()) is not None:
                n = os.preadv(block[0], [buf], block[1])
                with self.lock:
                    self.read += n
        except OSError:
            self.ended.set()                        # the engine's own read says what is wrong with the file
        finally:
            buf.close()

    def _watch(self) -> None:
        """Ends the reads, and closes the files once no thread holds them."""
        while any(t.is_alive() for t in self.threads):
            free = available_ram_mib()             # the cache counts as available: what it holds of older files gives way first
            if self.busy() or (free is not None and free < LEAVE_MIB):
                self.ended.set()
            self.ended.wait(.05) if not self.ended.is_set() else time.sleep(.01)
        self.until = time.monotonic()
        for fd in self.files:
            os.close(fd)

    def stop(self) -> int:
        """No more reads; the bytes read."""
        self.ended.set()
        self.watch.join(timeout=5)
        return self.read

    def note(self) -> str:
        return f"{self.read / 2**30:.1f} GiB read ahead in {(self.until or time.monotonic()) - self.began:.1f} s"


def start(services) -> ReadAhead | None:
    """For the models about to load from their files; None where there is nothing to read ahead."""
    if os.environ.get("BASALT_READ_AHEAD") == "0" or not hasattr(os, "preadv"):
        return None
    paths = []
    for svc in services:
        path = getattr(svc.engine, "model_path", None)
        if isinstance(path, str) and path not in paths and os.path.isfile(path) and os.path.getsize(path) <= WHOLE:
            paths.append(path)
    if not paths:
        return None

    def busy() -> bool:
        return any((getattr(s.engine, "load_status", None) or {}).get("gib") for s in services)
    try:
        return ReadAhead(paths, busy)
    except OSError:
        return None
