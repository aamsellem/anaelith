"""The start-up registration of the configured models: the server listens first, and each model's engine-based checks
run in the background, so the page and /v1/models are up at once.

A slot is one configured model: `starting` until its checks finish, then `ready` (its Service is on the router) or
`failed` (the reason is kept). A request for a model that is not registered yet waits for its slot, bounded."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

from serve.engine.image_source import ImageSources
from serve.security import LOOPBACK_NAMES

REGISTER_WAIT_S = 60.0      # how long a request waits for its model's registration before a 503
RETRY_AFTER_S = 5           # the Retry-After of that 503
STARTING, READY, FAILED = "starting", "ready", "failed"


def coming_reason(name) -> str | None:
    """Why the model `name` is not served yet, from the JSON file {name: reason} that BASALT_COMING points at: whoever starts
    the server writes there the models it still downloads and will add. None without the file or the name."""
    return coming_models().get(name) if isinstance(name, str) else None


def coming_models() -> dict[str, str]:
    """All of that file, for the page's list; {} without it or when it is not such an object."""
    path = os.environ.get("BASALT_COMING")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return {name: reason for name, reason in json.load(f).items() if isinstance(reason, str)}
    except (OSError, ValueError, AttributeError):
        return {}


def shelf() -> dict[str, dict]:
    """What the starter of the server says of the packs on the disk, for the page: {name: {"gib": loaded, "ssd_gib": what stays on the SSD for want of
    memory, "found": it is not one of the app's own, "no": [reason, figure] when it cannot run here}}, from the JSON file BASALT_SHELF points at. A model
    that is not on the disk has "offer" there: what the page says of it beside its download button (choose_download)."""
    path = os.environ.get("BASALT_SHELF")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return {name: row for name, row in json.load(f).items() if isinstance(row, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def _object_of(variable: str) -> dict:
    """The JSON object in the file an environment variable names; {} without the variable, the file or an object in it."""
    path = os.environ.get(variable)
    try:
        with open(path, encoding="utf-8") as f:
            out = json.load(f)
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def second() -> dict:
    """The second machine of a model split over two, for the page: {"address", "state", "paired", "ms", "packs", "engine", "gpu", "ram", "disk"}, as the
    starter of the server hears of it and writes it to the file BASALT_SECOND names."""
    return _object_of("BASALT_SECOND")


def hold_reason(name) -> str | None:
    """Why the model `name` cannot be loaded now although it is served, from {name: reason} in the file BASALT_HOLD names: its other half is on a machine
    that does not answer. Asked before the model on the card leaves."""
    why = _object_of("BASALT_HOLD").get(name) if isinstance(name, str) else None
    return why if isinstance(why, str) else None


def engine_extra(name) -> dict[str, str]:
    """Environment variables for that model's engine alone, from {name: {variable: value}} in the file BASALT_ENGINE_ENV names."""
    own = _object_of("BASALT_ENGINE_ENV").get(name) if isinstance(name, str) else None
    return {k: v for k, v in own.items() if isinstance(v, str)} if isinstance(own, dict) else {}


def choose_second(req: dict) -> dict | None:
    """The page's choices for a second machine: {"on": true or false}, whether models split over two are used at all; {"code": "ABCD-EFGH"}, the pairing
    code the other one's page shows; {"forget": true}. Kept in the JSON file BASALT_PAIR names, for the starter of the server. None without it."""
    path = os.environ.get("BASALT_PAIR")
    if not path:
        return None
    if extra := set(req) - {"code", "forget", "on"}:
        raise ValueError(f"{sorted(extra)[0]}: not known here; on, code and forget are")
    code, on = None, req.get("on")
    if "on" in req:
        if type(on) is not bool or len(req) > 1:
            raise ValueError("on: true or false, alone")
    elif req.get("forget") is not True:
        code = "".join(c for c in str(req.get("code") or "").upper() if c.isalnum())
        if len(code) != 8 or not code.isascii():
            raise ValueError("code: the eight letters and figures the second machine's page shows")
    with CHOICES_LOCK:
        kept = _object_of("BASALT_PAIR")
        if "on" in req:
            kept["on"] = on
        else:
            kept.pop("code", None)
            if code:
                kept["code"] = code
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(kept, f)
        os.chmod(path + ".tmp", 0o600)
        os.replace(path + ".tmp", path)
    return {"status": ("on" if on else "off") if "on" in req else "paired" if code else "forgotten"}


LIVE_SETTINGS = ("effort", "temperature")      # what a request that names none gets: changed without a restart


def _setting(key: str, value, known: dict, offers: dict):
    """One of the page's settings as it is kept, or ValueError with what it can be."""
    if value is None and known["usual"].get(key) is None:       # the model's own
        return None
    if key == "context":
        if type(value) is not int or not 4096 <= value <= known["max"]:
            raise ValueError(f"context: a whole number from 4096 to {known['max']}")
    elif key == "pictures":
        if type(value) is not bool:
            raise ValueError("pictures: true or false")
        if value and not known["sees"]:
            raise ValueError("pictures: this model reads none")
    elif key == "slots":
        if type(value) is not int or not 1 <= value <= (16 if known["slots"] else 1):
            raise ValueError(f"slots: a whole number from 1 to {16 if known['slots'] else 1}")
    elif key == "cache_mib":
        if not known["cache"] or type(value) is not int or not 0 <= value <= 32768:
            raise ValueError("cache_mib: a whole number from 0 to 32768" if known["cache"] else "cache_mib: not a setting of this model")
    elif key == "temperature":
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError("temperature: a number from 0 to 2, or null for the model's own")
    elif value not in (offers.get(key) or ()):
        raise ValueError(f"{key}: one of {', '.join(offers.get(key) or ['nothing: not a setting of this model'])}")
    return value


def choose_settings(req: dict, offers: dict | None = None) -> dict | None:
    """The home page's settings of one model, kept in the JSON file BASALT_CHOICES names for the starter of the server, which starts it again with them:
    {"model": NAME, "context": TOKENS, "pictures": BOOL, "kv": FORMAT, "slots": N, "effort": LEVEL, "temperature": T, "cache_mib": MIB}, each as it is when
    left out, or {"model": NAME, "reset": true} for the app's own. `offers`: the "kv" formats and "effort" levels the model takes. The answer has "live": true
    when only what a request can name changed, so nothing has to start again. None without the file or such a model."""
    path, name = os.environ.get("BASALT_CHOICES"), req.get("model")
    known = shelf().get(name, {}).get("set") if isinstance(name, str) else None
    if not path or not known:
        return None
    now, usual = known["now"], known["usual"]
    if extra := set(req) - {"model", "reset", *usual}:
        raise ValueError(f"{sorted(extra)[0]}: not a setting; {', '.join(usual)} and reset are")
    asked = dict(usual) if req.get("reset") else {k: _setting(k, req[k], known, offers or {}) if k in req else now.get(k) for k in usual}
    with CHOICES_LOCK:
        try:
            with open(path, encoding="utf-8") as f:
                kept = json.load(f)
        except (OSError, ValueError):
            kept = {}
        kept.pop(name, None)
        if own := {k: v for k, v in asked.items() if v != usual[k]}:
            kept[name] = own
        kept["last"] = name
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(kept, f)
        os.replace(path + ".tmp", path)
    return {"model": name, **asked, "live": all(asked[k] == now.get(k) for k in usual if k not in LIVE_SETTINGS)}


CHOICES_LOCK = threading.Lock()


def choose_download(req: dict) -> dict | None:
    """The home page's choice of a model to download, {"model": NAME}, or to stop downloading, {"model": NAME, "stop": true}: kept in the JSON file
    BASALT_GETS names, {NAME: true}, in the order asked, for the starter of the server, which downloads. None without the file or an offer of that name."""
    path, name = os.environ.get("BASALT_GETS"), req.get("model")
    offer = shelf().get(name, {}).get("offer") if isinstance(name, str) else None
    if not path or not offer:
        return None
    if extra := set(req) - {"model", "stop"}:
        raise ValueError(f"{sorted(extra)[0]}: not known here; model and stop are")
    if type(stop := req.get("stop", False)) is not bool:
        raise ValueError("stop: true or false")
    if not stop and offer.get("short"):
        raise ValueError(f"not enough disk: {offer['short']} GiB more are needed")
    with CHOICES_LOCK:
        try:
            with open(path, encoding="utf-8") as f:
                kept = json.load(f)
            kept = kept if isinstance(kept, dict) else {}
        except (OSError, ValueError):
            kept = {}
        if stop:
            kept.pop(name, None)
        else:
            kept[name] = True
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(kept, f)
        os.replace(path + ".tmp", path)
    return {"model": name, "status": "stopped" if stop else "asked"}


def current_name() -> str | None:
    """The extra name BASALT_CURRENT_NAME gives to the model on the card, whichever it is: a request under it never switches models."""
    return os.environ.get("BASALT_CURRENT_NAME") or None


def current_row(rows: list[dict]) -> dict | None:
    """That name's row for /v1/models: what every model listed can do, so that it stays true after a switch. None without the name or a model."""
    name = current_name()
    packs = shelf()
    rows = [r for r in rows if not packs.get(r["id"], {}).get("duo") and not packs.get(r.get("parent"), {}).get("duo")] or rows      # one that needs a second machine does not lower it
    if not name or not rows:
        return None
    inputs = [r.get("architecture", {}).get("input_modalities") or ["text"] for r in rows]
    contexts = [r["context_length"] for r in rows if r.get("context_length")]
    return {"id": name, "object": "model", "created": rows[0].get("created", 0), "owned_by": rows[0].get("owned_by", "basalt"),
            "architecture": {"input_modalities": [m for m in inputs[0] if all(m in i for i in inputs)], "output_modalities": ["text"]},
            **({"context_length": min(contexts)} if contexts else {})}


def card_once(rows: list[dict]) -> dict | None:
    """That name's model card for Olares Router, given out once, and once more when it says something else (a longer context, pictures):
    BASALT_CARD_ONCE names the file that keeps the last one. A Router that reads the models from /v1/models takes no capability from there,
    and one that is always given a card lists that model alone; after one card it keeps what the card said."""
    if any(r.get("status", {}).get("value") == STARTING for r in rows):
        return None                              # still being checked: its row says nothing of pictures yet, and each card costs the other names
    path, row = os.environ.get("BASALT_CARD_ONCE"), current_row([r for r in rows if "architecture" in r])      # without: refused at the start
    if not path or row is None or "context_length" not in row:
        return None
    keys = ["function_calling", "parallel_function_calling", "tool_choice", "reasoning", "reasoning_effort"] + (["vision"] if "image" in row["architecture"]["input_modalities"] else [])
    card = {"name": row["id"], "mode": "chat", "supports": {f"supports_{k}": True for k in keys}, "context_size": row["context_length"]}
    said = json.dumps(card, sort_keys=True) + "\n"
    with CHOICES_LOCK:
        try:
            with open(path, encoding="utf-8") as f:
                if f.read() == said:
                    return None
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            return None
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                f.write(said)
            os.replace(path + ".tmp", path)
        except OSError:                          # nowhere to remember it: it would be given at every request
            return None
    return card


class Shared:
    """What the router and the handler need before any model exists: the settings every model shares, from the parsed
    command line and config file (a Service holds the same names when the router has no registration to wait for)."""

    def __init__(self, logs):
        self.logs = logs
        self.api_key = ""
        self.image_sources = ImageSources()
        self.cors_origins: list[str] = []
        self.session_headers: tuple[str, ...] = ()
        self.metrics_default = "json"           # --metrics-default: what GET /metrics without a type returns
        self.max_payload = 256 << 20
        self.trusted_origins: list[str] = []
        self.allowed_hosts: list[str] = []
        self.health_loading_503 = False               # --health-loading 503: /health answers 503 while a model loads
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.telemetry = None
        self.settings_view: dict = {}                 # the --config file and command line, secrets dropped, for /api/salty/config
        self.config_editor = None                     # the changes the console's Salty may propose to it (config_edit)
        self.config_text = None                       # the same file as text, for the console's config editor (config_text)
        self.build: dict | None = None                # the engine binary's {"version", "commit"} (--version); None: unknown


@dataclass
class Slot:
    model: str | None                           # the configured alias, else unknown until the pack is read
    file: str                                   # the model file's name, a request route too
    state: str = STARTING
    error: str | None = None
    svc: object | None = None
    names: list[str] = field(default_factory=list)
    max_context: int = 0
    adapted: list[str] = field(default_factory=list)    # the names of the adapter entries on this model
    views: list = field(default_factory=list)           # their services (serve/adapted.py), once this one is ready

    @property
    def name(self) -> str:
        """The id /v1/models lists. A file standing in for an unknown id is still only a file route."""
        return self.model or self.file


class Registry:
    def __init__(self, entries: list[tuple]):
        """`entries`: (alias or None, model file name[, configured max_context[, names of its adapter entries]]) of each configured
        model, in order."""
        self.slots = [Slot(e[0] or None, e[1], max_context=int(e[2]) if len(e) > 2 else 0, adapted=list(e[3]) if len(e) > 3 else [])
                      for e in entries]
        self.by_id: dict[str, Slot] = {}
        for slot in self.slots:
            for name in (slot.model, *slot.adapted):
                if name:
                    self.by_id.setdefault(name, slot)
        self.cv = threading.Condition()
        self.done = False                       # every slot has left `starting`
        self.fatal: str | None = None           # a failure of the whole start, not of one model: the server ends

    def check_name(self, index: int, model: str) -> None:
        """An id read from a pack must not claim another entry's configured alias."""
        slot = self.slots[index]
        if not slot.model and model in self.by_id:
            raise ValueError(f"{slot.file}: {model!r} names two entries: give this model its own alias")

    def listed(self) -> list[Slot]:
        """A placeholder filename is not a second row for an id already in the list."""
        with self.cv:
            return [s for s in self.slots if s.model or s.file not in self.by_id]

    def slot_for(self, name, *, ready_files=False) -> Slot | None:
        """An id always wins. A non-waiting lookup can use the first ready profile of a shared file."""
        if not isinstance(name, str):
            return None
        with self.cv:
            if name in self.by_id:
                return self.by_id[name]
            return next((s for s in self.slots if (not ready_files or s.state == READY)
                         and (name == s.file or name in s.names)), None)

    def service_for(self, name: str):
        slot = self.slot_for(name, ready_files=True)
        if slot is None or slot.state != READY:
            return None
        for view in slot.views:
            if view.model == name:
                return view
        return slot.svc

    def ready(self, index: int, svc, views=()) -> None:
        with self.cv:
            slot = self.slots[index]
            slot.views = list(views)
            slot.svc, slot.names, slot.model = svc, svc.served_names(), svc.model
            self.by_id.setdefault(svc.model, slot)
            slot.state = READY
            self.cv.notify_all()

    def failed(self, index: int, why: str) -> None:
        with self.cv:
            slot = self.slots[index]
            slot.error = why
            slot.state = FAILED                  # publish the reason before readers see a failed row
            self.cv.notify_all()

    def finish(self) -> None:
        with self.cv:
            self.done = True
            self.cv.notify_all()

    def abort(self, why: str) -> None:
        with self.cv:
            self.fatal = why
            self.done = True
            self.cv.notify_all()

    def wait(self, name, timeout: float = REGISTER_WAIT_S) -> tuple[str, Slot | None]:
        """Wait for the slot that answers to `name` to leave `starting`; a name no slot has yet, or none, waits for them
        all (the real name of a model without an alias is known only once its file is read). (outcome, slot): `ready`,
        `failed` or `starting` (the wait ran out); `unknown` for a name that no slot has once all are done."""
        end = time.monotonic() + timeout
        with self.cv:
            while True:
                slot = self.slot_for(name)
                if slot is not None and slot.state != STARTING:
                    return slot.state, slot
                if self.done:
                    return ("unknown", None) if slot is None else (slot.state, slot)
                left = end - time.monotonic()
                if left <= 0:
                    return STARTING, slot
                self.cv.wait(left)

    def status(self) -> dict:
        """Where the registration stands, for /v1/status and the page."""
        with self.cv:
            checked = sum(s.state != STARTING for s in self.slots)
            return {"state": "ready" if self.done else "starting", "total": len(self.slots), "checked": checked,
                    "failed": [{"model": s.name, "error": s.error} for s in self.slots if s.state == FAILED]}

    def placeholder(self, slot: Slot, created: float) -> dict:
        """A model row of /v1/models for a slot with no Service: straight from the config, with its state. The
        model's own facts (its effort tiers, read from its file) wait for its registration."""
        status = {"value": FAILED, "error": slot.error} if slot.state == FAILED else {"value": STARTING}
        row = {"id": slot.name, "object": "model", "created": int(created), "owned_by": "basalt",
               "status": status, "meta": {"n_ctx": slot.max_context}}
        if slot.max_context:
            row["context_length"] = slot.max_context
        return row

    def adapted_rows(self, slot: Slot, created: float) -> list[dict]:
        """placeholder() for the adapter entries on that model."""
        return [{**self.placeholder(slot, created), "id": name, "parent": slot.name} for name in slot.adapted]
