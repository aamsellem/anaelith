"""The Ergo dialect: the release's Jinja chat template, its control tokens for reasoning and calls.

Every turn is `Label<ctrl0>...<ctrl100>` (System, User, Assistant, CodeExecutor), turns joined by a newline. An
assistant turn is

    Assistant<ctrl0><ctrl1>REASONING<ctrl2>ANSWER<ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>...<ctrl100>

with the reasoning block always written (empty without reasoning) and one JSON object per call. The generation prompt
ends with `<ctrl1>`, and with `<ctrl2>` too when thinking is off. The template has a thinking switch and no levels; tool
results come back as CodeExecutor turns, the n-th answering the n-th call.
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

TURN = "<ctrl0>"
THINK, THINK_END = "<ctrl1>", "<ctrl2>"
CALL, CALL_END = "<ctrl3>", "<ctrl4>"
END_TURN = "<ctrl100>"
EOS = "<eos>"
HOLD = (THINK, THINK_END, CALL, CALL_END, END_TURN, EOS)


class ErgoParser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call"; text is held back while it
    may still be the start of a marker. A call is read once its closing marker arrives: its JSON object is the name and
    the arguments. A call whose text is not that object is dropped."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.calls = bool(tools)
        self.fresh = True               # the thinking's own opening may still arrive (the prompt usually wrote it)

    def _emit(self, out: list, kind: str, tags: tuple[str, ...]) -> None:
        keep = frontend.hold_back(self.buf, tags)
        if len(self.buf) > keep:
            out.append(Event(kind, self.buf[:len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]

    def _reasoning(self, out: list) -> bool:
        if self.fresh:
            if self.buf.startswith(THINK):
                self.buf = self.buf[len(THINK):]
            elif THINK.startswith(self.buf):
                return False
            self.fresh = False
        end = self.buf.find(THINK_END)
        if end >= 0:
            if end:
                out.append(Event("reasoning", self.buf[:end]))
            self.buf, self.state = self.buf[end + len(THINK_END):], "content"
            return True
        self._emit(out, "reasoning", (THINK_END,))
        return False

    def _content(self, out: list) -> bool:
        if self.fresh and self.buf.startswith(THINK):   # thinking off, yet the model opens an empty block
            self.buf, self.state, self.fresh = self.buf[len(THINK):], "reasoning", False
            return True
        if self.fresh and THINK.startswith(self.buf):
            return False
        self.fresh = False
        if not self.calls:
            self._emit(out, "content", ())
            return False
        at = self.buf.find(CALL)
        if at < 0:
            self._emit(out, "content", (CALL,))
            return False
        if at:
            out.append(Event("content", self.buf[:at]))
        self.buf, self.state = self.buf[at + len(CALL):], "call"
        return True

    def _call(self, out: list) -> bool:
        end = self.buf.find(CALL_END)
        if end < 0:
            return False
        body, self.buf, self.state = self.buf[:end], self.buf[end + len(CALL_END):], "content"
        try:
            obj = json.loads(body)
        except ValueError:
            return True
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
            return True
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return True
        if not isinstance(args, dict):
            return True
        call = ToolCall(name=obj["name"], arguments={})
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(args, ensure_ascii=False, separators=(",", ":")), call=call))
        out.append(Event("tool_call", call=ToolCall(name=call.name, arguments=args, id=call.id)))
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            more = (self._reasoning if self.state == "reasoning" else
                    self._content if self.state == "content" else self._call)(out)
            if not more:
                return out

    def finish(self) -> list[Event]:
        """End of generation: what is held is text; a call cut off before its end is dropped."""
        out: list[Event] = []
        if self.state != "call" and self.buf:
            out.append(Event("reasoning" if self.state == "reasoning" else "content", self.buf))
        self.buf = ""
        return out


class _Renderer:
    """The model's template, with each tool as the OpenAI wrapper it reads (the server hands it the bare function)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        wrapped = [{"type": "function", "function": t} for t in tools] if tools else tools
        return self.inner.render(messages, tools=wrapped, add_generation_prompt=add_generation_prompt, **kwargs)


class Ergo(Dialect):
    name = "ergo"
    stop_texts = (END_TURN, EOS)
    reasoning_close = THINK_END
    call_newlines = 0                   # a call follows the answer directly
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        """Every level thinks; `none` is the thinking switch's."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs):
        """The template's thinking switch, on unless the request turned it off; it has no levels."""
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)
        out.pop("reasoning_effort", None)
        out.setdefault("enable_thinking", True)
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return ErgoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + ('{"name":' + json.dumps(name) + ',"arguments":' if name else "")
