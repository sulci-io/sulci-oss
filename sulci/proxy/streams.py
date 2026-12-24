# SPDX-License-Identifier: Apache-2.0
"""Streams, both ways: ``StreamReader`` learns an answer from one, ``openai_stream`` / ``anthropic_stream`` serve one.

oss-0105 (1.16.0, M3 step A): read a provider's streamed answer beside the bytes sulci-proxy forwards.

The proxy forwards every chunk to the caller as it arrives, unchanged. A ``StreamReader`` is fed the same chunks and
assembles what a non-streamed reply would have said: the text, how it ended, whether it called a tool, and the usage the
provider reported. When the stream ended cleanly, ``payload()`` returns that as the provider's non-streamed JSON shape, so
the proxy decides whether to store it with exactly the checks a non-streamed answer gets (finish, refusal, identifiers,
personal details, follow-ups). It never changes, delays or buffers what the caller receives.

The event shapes come from real recordings (2026-12-18: OpenAI gpt-4o-mini, Anthropic claude-haiku-4-5, Gemini's
OpenAI-compatible endpoint), kept in ``tests/fixtures/streams/``:

- **OpenAI-compatible:** ``data: {chat.completion.chunk}`` events, ``choices[i].delta.content`` pieces, the last
  ``finish_reason``, a usage chunk with ``choices: []`` when ``stream_options.include_usage`` was asked for, unknown
  keys (``obfuscation``, ``service_tier``) ignored, then ``data: [DONE]``.
- **Anthropic:** ``message_start`` … ``content_block_delta`` (``text_delta``) … ``message_delta`` (``stop_reason``) …
  ``message_stop``; ``ping`` ignored.

oss-0107 (1.17.0, M3 step B): a cached answer as the stream the caller asked for. ``openai_stream`` and
``anthropic_stream`` yield the events the recordings show, in their order, with the text in pieces of at most
``PIECE_CHARS`` characters cut before a space. Every count is zero, because no tokens were used upstream. What a
provider says about its own service is not copied, because no provider served this: ``system_fingerprint``,
``service_tier``, ``obfuscation`` (OpenAI), ``service_tier``, ``inference_geo``, ``speed`` and ``ping`` (Anthropic).
"""
import json
import time
import uuid
from typing import Iterator, Optional

#: The most text one stream is assembled to (design D5). Beyond it the stream still reaches the caller whole, but is
#: not stored: ``stream_too_long``.
STREAM_TEXT_CAP = 64 * 1024


class StreamReader:
    """Fed the forwarded bytes in order; says at the end what the answer was, or why it can't be stored."""

    def __init__(self, api: str, cap: int = STREAM_TEXT_CAP):
        self.api = "anthropic" if api == "anthropic" else "openai"
        self.cap = cap
        self._buf = b""
        self._parts: dict = {}          # choice index -> list of text pieces
        self._size = 0
        self.finish: dict = {}          # choice index -> finish_reason (OpenAI) / stop_reason (Anthropic, index 0)
        self.done = False               # the provider's end marker arrived
        self.tools = False              # a tool call appeared
        self.unreadable = False         # an event that isn't JSON, or an error event
        self.too_long = False
        self.usage: Optional[dict] = None

    # ── feeding ──────────────────────────────────────────────────────────────────────────────────────────────────────
    def feed(self, chunk: bytes) -> None:
        if not chunk or self.unreadable:
            return
        self._buf = (self._buf + chunk).replace(b"\r\n", b"\n")
        while b"\n\n" in self._buf:
            event, self._buf = self._buf.split(b"\n\n", 1)
            self._event(event)

    def _event(self, raw: bytes) -> None:
        name, data = None, []
        for line in raw.decode("utf-8", "replace").split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:][1:] if line[5:].startswith(" ") else line[5:])
        if not data:
            return                      # a comment or a bare event line
        text = "\n".join(data)
        if self.api == "openai" and text.strip() == "[DONE]":
            self.done = True
            return
        try:
            obj = json.loads(text)
        except ValueError:
            self.unreadable = True
            return
        if not isinstance(obj, dict):
            self.unreadable = True
            return
        (self._anthropic if self.api == "anthropic" else self._openai)(obj, name)

    def _add(self, index: int, piece) -> None:
        if not isinstance(piece, str) or not piece or self.too_long:
            return
        self._size += len(piece)
        if self._size > self.cap:
            self.too_long = True
            return
        self._parts.setdefault(index, []).append(piece)

    def _openai(self, obj: dict, _name) -> None:
        if obj.get("error"):
            self.unreadable = True
            return
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            index = choice.get("index", 0) if isinstance(choice.get("index", 0), int) else 0
            self._parts.setdefault(index, [])
            delta = choice.get("delta") or {}
            if isinstance(delta, dict):
                self._add(index, delta.get("content"))
                if delta.get("tool_calls") or delta.get("function_call"):
                    self.tools = True
            if choice.get("finish_reason") is not None:
                self.finish[index] = choice["finish_reason"]
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]

    def _anthropic(self, obj: dict, name) -> None:
        kind = obj.get("type") or name
        if kind == "error":
            self.unreadable = True
        elif kind == "message_start":
            usage = (obj.get("message") or {}).get("usage")
            if isinstance(usage, dict):
                self.usage = dict(usage)
            self._parts.setdefault(0, [])
        elif kind == "content_block_start":
            block = obj.get("content_block") or {}
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self.tools = True
        elif kind == "content_block_delta":
            delta = obj.get("delta") or {}
            if isinstance(delta, dict):
                if delta.get("type") == "text_delta":
                    self._add(0, delta.get("text"))
                elif delta.get("type") == "input_json_delta":
                    self.tools = True
        elif kind == "message_delta":
            delta = obj.get("delta") or {}
            if isinstance(delta, dict) and "stop_reason" in delta:
                self.finish[0] = delta.get("stop_reason")
            if isinstance(obj.get("usage"), dict):
                self.usage = {**(self.usage or {}), **obj["usage"]}
        elif kind == "message_stop":
            self.done = True

    # ── the result ───────────────────────────────────────────────────────────────────────────────────────────────────
    def text(self) -> str:
        return "".join(self._parts.get(0, []))

    def why_not(self) -> Optional[str]:
        """Why this stream's answer can't be stored, before the store rules run; None when it can go to them. The
        provider's end marker is what makes an answer whole, not how the connection ended (oss-0109)."""
        if self.unreadable:
            return "stream_unreadable"
        if self.too_long:
            return "stream_too_long"
        if not self.done:
            return "stream_incomplete"
        return None

    def payload(self) -> dict:
        """The answer as the provider's non-streamed JSON, for the proxy's usual store checks."""
        if self.api == "anthropic":
            content = [{"type": "text", "text": self.text()}]
            if self.tools:
                content.append({"type": "tool_use"})
            out = {"type": "message", "role": "assistant", "content": content, "stop_reason": self.finish.get(0)}
        else:
            indexes = sorted(set(self._parts) | set(self.finish)) or [0]
            choices = []
            for i in indexes:
                message = {"role": "assistant", "content": "".join(self._parts.get(i, []))}
                if self.tools:
                    message["tool_calls"] = [{}]
                choices.append({"index": i, "message": message, "finish_reason": self.finish.get(i)})
            out = {"object": "chat.completion", "choices": choices}
        if self.usage is not None:
            out["usage"] = self.usage
        return out


# ── oss-0107: a cached answer, as a stream ──────────────────────────────────────────────────────────────────────────

#: The most characters one content event carries (design D4).
PIECE_CHARS = 40


def pieces(text: str, size: int = PIECE_CHARS) -> Iterator[str]:
    """TEXT in pieces of at most SIZE characters, cut before whitespace (so a piece starts with its space, as the
    providers' do); a longer run without any, such as a URL or Chinese text, is cut at SIZE. Joined, they are TEXT."""
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            end = next((i for i in range(end, start, -1) if text[i].isspace()), end)
        yield text[start:end]
        start = end


def _event(obj: dict, name: Optional[str] = None) -> bytes:
    # json.dumps escapes everything outside ASCII, so an answer holding U+2028 or U+0085 can't be split by a client
    # that reads lines with str.splitlines(), and a lone surrogate can't break the encoding.
    line = f"data: {json.dumps(obj, separators=(',', ':'))}\n\n"
    return (f"event: {name}\n{line}" if name else line).encode("ascii")


def openai_stream(text: str, model: str, include_usage: bool = False) -> Iterator[bytes]:
    """``chat.completion.chunk`` events: the role, the text, the ``stop``, the usage if asked for, ``[DONE]``."""
    head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": model}

    def chunk(delta: dict, finish: Optional[str] = None) -> bytes:
        out = {**head, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
        if include_usage:
            out["usage"] = None         # as OpenAI: null on every chunk but the last
        return _event(out)

    yield chunk({"role": "assistant", "content": "", "refusal": None})
    for piece in pieces(text):
        yield chunk({"content": piece})
    yield chunk({}, "stop")
    if include_usage:
        yield _event({**head, "choices": [], "usage": {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0,
                                          "rejected_prediction_tokens": 0}}})
    yield b"data: [DONE]\n\n"


def anthropic_stream(text: str, model: str) -> Iterator[bytes]:
    """Anthropic's events, ``message_start`` to ``message_stop``, ending with ``end_turn``."""
    def event(kind: str, **fields) -> bytes:
        return _event({"type": kind, **fields}, kind)

    counts = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    yield event("message_start", message={
        "model": model, "id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant", "content": [],
        "container": None, "stop_reason": None, "stop_sequence": None, "stop_details": None,
        "usage": {**counts, "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                  "output_tokens": 0},
        "diagnostics": None})
    yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    for piece in pieces(text):
        yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": piece})
    yield event("content_block_stop", index=0)
    yield event("message_delta",
                delta={"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None, "container": None},
                usage={**counts, "output_tokens": 0})
    yield event("message_stop")
