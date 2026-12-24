# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy_streams.py — oss-0105 (1.16.0, M3 step A): sulci-proxy learns from streamed answers.

A cacheable streamed request is looked up, forwarded as it arrives (unchanged, unbuffered), and read beside the bytes;
when the stream ends cleanly its answer is stored with the checks a non-streamed answer gets, so the same question is
then a hit. Answering a stream from the cache (step B, 1.17.0) is tests/test_proxy_stream_hits.py.

The streams are real ones, recorded from OpenAI, Anthropic and Gemini (tests/fixtures/streams/README.md).
"""
from __future__ import annotations

import gzip
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from sulci import Cache
from sulci import chat_rules

# Before any sulci.proxy import: the package needs FastAPI, which the Python 3.9 release gate does not install.
pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sulci.proxy.app import build_app  # noqa: E402
from sulci.proxy.streams import STREAM_TEXT_CAP, StreamReader  # noqa: E402

STREAMS = Path(__file__).parent / "fixtures" / "streams"
QUESTION = "In two short sentences, what is a semantic cache?"


def _sse(name: str) -> bytes:
    return (STREAMS / f"{name}.sse").read_bytes()


def _api(name: str) -> str:
    return "anthropic" if name.startswith("anthropic") else "openai"


def _read(name: str, size: int = 0) -> StreamReader:
    data, r = _sse(name), StreamReader(_api(name))
    step = size or len(data)
    for i in range(0, len(data), step):
        r.feed(data[i:i + step])
    return r


# ── the reader, on the recordings ───────────────────────────────────────────────────────────────────────────────────

#: name -> the store decision the answer gets from chat_rules (None: it may be stored)
EXPECTED = {
    "openai-plain": None, "openai-usage": None, "gemini-plain": None, "anthropic-plain": None,
    "openai-cut": "finish_length", "gemini-cut": "finish_length", "anthropic-cut": "finish_length",
    "openai-tool": "finish_tool_calls",
}


def test_every_recording_has_an_expectation():
    assert sorted(p.stem for p in STREAMS.glob("*.sse")) == sorted(EXPECTED)


def test_the_recordings_are_byte_exact_on_every_checkout():
    """tests/fixtures/streams/.gitattributes keeps them -text: a Windows checkout must not turn "\\n\\n" into
    "\\r\\n\\r\\n" (CI, 2026-12-18)."""
    for path in STREAMS.glob("*.sse"):
        assert b"\r" not in path.read_bytes(), path.name


@pytest.mark.parametrize("name", sorted(EXPECTED))
@pytest.mark.parametrize("size", [0, 7, 1])
def test_the_reader_reads_each_recording_whole_or_in_pieces(name, size):
    r = _read(name, size)
    assert r.why_not() is None                        # ended with the provider's end marker, readable
    blocks = chat_rules.finish_blocks(chat_rules.finish_of(r.payload(), _api(name)))
    assert blocks == EXPECTED[name]
    assert r.tools == (name == "openai-tool")
    if name in ("openai-plain", "openai-usage", "gemini-plain", "anthropic-plain"):
        assert "semantic cache" in r.text().lower() and len(r.text()) > 100


def test_the_usage_chunk_with_no_choices_is_read_and_adds_no_text():
    r = _read("openai-usage")
    assert r.usage and r.usage["completion_tokens"] > 0
    assert sorted(r._parts) == [0]


def test_a_stream_is_whole_once_the_provider_s_end_marker_arrived_and_not_before():
    data = _sse("openai-plain")
    r = StreamReader("openai")
    r.feed(data[: len(data) // 2])
    assert r.why_not() == "stream_incomplete"          # no [DONE]
    r.feed(data[len(data) // 2:])
    assert r.why_not() is None                         # the marker decides, however the connection ends (oss-0109)


def test_too_much_text_is_not_assembled():
    r = StreamReader("openai", cap=50)
    r.feed(_sse("openai-plain"))
    assert r.why_not() == "stream_too_long" and len(r.text()) <= 50
    assert STREAM_TEXT_CAP == 64 * 1024


def test_an_event_that_is_not_json_is_unreadable():
    r = StreamReader("openai")
    r.feed(b"data: {not json\n\ndata: [DONE]\n\n")
    assert r.why_not() == "stream_unreadable"


# ── through the proxy ───────────────────────────────────────────────────────────────────────────────────────────────

class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, it):
        self._it = it

    async def __aiter__(self):
        async for chunk in self._it:
            yield chunk


class Upstream:
    """Answers a streamed request with a recording (in small pieces), and a plain one with JSON."""

    def __init__(self, stream="openai-plain", gzip_body=False):
        self.stream = stream
        self.gzip_body = gzip_body
        self.calls = 0

    def handler(self, request):
        self.calls += 1
        body = json.loads(request.content)
        if body.get("stream"):
            data = _sse(self.stream)
            if self.gzip_body:
                data = gzip.compress(data)

            async def pieces():
                for i in range(0, len(data), 64):
                    yield data[i:i + 64]
            headers = {"content-type": "text/event-stream"}
            if self.gzip_body:
                headers["content-encoding"] = "gzip"
            return httpx.Response(200, stream=_AsyncStream(pieces()), headers=headers)
        if request.url.path.endswith("/messages"):
            reply = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "FRESH"}],
                     "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}
        else:
            reply = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "FRESH"},
                                  "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return httpx.Response(200, json=reply, headers={"content-type": "application/json"})


def _cache(tmp_path, fake_embedder, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                 telemetry=False, **kw)


@pytest.fixture
def make(tmp_path, fake_embedder):
    def _make(stream="openai-plain", gzip_body=False, **kw):
        up = Upstream(stream, gzip_body)
        client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
        cache = _cache(tmp_path, fake_embedder, personalized=True, **kw)
        return TestClient(build_app(cache, client=client, share_across_models=True)), up
    return _make


def _openai(stream=False, **extra):
    return dict({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": QUESTION}]},
                **({"stream": True} if stream else {}), **extra)


def _anthropic(stream=False):
    return dict({"model": "claude-haiku-4-5", "max_tokens": 200, "messages": [{"role": "user", "content": QUESTION}]},
                **({"stream": True} if stream else {}))


def _last(client):
    return client.get("/calls").json()["calls"][-1]


@pytest.mark.parametrize("name", ["openai-plain", "openai-usage", "gemini-plain"])
def test_a_finished_stream_is_forwarded_unchanged_and_then_serves_the_same_question(make, name):
    client, up = make(name)
    r = client.post("/v1/chat/completions", json=_openai(stream=True))
    assert r.status_code == 200 and r.headers["x-sulci-cache"] == "miss"
    assert r.content == _sse(name)                              # byte for byte
    assert _last(client)["cache"] == "miss" and _last(client)["reason"] is None
    hit = client.post("/v1/chat/completions", json=_openai())
    assert hit.headers["x-sulci-cache"] == "hit" and up.calls == 1
    assert hit.json()["choices"][0]["message"]["content"] == _read(name).text()
    assert hit.json()["usage"]["completion_tokens"] == 0        # a hit costs nothing, honestly


def test_an_anthropic_stream_is_learned_on_the_messages_route(make):
    client, up = make("anthropic-plain")
    r = client.post("/v1/messages", json=_anthropic(stream=True))
    assert r.headers["x-sulci-cache"] == "miss" and r.content == _sse("anthropic-plain")
    hit = client.post("/v1/messages", json=_anthropic())
    assert hit.headers["x-sulci-cache"] == "hit" and up.calls == 1
    assert hit.json()["content"][0]["text"] == _read("anthropic-plain").text()
    assert hit.json()["stop_reason"] == "end_turn"


@pytest.mark.parametrize("name,route,body", [
    ("openai-cut", "/v1/chat/completions", _openai(stream=True)),
    ("gemini-cut", "/v1/chat/completions", _openai(stream=True)),
    ("anthropic-cut", "/v1/messages", _anthropic(stream=True)),
    ("openai-tool", "/v1/chat/completions", _openai(stream=True)),
])
def test_a_cut_off_or_tool_calling_stream_reaches_the_caller_and_is_not_stored(make, name, route, body):
    client, up = make(name)
    r = client.post(route, json=body)
    assert r.content == _sse(name) and r.headers["x-sulci-cache"] == "miss"
    rec = _last(client)
    assert (rec["cache"], rec["reason"]) == ("miss-uncacheable", EXPECTED[name])
    plain = {k: v for k, v in body.items() if k != "stream"}
    again = client.post(route, json=plain)
    assert again.headers["x-sulci-cache"] == "miss" and up.calls == 2       # nothing was stored


def test_a_stream_with_tools_or_a_follow_up_goes_through_with_its_reason(make):
    client, up = make("openai-plain")
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = client.post("/v1/chat/completions", json=_openai(stream=True, tools=tools))
    assert (r.headers["x-sulci-cache"], r.headers["x-sulci-reason"]) == ("bypass", "tools")
    turns = {"model": "gpt-4o-mini", "stream": True, "messages": [
        {"role": "user", "content": QUESTION}, {"role": "assistant", "content": "A cache."},
        {"role": "user", "content": "How do I fix it?"}]}
    r = client.post("/v1/chat/completions", json=turns)
    assert r.headers["x-sulci-cache"] == "miss-followup"
    assert client.post("/v1/chat/completions", json=_openai()).headers["x-sulci-cache"] == "miss"   # none stored


def test_a_compressed_upstream_stream_reaches_the_caller_readable(make):
    """Content-Encoding is stripped, so the proxy must forward decoded bytes (it forwarded the compressed ones before
    oss-0105). Both the learning tee and the plain passthrough."""
    client, _ = make("openai-plain", gzip_body=True)
    r = client.post("/v1/chat/completions", json=_openai(stream=True))
    assert "content-encoding" not in r.headers and r.content == _sse("openai-plain")
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = client.post("/v1/chat/completions", json=_openai(stream=True, tools=tools))
    assert r.headers["x-sulci-cache"] == "bypass" and r.content == _sse("openai-plain")


def test_observe_mode_says_what_the_cache_would_have_done_for_a_stream(make, tmp_path):
    client, up = make("openai-plain", observe=True, observe_path=str(tmp_path / "obs.db"))
    first = client.post("/v1/chat/completions", json=_openai(stream=True))
    assert first.headers["x-sulci-observe"] == "would-miss" and first.content == _sse("openai-plain")
    second = client.post("/v1/chat/completions", json=_openai(stream=True))
    assert second.headers["x-sulci-observe"] == "would-hit" and up.calls == 2


# ── a real server: bytes are not held back, and a caller who leaves stores nothing ──────────────────────────────────

uvicorn = pytest.importorskip("uvicorn", reason='pip install "sulci[proxy]"')


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SlowUpstream:
    """Sends the first half of a recording, then waits for the test's go-ahead before the rest."""

    def __init__(self):
        self.go = threading.Event()
        self.calls = 0

    def handler(self, request):
        import asyncio
        self.calls += 1
        if not json.loads(request.content).get("stream"):
            return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "FRESH"}}]}, headers={"content-type": "application/json"})
        data = _sse("openai-plain")
        half = data.index(b"\n\n", len(data) // 2) + 2

        async def body():
            yield data[:half]
            for _ in range(100):                       # up to 5 s for the caller to say it has the first half
                if self.go.is_set():
                    break
                await asyncio.sleep(0.05)
            yield data[half:]
        return httpx.Response(200, stream=_AsyncStream(body()), headers={"content-type": "text/event-stream"})


@pytest.fixture
def server(tmp_path, fake_embedder):
    up = SlowUpstream()
    app = build_app(_cache(tmp_path, fake_embedder, personalized=True),
                    client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler)), share_across_models=True)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", up
    srv.should_exit = True
    thread.join(timeout=10)


def test_the_caller_gets_the_first_half_before_the_upstream_sends_the_rest(server):
    base, up = server
    with httpx.Client(timeout=10) as c:
        with c.stream("POST", f"{base}/v1/chat/completions", json=_openai(stream=True)) as r:
            assert r.headers["x-sulci-cache"] == "miss"
            pieces = r.iter_raw()
            first = b""
            started = time.monotonic()
            for chunk in pieces:
                first += chunk
                if b"\n\n" in first:
                    break
            got_first_after = time.monotonic() - started
            up.go.set()
            rest = b"".join(pieces)
    assert got_first_after < 4.0               # not held until the upstream finished (it waits up to 5 s for us)
    assert first + rest == _sse("openai-plain")
    calls = []
    for _ in range(50):                        # the feed records a stream when it ends
        calls = httpx.get(f"{base}/calls").json()["calls"]
        if calls:
            break
        time.sleep(0.05)
    assert calls and calls[-1]["cache"] == "miss"
    hit = httpx.post(f"{base}/v1/chat/completions", json=_openai())
    assert hit.headers["x-sulci-cache"] == "hit" and up.calls == 1


def test_a_caller_who_leaves_never_leaves_a_partial_answer_stored(server):
    """If the proxy notices the caller has gone, it stops reading and stores nothing (stream_incomplete). If the whole
    answer reached it first, the answer is complete and may be stored. Either way, never a part of one."""
    base, up = server
    with httpx.Client(timeout=10) as c:
        with c.stream("POST", f"{base}/v1/chat/completions", json=_openai(stream=True)) as r:
            for _chunk in r.iter_raw():
                break                           # leave after the first piece
    up.go.set()
    rec = None
    for _ in range(150):
        calls = httpx.get(f"{base}/calls").json()["calls"]
        if calls:
            rec = calls[-1]
            break
        time.sleep(0.05)
    assert rec is not None
    again = httpx.post(f"{base}/v1/chat/completions", json=_openai())
    if (rec["cache"], rec["reason"]) == ("miss-uncacheable", "stream_incomplete"):
        assert again.headers["x-sulci-cache"] == "miss"
    else:
        assert again.json()["choices"][0]["message"]["content"] == _read("openai-plain").text()   # the whole answer


# ── oss-0109 (1.17.1): a real provider closes a moment after its end marker, and a caller may hang up on the marker ──

class LateEnd:
    """Sends a whole recording, then ends the response GAP seconds later, as a provider does over a network. Every
    stand-in before 1.17.1 ended at once, so no test saw that the OpenAI SDK, which hangs up on [DONE], lost the answer."""
    GAP = 0.5

    def __init__(self):
        self.calls = 0

    def handler(self, request):
        import asyncio
        self.calls += 1
        name = "anthropic-plain" if request.url.path.endswith("/messages") else "openai-plain"

        async def body():
            yield _sse(name)
            await asyncio.sleep(self.GAP)
        return httpx.Response(200, stream=_AsyncStream(body()), headers={"content-type": "text/event-stream"})


@pytest.fixture
def late_server(tmp_path, fake_embedder):
    up = LateEnd()
    app = build_app(_cache(tmp_path, fake_embedder, personalized=True),
                    client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler)), share_across_models=True)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", up
    srv.should_exit = True
    thread.join(timeout=10)


@pytest.mark.parametrize("path,marker", [("/v1/chat/completions", b"[DONE]"), ("/v1/messages", b"message_stop")])
def test_a_caller_who_hangs_up_on_the_end_marker_still_leaves_the_answer_stored(late_server, path, marker):
    base, up = late_server
    labels = []
    for _ in range(3):                          # one straight after another, as an app asks its next question
        with httpx.Client(timeout=10) as c, c.stream("POST", base + path, json=_openai(stream=True)) as r:
            labels.append(r.headers["x-sulci-cache"])
            seen = b""
            for chunk in r.iter_raw():
                seen += chunk
                if marker in seen:
                    break
    assert labels == ["miss", "hit", "hit"] and up.calls == 1
    time.sleep(LateEnd.GAP + 0.3)
    calls = httpx.get(f"{base}/calls").json()["calls"]
    assert [(c["cache"], c["reason"]) for c in calls] == [("miss", None), ("hit", None), ("hit", None)]   # once each


def test_the_openai_sdk_s_streamed_answer_is_stored(late_server):
    openai = pytest.importorskip("openai")
    base, up = late_server
    client = openai.OpenAI(base_url=f"{base}/v1", api_key="unused", max_retries=0)
    labels, texts = [], []
    for _ in range(3):
        stream = client.chat.completions.create(**_openai(stream=True))
        texts.append("".join(c.choices[0].delta.content or "" for c in stream if c.choices))
        labels.append(stream.response.headers["x-sulci-cache"])
    assert labels == ["miss", "hit", "hit"] and up.calls == 1
    assert set(texts) == {_read("openai-plain").text()}


def test_the_anthropic_sdk_s_streamed_answer_is_stored(late_server):
    anthropic = pytest.importorskip("anthropic")
    base, up = late_server
    client = anthropic.Anthropic(base_url=base, api_key="unused", max_retries=0)
    labels = []
    for _ in range(2):
        with client.messages.stream(model="m", max_tokens=300, messages=_openai()["messages"]) as stream:
            stream.get_final_message()
            labels.append(stream.response.headers["x-sulci-cache"])
    assert labels == ["miss", "hit"] and up.calls == 1


def test_a_caller_who_stays_gets_the_stream_to_its_end(late_server):
    base, _up = late_server
    started = time.monotonic()
    r = httpx.post(f"{base}/v1/chat/completions", json=_openai(stream=True), timeout=10)
    assert r.content == _sse("openai-plain") and time.monotonic() - started >= LateEnd.GAP * 0.9


class _Dropped(httpx.AsyncByteStream):
    async def __aiter__(self):
        data = _sse("openai-plain")
        yield data[: len(data) // 2]
        raise httpx.ReadError("upstream connection dropped")


def test_an_upstream_that_drops_mid_stream_stores_nothing(tmp_path, fake_embedder):
    calls = []

    def handler(request):
        calls.append(1)
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, stream=_Dropped(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "FRESH"}}]}, headers={"content-type": "application/json"})
    app = build_app(_cache(tmp_path, fake_embedder, personalized=True),
                    client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), share_across_models=True)
    client = TestClient(app, raise_server_exceptions=False)
    try:
        client.post("/v1/chat/completions", json=_openai(stream=True))
    except Exception:
        pass                                    # the caller sees the stream break, as it would without the proxy
    rec = client.get("/calls").json()["calls"][-1]
    assert (rec["cache"], rec["reason"]) == ("miss-uncacheable", "stream_incomplete")
    again = client.post("/v1/chat/completions", json=_openai())
    assert again.headers["x-sulci-cache"] == "miss" and len(calls) == 2
