# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy_stream_hits.py — oss-0107 (1.17.0, M3 step B): sulci-proxy answers a streamed call from the cache.

A hit on a streamed request is a stream in the route's own format. Its events are compared, field by field, with real
streams recorded from the providers (tests/fixtures/streams/README.md), read back by the proxy's own StreamReader, and,
where they are installed, by the openai and anthropic SDKs.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest

from sulci import Cache

# Before any sulci.proxy import: the package needs FastAPI, which the Python 3.9 release gate does not install.
pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sulci.proxy.app import build_app  # noqa: E402
from sulci.proxy.streams import (  # noqa: E402
    PIECE_CHARS, StreamReader, anthropic_stream, openai_stream, pieces)

STREAMS = Path(__file__).parent / "fixtures" / "streams"
QUESTION = "In two short sentences, what is a semantic cache?"
ANSWER = ("A semantic cache stores answers by meaning, so a question asked in other words finds the same answer.\n\n"
          "It saves the model call: naïve wording, “quotes” and 日本語 all come back as they were stored.")
CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"

#: What a provider says about its own service: never copied into an answer no provider served.
NOT_COPIED = {"obfuscation", "service_tier", "system_fingerprint", "inference_geo", "speed"}


def _events(data: bytes) -> list:
    """[(event name or None, parsed data or "[DONE]")]"""
    out = []
    for raw in data.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
        if not raw.strip():
            continue
        fields = dict(line.split(":", 1) for line in raw.split("\n"))
        payload = fields["data"].strip()
        out.append((fields["event"].strip() if "event" in fields else None,
                    payload if payload == "[DONE]" else json.loads(payload)))
    return out


def _shape(value):
    """The keys and types of VALUE, without the ones not copied. Values that name an ending or a kind are kept."""
    if isinstance(value, dict):
        return {k: (v if k in ("type", "object", "finish_reason", "stop_reason", "role") else _shape(v))
                for k, v in value.items() if k not in NOT_COPIED}
    if isinstance(value, list):
        return [_shape(v) for v in value]
    return type(value).__name__


def _collapsed(events: list) -> list:
    """The shapes in order, with a run of the same shape (the text pieces) as one, and ``ping`` left out."""
    out = []
    for name, data in events:
        if name == "ping":
            continue
        shape = (name, data if data == "[DONE]" else _shape(data))
        if not out or out[-1] != shape:
            out.append(shape)
    return out


def _recorded(name: str) -> list:
    return _events((STREAMS / f"{name}.sse").read_bytes())


# ── the format ──────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,built", [
    ("openai-plain", lambda: openai_stream(ANSWER, "gpt-4o-mini")),
    ("openai-usage", lambda: openai_stream(ANSWER, "gpt-4o-mini", include_usage=True)),
    ("anthropic-plain", lambda: anthropic_stream(ANSWER, "claude-haiku-4-5")),
])
def test_the_events_have_the_recorded_types_order_and_fields(name, built):
    assert _collapsed(_events(b"".join(built()))) == _collapsed(_recorded(name))


def test_nothing_about_a_provider_s_own_service_is_claimed():
    both = b"".join(openai_stream(ANSWER, "m", True)) + b"".join(anthropic_stream(ANSWER, "m"))
    for key in NOT_COPIED | {"ping"}:
        assert f'"{key}"'.encode() not in both


def test_every_openai_chunk_of_one_answer_has_one_id_and_each_answer_its_own():
    def ids():
        return {d["id"] for _n, d in _events(b"".join(openai_stream(ANSWER, "m", True))) if d != "[DONE]"}
    first, second = ids(), ids()
    assert len(first) == len(second) == 1 and first != second
    assert next(iter(first)).startswith("chatcmpl-")


@pytest.mark.parametrize("text", [
    ANSWER, "", " ", "x", "x" * 40, "x" * 41, "word " * 100, "日本語" * 50, "\n\n    indented\n" * 9,
    " " * 100, "https://example.com/" + "a" * 90 + " and then some more words after the link",
    "line\u2028separator \x85 next line \u2029 end", "lone \ud800 surrogate", 'quotes " and \\ and \r\n',
])
def test_the_text_comes_back_exactly_through_the_proxy_s_own_reader(text):
    cut = list(pieces(text))
    assert "".join(cut) == text and all(0 < len(p) <= PIECE_CHARS for p in cut)
    for api, built, ending in (("openai", openai_stream(text, "m"), "stop"),
                               ("openai", openai_stream(text, "m", True), "stop"),
                               ("anthropic", anthropic_stream(text, "m"), "end_turn")):
        data = b"".join(built)
        assert data.decode("ascii").splitlines() == data.decode("ascii").split("\n")[:-1]   # no client splits a line
        reader = StreamReader(api)
        reader.feed(data)
        assert reader.why_not(True) is None and reader.text() == text and reader.finish == {0: ending}


def test_pieces_are_cut_before_a_space_and_never_inside_a_word():
    cut = list(pieces("several ordinary words " * 20))
    assert len(cut) > 5 and all(p.startswith(" ") for p in cut[1:]) and min(map(len, cut[:-1])) > PIECE_CHARS / 2


# ── through the proxy ───────────────────────────────────────────────────────────────────────────────────────────────

class Upstream:
    """Answers a plain request with ANSWER, finished. A streamed one is a test failure: it should have been a hit."""

    def __init__(self):
        self.calls = 0
        self.streamed = 0

    def handler(self, request):
        self.calls += 1
        if json.loads(request.content).get("stream"):
            self.streamed += 1
            return httpx.Response(200, content=(STREAMS / "openai-plain.sse").read_bytes(),
                                  headers={"content-type": "text/event-stream"})
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, json={"type": "message", "role": "assistant", "stop_reason": "end_turn",
                                             "content": [{"type": "text", "text": ANSWER}]})
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": ANSWER}}]})


def _app(tmp_path, fake_embedder, **kw):
    up = Upstream()
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                  telemetry=False, personalized=True, **kw)
    client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
    return build_app(cache, client=client, share_across_models=True), up


@pytest.fixture
def proxy(tmp_path, fake_embedder):
    app, up = _app(tmp_path, fake_embedder)
    return TestClient(app), up


def _body(route=CHAT, question=QUESTION, **extra):
    base = ({"model": "gpt-4o-mini"} if route == CHAT else {"model": "claude-haiku-4-5", "max_tokens": 300})
    return dict(base, messages=[{"role": "user", "content": question}], **extra)


def _read(route, data) -> StreamReader:
    reader = StreamReader("anthropic" if route == MESSAGES else "openai")
    reader.feed(data)
    assert reader.why_not(True) is None
    return reader


@pytest.mark.parametrize("route,ending", [(CHAT, "stop"), (MESSAGES, "end_turn")])
def test_a_streamed_repeat_is_a_hit_in_the_route_s_format(proxy, route, ending):
    client, up = proxy
    assert client.post(route, json=_body(route)).headers["x-sulci-cache"] == "miss"
    plain = client.post(route, json=_body(route))
    r = client.post(route, json=_body(route, stream=True))
    assert r.status_code == 200 and up.calls == 1
    assert r.headers["content-type"].startswith("text/event-stream") and r.headers["cache-control"] == "no-cache"
    sulci = {k: v for k, v in r.headers.items() if k.startswith("x-sulci-")}
    assert sulci == {k: v for k, v in plain.headers.items() if k.startswith("x-sulci-")}     # the same hit headers
    assert sulci["x-sulci-cache"] == "hit" and set(sulci) == {
        "x-sulci-cache", "x-sulci-similarity", "x-sulci-context-depth"}
    reader = _read(route, r.content)
    assert reader.text() == ANSWER and reader.finish == {0: ending}
    calls = client.get("/calls").json()["calls"]
    assert len(calls) == 3                                                # recorded once
    assert set(calls[-1]) == set(calls[-2])
    assert (calls[-1]["cache"], calls[-1]["reason"], calls[-1]["status"]) == ("hit", None, 200)
    assert calls[-1]["similarity"] == calls[-2]["similarity"] and calls[-1]["route"] == route
    assert client.get("/stats").json()["calls"]["by_cache"] == {"miss": 1, "hit": 2}


def test_an_answer_learned_from_a_stream_answers_the_next_stream(proxy):
    client, up = proxy
    first = client.post(CHAT, json=_body(stream=True))
    second = client.post(CHAT, json=_body(stream=True))
    assert (first.headers["x-sulci-cache"], second.headers["x-sulci-cache"], up.calls) == ("miss", "hit", 1)
    assert _read(CHAT, second.content).text() == _read(CHAT, first.content).text()


@pytest.mark.parametrize("options,asked", [
    ({"include_usage": True}, True), ({"include_usage": False}, False), ({}, False), (None, False), ("odd", False)])
def test_the_usage_chunk_is_sent_only_when_asked_for_and_is_zero(proxy, options, asked):
    client, _ = proxy
    client.post(CHAT, json=_body())
    r = client.post(CHAT, json=_body(stream=True, stream_options=options))
    assert r.headers["x-sulci-cache"] == "hit"
    chunks = [d for _n, d in _events(r.content) if d != "[DONE]"]
    if not asked:
        assert [c for c in chunks if "usage" in c or not c["choices"]] == []
        return
    assert all(c["usage"] is None for c in chunks[:-1]) and chunks[-1]["choices"] == []
    usage = chunks[-1]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (0, 0, 0)


def test_an_anthropic_hit_reports_zero_tokens(proxy):
    client, _ = proxy
    client.post(MESSAGES, json=_body(MESSAGES))
    r = client.post(MESSAGES, json=_body(MESSAGES, stream=True))
    usage = _read(MESSAGES, r.content).usage
    assert usage["input_tokens"] == usage["output_tokens"] == 0


@pytest.mark.parametrize("header", ["x-sulci-user-id", "x-sulci-tenant-id"])
def test_a_stream_is_never_answered_from_another_scope(proxy, header):
    client, up = proxy
    client.post(CHAT, json=_body(), headers={header: "alice"})
    other = client.post(CHAT, json=_body(stream=True), headers={header: "bob"})
    assert other.headers["x-sulci-cache"] == "miss" and up.streamed == 1
    own = client.post(CHAT, json=_body(stream=True), headers={header: "alice"})
    assert own.headers["x-sulci-cache"] == "hit" and _read(CHAT, own.content).text() == ANSWER


def test_a_different_system_prompt_is_a_different_scope_for_a_stream_too(proxy):
    client, up = proxy
    client.post(CHAT, json=_body())
    body = _body(stream=True)
    body["messages"].insert(0, {"role": "system", "content": "Answer like a pirate."})
    assert client.post(CHAT, json=body).headers["x-sulci-cache"] == "miss" and up.streamed == 1


def test_a_follow_up_and_tools_still_go_to_the_model(proxy):
    client, up = proxy
    client.post(CHAT, json=_body())
    turns = _body(stream=True)
    turns["messages"] = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi."},
                         {"role": "user", "content": QUESTION}]
    r = client.post(CHAT, json=turns)
    assert (r.headers["x-sulci-cache"], r.headers["x-sulci-reason"]) == ("miss-followup", "not_first_turn")
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = client.post(CHAT, json=_body(stream=True, tools=tools))
    assert (r.headers["x-sulci-cache"], r.headers["x-sulci-reason"]) == ("bypass", "tools")
    assert up.streamed == 2


def test_in_a_conversation_a_streamed_call_gets_what_a_plain_one_gets(tmp_path, fake_embedder):
    """x-sulci-session-id: the library's session rules decide, the same for a stream (label, depth and answer)."""
    seen = []
    for stream in (False, True):
        app, _up = _app(tmp_path / str(stream), fake_embedder, context_window=4)
        client = TestClient(app)
        client.post(CHAT, json=_body())
        got = []
        for _turn in range(3):
            r = client.post(CHAT, json=_body(**({"stream": True} if stream else {})),
                            headers={"x-sulci-session-id": "s1"})
            got.append({k: v for k, v in r.headers.items() if k.startswith("x-sulci-")})
        seen.append(got)
    assert seen[0] == seen[1] and seen[0][0]["x-sulci-cache"] == "hit"


def test_observe_mode_still_sends_every_stream_to_the_model(tmp_path, fake_embedder):
    app, up = _app(tmp_path, fake_embedder, observe=True, observe_path=str(tmp_path / "obs.db"))
    client = TestClient(app)
    client.post(CHAT, json=_body())
    r = client.post(CHAT, json=_body(stream=True))
    assert r.headers["x-sulci-observe"] == "would-hit" and r.headers["x-sulci-cache"] != "hit"
    assert up.streamed == 1 and r.content == (STREAMS / "openai-plain.sse").read_bytes()


def test_with_the_feed_off_a_hit_is_still_a_stream(tmp_path, fake_embedder):
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                  telemetry=False)
    up = Upstream()
    client = TestClient(build_app(cache, calls=0, share_across_models=True,
                                  client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler))))
    client.post(CHAT, json=_body())
    assert _read(CHAT, client.post(CHAT, json=_body(stream=True)).content).text() == ANSWER


# ── a real server: the SDKs, and a caller who leaves ────────────────────────────────────────────────────────────────

uvicorn = pytest.importorskip("uvicorn", reason='pip install "sulci[proxy]"')


@pytest.fixture
def server(tmp_path, fake_embedder):
    app, up = _app(tmp_path, fake_embedder)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", up, app
    srv.should_exit = True
    thread.join(timeout=10)


def test_the_openai_sdk_reads_a_cached_stream(server):
    openai = pytest.importorskip("openai")
    base, up, _app_ = server
    client = openai.OpenAI(base_url=f"{base}/v1", api_key="unused", max_retries=0)
    client.chat.completions.create(**_body())
    stream = client.chat.completions.create(**_body(stream=True, stream_options={"include_usage": True}))
    chunks = list(stream)
    assert stream.response.headers["x-sulci-cache"] == "hit" and up.calls == 1
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == ANSWER
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert chunks[0].choices[0].delta.role == "assistant" and chunks[-1].usage.total_tokens == 0


def test_the_anthropic_sdk_reads_a_cached_stream(server):
    anthropic = pytest.importorskip("anthropic")
    base, up, _app_ = server
    client = anthropic.Anthropic(base_url=base, api_key="unused", max_retries=0)
    client.messages.create(**_body(MESSAGES))
    with client.messages.stream(**_body(MESSAGES)) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
        assert stream.response.headers["x-sulci-cache"] == "hit" and up.calls == 1
    assert text == ANSWER and final.content[0].text == ANSWER
    assert final.stop_reason == "end_turn" and (final.usage.input_tokens, final.usage.output_tokens) == (0, 0)


def test_a_caller_who_leaves_a_cached_stream_ends_it_quietly(server, caplog):
    base, up, app = server
    long = "a fairly ordinary sentence that goes on. " * 50_000           # 2 MB: far more than one read
    app.state.cache.set(QUESTION, long, tenant_id=None)
    with httpx.Client(timeout=30) as c:
        with c.stream("POST", f"{base}{CHAT}", json=_body(stream=True)) as r:
            assert r.headers["x-sulci-cache"] == "hit"
            next(r.iter_raw())                                            # leave after the first piece
    calls = []
    for _ in range(200):
        calls = httpx.get(f"{base}/calls").json()["calls"]
        if calls:
            break
        time.sleep(0.05)
    assert [c["cache"] for c in calls] == ["hit"] and up.calls == 0       # recorded once, and the proxy still answers
    # Not one asyncio "socket.send() raised exception" per piece still being written to the closed socket.
    assert [r.getMessage() for r in caplog.records if r.levelname in ("WARNING", "ERROR", "CRITICAL")] == []


def test_other_calls_are_answered_while_a_long_cached_stream_is_sent(server):
    """Nothing in a cached stream waits, so it must give the loop a turn between pieces."""
    base, _up, app = server
    app.state.cache.set(QUESTION, "a fairly ordinary sentence that goes on. " * 50_000, tenant_id=None)
    order = []

    def read_it():
        with httpx.Client(timeout=60) as c:
            with c.stream("POST", f"{base}{CHAT}", json=_body(stream=True)) as r:
                first = True
                for _chunk in r.iter_raw():
                    if first:
                        order.append("first piece")
                        started.set()
                        first = False
        order.append("last piece")
    started = threading.Event()
    thread = threading.Thread(target=read_it)
    thread.start()
    assert started.wait(30)
    assert httpx.get(f"{base}/healthz", timeout=30).status_code == 200
    order.append("healthz")
    thread.join(60)
    assert order == ["first piece", "healthz", "last piece"]
