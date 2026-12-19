# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy.py
────────────────────
Covers sulci.proxy — the OpenAI/Anthropic-compatible caching shim.

Upstream is a stub httpx transport, so nothing leaves the machine and the
call count is directly observable: the whole point of the proxy is that the
second identical request does not reach upstream.
"""

from __future__ import annotations

import json

import pytest

from sulci import Cache

pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sulci.proxy.app import (  # noqa: E402
    build_app,
    extract_prompt,
    is_cacheable_response,
)

OPENAI_BODY = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "What is semantic caching?"}],
}
ANTHROPIC_BODY = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "What is semantic caching?"}],
}
OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "gpt-4o",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "It caches by meaning."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
}
ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5",
    "content": [{"type": "text", "text": "It caches by meaning."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 9, "output_tokens": 5},
}


class Upstream:
    """Counting stub transport."""

    def __init__(self, reply=None, status=200, sse=False):
        self.calls = []
        self.reply = reply if reply is not None else OPENAI_REPLY
        self.status = status
        self.sse = sse

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.sse:
            # A real byte stream, so the pass-through path exercises
            # aiter_raw() the way it does against a live upstream. A
            # json= response is pre-loaded and raises StreamConsumed.
            async def body():
                yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                self.status,
                stream=httpx.AsyncByteStream() if False else _AsyncStream(body()),
                headers={"content-type": "text/event-stream", "x-request-id": "up-1"},
            )
        return httpx.Response(
            self.status,
            json=self.reply,
            headers={"content-type": "application/json", "x-request-id": "up-1"},
        )


class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, it):
        self._it = it

    async def __aiter__(self):
        async for chunk in self._it:
            yield chunk


@pytest.fixture
def cache(tmp_path, fake_embedder):
    return Cache(
        backend="sqlite",
        db_path=str(tmp_path / "px"),
        embedding_model=fake_embedder,
        threshold=0.85,
        telemetry=False,
    )


def make(cache, upstream: Upstream, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    app = build_app(cache, client=client, share_across_models=True, **kw)
    return TestClient(app)


# ── pure helpers ─────────────────────────────────────────────────────────
def test_extract_prompt_takes_the_last_user_turn():
    body = {
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
    }
    assert extract_prompt(body) == "second"


def test_extract_prompt_flattens_content_blocks():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert extract_prompt(body) == "hi"


def test_extract_prompt_ignores_system_only_requests():
    assert extract_prompt({"messages": [{"role": "system", "content": "be nice"}]}) is None


def test_extract_prompt_handles_a_malformed_body():
    assert extract_prompt({}) is None
    assert extract_prompt({"messages": "nope"}) is None


def test_openai_tool_calls_are_not_cacheable():
    payload = {
        "choices": [
            {"message": {"tool_calls": [{"id": "1"}]}, "finish_reason": "tool_calls"}
        ]
    }
    assert is_cacheable_response(payload) is False


def test_anthropic_tool_use_is_not_cacheable():
    assert is_cacheable_response({"stop_reason": "tool_use", "content": []}) is False
    assert is_cacheable_response({"content": [{"type": "tool_use"}]}) is False


def test_plain_replies_are_cacheable():
    assert is_cacheable_response(OPENAI_REPLY) is True
    assert is_cacheable_response(ANTHROPIC_REPLY) is True


# ── OpenAI route ─────────────────────────────────────────────────────────
def test_first_call_is_a_miss_and_reaches_upstream(cache):
    up = Upstream()
    r = make(cache, up).post("/v1/chat/completions", json=OPENAI_BODY)
    assert r.status_code == 200
    assert r.headers["x-sulci-cache"] == "miss"
    assert len(up.calls) == 1


def test_second_identical_call_never_reaches_upstream(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    r = c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert r.headers["x-sulci-cache"] == "hit"
    assert len(up.calls) == 1  # the entire point of the proxy


def test_cached_reply_is_valid_openai_shape(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    body = c.post("/v1/chat/completions", json=OPENAI_BODY).json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "It caches by meaning."
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["model"] == "gpt-4o"


def test_cached_reply_reports_zero_tokens_not_fabricated_ones(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    usage = c.post("/v1/chat/completions", json=OPENAI_BODY).json()["usage"]
    # No tokens were consumed upstream. Echoing the original counts would
    # corrupt any billing reconciliation built on this proxy.
    assert usage["total_tokens"] == 0


def test_hit_reports_similarity(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    r = c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert float(r.headers["x-sulci-similarity"]) >= 0.85


def test_different_prompt_is_a_second_miss(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    other = dict(OPENAI_BODY, messages=[{"role": "user", "content": "zebra migration"}])
    r = c.post("/v1/chat/completions", json=other)
    assert r.headers["x-sulci-cache"] == "miss"
    assert len(up.calls) == 2


# ── Anthropic route ──────────────────────────────────────────────────────
def test_anthropic_round_trip(cache):
    up = Upstream(reply=ANTHROPIC_REPLY)
    c = make(cache, up)
    assert c.post("/v1/messages", json=ANTHROPIC_BODY).headers["x-sulci-cache"] == "miss"
    r = c.post("/v1/messages", json=ANTHROPIC_BODY)
    assert r.headers["x-sulci-cache"] == "hit"
    assert len(up.calls) == 1


def test_cached_anthropic_reply_is_valid_shape(cache):
    up = Upstream(reply=ANTHROPIC_REPLY)
    c = make(cache, up)
    c.post("/v1/messages", json=ANTHROPIC_BODY)
    body = c.post("/v1/messages", json=ANTHROPIC_BODY).json()
    assert body["type"] == "message"
    assert body["content"][0]["type"] == "text"
    assert body["content"][0]["text"] == "It caches by meaning."
    assert body["stop_reason"] == "end_turn"


# ── things that must NOT be cached ───────────────────────────────────────
def test_a_stream_is_never_answered_from_the_cache(cache):
    """oss-0105 (1.16.0, M3 step A): a stream is looked up (a miss here) and forwarded as it arrives. This one reports no
    finish_reason, so it is not stored, and the second goes upstream too. A stream is never answered from the cache
    until step B (1.17.0); tests/test_proxy_streams.py has the rest."""
    up = Upstream(sse=True)
    c = make(cache, up)
    streaming = dict(OPENAI_BODY, stream=True)
    r1 = c.post("/v1/chat/completions", json=streaming)
    assert r1.headers["x-sulci-cache"] == "miss"
    assert r1.text == 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'   # unchanged
    c.post("/v1/chat/completions", json=streaming)
    assert len(up.calls) == 2  # never served from cache


def test_tool_call_responses_are_not_stored(cache):
    tool_reply = dict(
        OPENAI_REPLY,
        choices=[
            {"message": {"tool_calls": [{"id": "1"}]}, "finish_reason": "tool_calls"}
        ],
    )
    up = Upstream(reply=tool_reply)
    c = make(cache, up)
    r = c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert r.headers["x-sulci-cache"] == "miss-uncacheable"
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert len(up.calls) == 2


def test_upstream_errors_are_not_cached(cache):
    up = Upstream(status=500)
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert len(up.calls) == 2


def test_error_status_is_passed_through(cache):
    up = Upstream(status=429)
    r = make(cache, up).post("/v1/chat/completions", json=OPENAI_BODY)
    assert r.status_code == 429


# ── headers & scoping ────────────────────────────────────────────────────
def test_upstream_headers_survive(cache):
    up = Upstream()
    r = make(cache, up).post("/v1/chat/completions", json=OPENAI_BODY)
    assert r.headers["x-request-id"] == "up-1"


def test_auth_header_is_forwarded(cache):
    up = Upstream()
    make(cache, up).post(
        "/v1/chat/completions", json=OPENAI_BODY, headers={"authorization": "Bearer x"}
    )
    assert up.calls[0].headers["authorization"] == "Bearer x"


def test_tenant_header_scopes_the_lookup(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-tenant-id": "sha-a"})
    r = c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-tenant-id": "sha-b"})
    # 0.9.3: every backend enforces the tenant (before, SQLite served sha-a's answer here).
    assert r.headers["x-sulci-cache"] == "miss"
    assert len(up.calls) == 2


def test_per_model_scoping_keeps_models_apart(cache):
    up = Upstream()
    client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
    c = TestClient(build_app(cache, client=client, share_across_models=False))
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    assert c.post("/v1/chat/completions", json=OPENAI_BODY).headers["x-sulci-cache"] == "hit"
    other = dict(OPENAI_BODY, model="gpt-other")
    assert c.post("/v1/chat/completions", json=other).headers["x-sulci-cache"] == "miss"


# ── ops endpoints ────────────────────────────────────────────────────────
def test_healthz(cache):
    assert make(cache, Upstream()).get("/healthz").json() == {"status": "ok"}


def test_stats_endpoint_reports_hits(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    c.post("/v1/chat/completions", json=OPENAI_BODY)
    stats = c.get("/stats").json()
    assert stats["hits"] == 1 and stats["misses"] == 1


def test_build_app_rejects_cache_and_kwargs_together(cache):
    with pytest.raises(TypeError):
        build_app(cache, backend="sqlite")


# ── 0.9.3: an empty tenant header is no tenant; a reserved one is answered without the cache ──
def test_an_empty_tenant_header_is_no_tenant(cache):
    up = Upstream()
    c = make(cache, up)
    c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-tenant-id": ""})
    r = c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-tenant-id": ""})
    assert r.headers["x-sulci-cache"] == "hit"
    assert len(up.calls) == 1


def test_a_reserved_tenant_header_is_answered_without_the_cache(cache):
    up = Upstream()
    c = make(cache, up)
    for _ in range(2):
        r = c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-tenant-id": "global"})
        assert r.status_code == 200 and r.headers["x-sulci-cache"] == "miss"
    assert len(up.calls) == 2



def test_a_session_store_failure_is_logged_as_stored(tmp_path, fake_embedder, caplog):
    """0.10.0: Cache.set raises SulciSessionError after the reply is stored; the proxy says so."""
    import logging
    from sulci.sessions import InMemorySessionStore

    class _DownStore(InMemorySessionStore):
        def append(self, *a, **k):
            raise ConnectionError("session store down")

    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px-s"), embedding_model=fake_embedder, threshold=0.85,
                  telemetry=False, context_window=4, context_threshold=0.85, session_store=_DownStore())
    c = make(cache, Upstream())
    with caplog.at_level(logging.WARNING):
        r = c.post("/v1/chat/completions", json=OPENAI_BODY, headers={"x-sulci-session-id": "s1"})
    assert r.status_code == 200
    # oss-0049: the warning carries the error's own words, which say whether the reply was stored.
    assert any("the entry WAS stored" in rec.getMessage() for rec in caplog.records)
    assert not any(rec.getMessage().startswith("sulci store failed") for rec in caplog.records)
    assert c.post("/v1/chat/completions", json=OPENAI_BODY).headers["x-sulci-cache"] == "hit"


# ── oss-0051: x-sulci-standalone, and why a miss was not cached ─────────────
def _stored(cache):
    import sqlite3
    con = sqlite3.connect(cache._backend._db_file)
    try:
        return [r[0] for r in con.execute("SELECT query FROM cache ORDER BY rowid")]
    finally:
        con.close()


def _body(q):
    return {"model": "gpt-4o", "messages": [{"role": "user", "content": q}]}


def test_a_follow_up_miss_is_labelled_and_x_sulci_standalone_stores_it(tmp_path, fake_embedder):
    """sulci 1.1.1 stores no follow-up; the proxy now says so (x-sulci-cache: miss-followup), and a client that has
    rewritten a follow-up into a self-contained question can store it with x-sulci-standalone: true."""
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px-st"), embedding_model=fake_embedder, threshold=0.85,
                  context_threshold=0.85, telemetry=False, context_window=4)
    c = make(cache, Upstream())
    s = {"x-sulci-session-id": "s1"}
    r1 = c.post("/v1/chat/completions", json=_body("How do I speed up slow PostgreSQL queries?"), headers=s)
    assert r1.headers["x-sulci-cache"] == "miss"
    r2 = c.post("/v1/chat/completions", json=_body("zzz qqq how do I make it faster"), headers=s)
    assert r2.headers["x-sulci-cache"] == "miss-followup"
    r3 = c.post("/v1/chat/completions", json=_body("Which PostgreSQL index types exist and when to use each"),
                headers={**s, "x-sulci-standalone": "true"})
    assert r3.headers["x-sulci-cache"] == "miss"
    assert _stored(cache) == ["How do I speed up slow PostgreSQL queries?",
                              "Which PostgreSQL index types exist and when to use each"]


@pytest.mark.parametrize("value", ["", "false", "0", "no", "maybe"])
def test_x_sulci_standalone_must_be_affirmative(tmp_path, fake_embedder, value):
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px-sf"), embedding_model=fake_embedder, threshold=0.85,
                  context_threshold=0.85, telemetry=False, context_window=4)
    c = make(cache, Upstream())
    s = {"x-sulci-session-id": "s1"}
    c.post("/v1/chat/completions", json=_body("How do I speed up slow PostgreSQL queries?"), headers=s)
    r = c.post("/v1/chat/completions", json=_body("zzz qqq how do I make it faster"),
               headers={**s, "x-sulci-standalone": value})
    assert r.headers["x-sulci-cache"] == "miss-followup"
    assert len(_stored(cache)) == 1


# ── oss-0051 review: reasons, wrapped sets, the error branch, headers not forwarded ──
def _ctx_cache(tmp_path, fake_embedder, name, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / name), embedding_model=fake_embedder, threshold=0.85,
                 context_threshold=0.85, telemetry=False, context_window=4, **kw)


def test_an_unreadable_session_store_is_labelled_as_such_not_as_a_follow_up(tmp_path, fake_embedder):
    from sulci.sessions import InMemorySessionStore

    class _Unreadable(InMemorySessionStore):
        def get(self, *a, **k):
            raise ConnectionError("down")

    c = make(_ctx_cache(tmp_path, fake_embedder, "px-u", session_store=_Unreadable()), Upstream())
    r = c.post("/v1/chat/completions", json=_body("How do I speed up slow PostgreSQL queries?"),
               headers={"x-sulci-session-id": "s1"})
    assert r.headers["x-sulci-cache"] == "miss-session-unavailable"   # the FIRST question: not a follow-up


def test_a_follow_up_whose_turn_write_fails_is_still_labelled_a_follow_up(tmp_path, fake_embedder):
    from sulci.sessions import InMemorySessionStore

    class _AppendFailsAfterOne(InMemorySessionStore):
        n = 0
        def append(self, *a, **k):
            self.n += 1
            if self.n > 1:
                raise ConnectionError("down")
            return super().append(*a, **k)

    c = make(_ctx_cache(tmp_path, fake_embedder, "px-a", session_store=_AppendFailsAfterOne()), Upstream())
    s = {"x-sulci-session-id": "s1"}
    c.post("/v1/chat/completions", json=_body("How do I speed up slow PostgreSQL queries?"), headers=s)
    r = c.post("/v1/chat/completions", json=_body("zzz qqq how do I make it faster"), headers=s)
    assert r.headers["x-sulci-cache"] == "miss-followup"


def test_an_instance_wrapped_set_runs(tmp_path, fake_embedder):
    cache = _ctx_cache(tmp_path, fake_embedder, "px-w")
    calls, real = [], cache.set

    def audited(q, r, **kw):
        calls.append(q)
        return real(q, r, **kw)

    cache.set = audited
    make(cache, Upstream()).post("/v1/chat/completions", json=_body("What is semantic caching?"))
    assert calls == ["What is semantic caching?"]


def test_the_proxy_s_own_headers_are_not_forwarded_upstream(cache):
    up = Upstream()
    make(cache, up).post("/v1/chat/completions", json=OPENAI_BODY, headers={
        "x-sulci-tenant-id": "acme", "x-sulci-session-id": "s1", "x-sulci-standalone": "true",
        "authorization": "Bearer sk-test"})
    sent = {k.lower() for k in up.calls[0].headers}
    assert not any(k.startswith("x-sulci-") for k in sent)
    assert "authorization" in sent                                    # the client's own headers still go
