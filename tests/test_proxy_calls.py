# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy_calls.py — ``GET /calls``, the proxy's per-call feed (oss-0092, 1.13.0; design decision 10).

Every call the proxy answers writes exactly one record, built from the headers the caller was given, so the feed
cannot disagree with them. A record carries labels, numbers and the model name: never request or response text, and
never a tenant, user or session id.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from sulci import Cache

pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sulci.proxy.app import CALLS_DEFAULT, build_app  # noqa: E402

SECRET = "zebra-quartz-7731"   # appears in every text field and id a test sends; must never reach /calls or /stats


def _body(question="What is semantic caching?", **extra):
    return dict({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": question}]}, **extra)


def _reply(text="It caches by meaning.", finish="stop"):
    return {"id": "c1", "object": "chat.completion", "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}}


class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, it):
        self._it = it

    async def __aiter__(self):
        async for chunk in self._it:
            yield chunk


class Upstream:
    """Answers like a provider. ``mode`` picks the reply: ok, length (cut off), boom (connection error)."""

    def __init__(self):
        self.mode = "ok"
        self.text = "It caches by meaning."

    def handler(self, request):
        if self.mode == "boom":
            raise httpx.ConnectError("upstream down")
        if (b'"stream": true' in request.content or b'"stream":true' in request.content
                or request.content.lstrip().startswith(b"[")):   # oss-0104: a forwarded body is read as a stream
            async def body():
                yield b"data: [DONE]\n\n"
            return httpx.Response(200, stream=_AsyncStream(body()), headers={"content-type": "text/event-stream"})
        finish = "length" if self.mode == "length" else "stop"
        return httpx.Response(200, json=_reply(self.text, finish), headers={"content-type": "application/json"})


def _cache(tmp_path, fake_embedder, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                 telemetry=False, **kw)


@pytest.fixture
def make(tmp_path, fake_embedder):
    def _make(calls=CALLS_DEFAULT, observe=False, personalized=True):
        kw = {"observe": True, "observe_path": str(tmp_path / "obs.db")} if observe else {}
        cache = _cache(tmp_path, fake_embedder, personalized=personalized, **kw)
        up = Upstream()
        client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
        return TestClient(build_app(cache, client=client, share_across_models=True, calls=calls)), up
    return _make


def _calls(client, **params):
    r = client.get("/calls", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _last(client):
    return _calls(client)["calls"][-1]


# ── one record per exit, matching the headers returned ─────────────────────────────────────────────────────────────

def test_a_miss_then_a_hit(make):
    client, _ = make()
    first = client.post("/v1/chat/completions", json=_body())
    second = client.post("/v1/chat/completions", json=_body())
    page = _calls(client)
    assert [c["cache"] for c in page["calls"]] == [first.headers["x-sulci-cache"], second.headers["x-sulci-cache"]]
    assert [c["cache"] for c in page["calls"]] == ["miss", "hit"]
    hit = page["calls"][1]
    assert hit["similarity"] == round(float(second.headers["x-sulci-similarity"]), 4)
    assert hit["model"] == "gpt-4o-mini" and hit["status"] == 200 and hit["route"] == "/v1/chat/completions"
    assert page["calls"][0]["similarity"] is None
    assert [c["seq"] for c in page["calls"]] == [1, 2] and page["next"] == 2
    assert isinstance(hit["ms"], int) and hit["at"].endswith("Z")


def test_a_stream_is_looked_up_and_recorded_when_it_ends(make):
    """oss-0105 (M3 step A): a cacheable stream is a miss, recorded once, when it ends."""
    client, _ = make()
    r = client.post("/v1/chat/completions", json=_body(stream=True))
    rec = _last(client)
    assert (rec["cache"], rec["status"]) == (r.headers["x-sulci-cache"], 200) == ("miss", 200)
    assert _calls(client)["next"] == 1


def test_a_stream_the_cache_may_not_answer_is_a_bypass_with_its_reason(make):
    """oss-0104 (F1) and oss-0105: a stream that offers tools goes through unchanged, and says why."""
    client, _ = make()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = client.post("/v1/chat/completions", json=_body(stream=True, tools=tools))
    rec = _last(client)
    assert r.headers["x-sulci-cache"] == rec["cache"] == "bypass"
    assert r.headers.get("x-sulci-reason") == rec["reason"] == "tools"


def test_a_body_that_is_not_a_json_object_is_a_bypass_with_reason_unreadable(make):
    """oss-0104: a body the proxy can't read as a request (here a JSON list) is forwarded unchanged and says why."""
    client, _ = make()
    r = client.post("/v1/chat/completions", content=b'["not", "a", "request"]',
                    headers={"content-type": "application/json"})
    rec = _last(client)
    assert r.headers["x-sulci-cache"] == rec["cache"] == "bypass"
    assert r.headers.get("x-sulci-reason") == rec["reason"] == "unreadable"


def test_a_skip_carries_its_reason(make):
    client, _ = make()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = client.post("/v1/chat/completions", json=_body(tools=tools))
    rec = _last(client)
    assert rec["reason"] == r.headers["x-sulci-reason"] and rec["reason"]
    assert rec["cache"] == r.headers["x-sulci-cache"]


def test_a_cut_off_answer_is_miss_uncacheable_with_finish_length(make):
    client, up = make()
    up.mode = "length"
    client.post("/v1/chat/completions", json=_body())
    rec = _last(client)
    assert (rec["cache"], rec["reason"]) == ("miss-uncacheable", "finish_length")


def test_an_upstream_failure_is_an_error_502(make):
    client, up = make()
    up.mode = "boom"
    client.post("/v1/chat/completions", json=_body())
    rec = _last(client)
    assert (rec["cache"], rec["status"]) == ("error", 502)


def test_a_refusal_400_is_recorded(make):
    client, _ = make(personalized=False)
    r = client.post("/v1/chat/completions", json=_body(), headers={"x-sulci-user-id": "u-" + SECRET})
    assert r.status_code == 400
    rec = _last(client)
    assert (rec["cache"], rec["status"]) == ("refused", 400)
    assert rec["scoped"] == {"session": False, "user": True, "tenant": False}


def test_observe_verdicts(make):
    client, _ = make(observe=True)
    client.post("/v1/chat/completions", json=_body())
    client.post("/v1/chat/completions", json=_body())
    page = _calls(client)
    assert [c["observe"] for c in page["calls"]] == ["would-miss", "would-hit"]
    assert [c["cache"] for c in page["calls"]] == ["miss", "miss"] and page["observing"] is True
    assert page["calls"][0]["similarity"] is None
    assert isinstance(page["calls"][1]["similarity"], float) and page["calls"][1]["similarity"] >= 0.85


# ── no text, no ids ────────────────────────────────────────────────────────────────────────────────────────────────

def test_no_text_and_no_ids_reach_the_feed_or_stats(make):
    client, up = make()
    up.text = "The answer is " + SECRET
    msgs = [{"role": "system", "content": "You are " + SECRET}, {"role": "user", "content": "Tell me about " + SECRET}]
    headers = {"x-sulci-session-id": "s-" + SECRET, "x-sulci-user-id": "u-" + SECRET,
               "x-sulci-tenant-id": "t-" + SECRET}
    for _ in range(2):
        client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": msgs}, headers=headers)
    dumped = json.dumps(_calls(client)) + json.dumps(client.get("/stats").json())
    assert SECRET not in dumped
    assert _last(client)["scoped"] == {"session": True, "user": True, "tenant": True}
    assert set(_last(client)) == {"seq", "at", "route", "model", "cache", "reason", "observe", "similarity",
                                  "status", "ms", "scoped"}


# ── the ring, paging, off, totals ──────────────────────────────────────────────────────────────────────────────────

def test_capacity_dropped_since_and_limit(make):
    client, _ = make(calls=3)
    for i in range(5):
        client.post("/v1/chat/completions", json=_body(f"Question number {i} about caching?"))
    page = _calls(client)
    assert [c["seq"] for c in page["calls"]] == [3, 4, 5]
    assert (page["dropped"], page["capacity"]) == (2, 3)
    assert [c["seq"] for c in _calls(client, since=4)["calls"]] == [5]
    assert [c["seq"] for c in _calls(client, limit=1)["calls"]] == [3]
    assert _calls(client, since=5) == dict(_calls(client, since=5), calls=[], next=5)


def test_stats_totals_match_the_feed(make):
    client, up = make()
    client.post("/v1/chat/completions", json=_body())
    client.post("/v1/chat/completions", json=_body())
    up.mode = "length"
    client.post("/v1/chat/completions", json=_body("Another question entirely?"))
    totals = client.get("/stats").json()["calls"]
    assert totals["total"] == 3 and totals["dropped"] == 0
    assert totals["by_cache"] == {"miss": 1, "hit": 1, "miss-uncacheable": 1}
    assert totals["by_reason"] == {"finish_length": 1}


def test_calls_0_turns_it_off(make):
    client, _ = make(calls=0)
    client.post("/v1/chat/completions", json=_body())
    r = client.get("/calls")
    assert r.status_code == 404 and r.json()["error"]["type"] == "sulci_feed_off"
    assert "calls" not in client.get("/stats").json()


@pytest.mark.parametrize("bad", [-1, 10_001, 2.5, "200", True, None])
def test_a_bad_size_is_refused(tmp_path, fake_embedder, bad):
    with pytest.raises(ValueError, match="calls must be an int"):
        build_app(_cache(tmp_path, fake_embedder), calls=bad)


def test_concurrent_calls_get_unique_increasing_seq(tmp_path, fake_embedder):
    up = Upstream()
    app = build_app(_cache(tmp_path, fake_embedder), client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler)),
                    share_across_models=True)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as c:
            await asyncio.gather(*[c.post("/v1/chat/completions", json=_body(f"Parallel question {i}?"))
                                   for i in range(50)])
            return (await c.get("/calls", params={"limit": 100})).json()

    page = asyncio.run(run())
    seqs = [c["seq"] for c in page["calls"]]
    assert seqs == list(range(1, 51))


def test_the_cli_passes_calls(monkeypatch):
    pytest.importorskip("uvicorn")
    from sulci.proxy import __main__ as cli
    got = {}
    monkeypatch.setattr("sulci.proxy.app.build_app", lambda **kw: got.update(kw) or object())
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    cli.main(["--calls", "0"])
    assert got["calls"] == 0
    monkeypatch.setenv("SULCI_PROXY_CALLS", "50")
    cli.main([])
    assert got["calls"] == 50
