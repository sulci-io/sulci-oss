# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy_base_url.py — ``sulci-proxy --openai-base-url`` (oss-0095; design decision 11).

The flag takes what an OpenAI SDK's ``base_url`` takes, so any OpenAI-compatible provider's documented base URL is
pasted unchanged: a miss goes to ``<base>/chat/completions``. ``--openai-upstream`` keeps its meaning (a host,
``/v1/chat/completions`` appended). Both at once is refused. The caching itself does not change.
"""
from __future__ import annotations

import pytest

from sulci import Cache

pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sulci.proxy.app import build_app  # noqa: E402

GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
BODY = {"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "What is semantic caching?"}]}
REPLY = {"id": "c1", "object": "chat.completion", "model": "gemini-2.5-flash",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "It caches by meaning."},
                      "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}}


class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, it):
        self._it = it

    async def __aiter__(self):
        async for chunk in self._it:
            yield chunk


class Upstream:
    def __init__(self):
        self.urls = []
        self.auth = []

    def handler(self, request):
        self.urls.append(str(request.url))
        self.auth.append(request.headers.get("authorization"))
        if b'"stream": true' in request.content or b'"stream":true' in request.content:
            async def body():
                yield b"data: [DONE]\n\n"
            return httpx.Response(200, stream=_AsyncStream(body()), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=REPLY, headers={"content-type": "application/json"})


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    for k in ("SULCI_OPENAI_BASE_URL", "SULCI_OPENAI_UPSTREAM", "SULCI_ANTHROPIC_UPSTREAM"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def make(tmp_path, fake_embedder):
    def _make(**kw):
        cache = Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                      telemetry=False)
        up = Upstream()
        client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
        return TestClient(build_app(cache, client=client, share_across_models=True, **kw)), up
    return _make


@pytest.mark.parametrize("base, want", [
    (GEMINI, "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
    (GEMINI.rstrip("/"), "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
    ("https://api.openai.com/v1", "https://api.openai.com/v1/chat/completions"),
    ("http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"),
])
def test_a_miss_goes_to_base_url_chat_completions(make, base, want):
    client, up = make(openai_base_url=base)
    r = client.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer gk-test"})
    assert r.status_code == 200 and r.headers["x-sulci-cache"] == "miss"
    assert up.urls == [want]
    assert up.auth == ["Bearer gk-test"]          # the caller's key goes to the provider, as before


def test_the_cache_works_the_same_behind_a_base_url(make):
    client, up = make(openai_base_url=GEMINI)
    client.post("/v1/chat/completions", json=BODY)
    second = client.post("/v1/chat/completions", json=BODY)
    assert second.headers["x-sulci-cache"] == "hit" and len(up.urls) == 1
    assert second.json()["choices"][0]["message"]["content"] == "It caches by meaning."


def test_a_stream_passes_through_to_the_base_url(make):
    client, up = make(openai_base_url=GEMINI)
    r = client.post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.headers["x-sulci-cache"] == "miss"     # oss-0105: a stream is looked up, and forwarded as it arrives
    assert up.urls == ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"]


def test_the_upstream_flag_keeps_its_meaning(make):
    client, up = make(openai_upstream="https://api.example.com/")
    client.post("/v1/chat/completions", json=BODY)
    assert up.urls == ["https://api.example.com/v1/chat/completions"]


def test_the_default_is_unchanged(make):
    client, up = make()
    client.post("/v1/chat/completions", json=BODY)
    assert up.urls == ["https://api.openai.com/v1/chat/completions"]


def test_anthropic_is_unchanged_by_a_base_url(make):
    client, up = make(openai_base_url=GEMINI)
    client.post("/v1/messages", json={"model": "claude-x", "max_tokens": 10,
                                      "messages": [{"role": "user", "content": "Hi there friend"}]})
    assert up.urls == ["https://api.anthropic.com/v1/messages"]


def test_the_env_variable(make, monkeypatch):
    monkeypatch.setenv("SULCI_OPENAI_BASE_URL", GEMINI)
    client, up = make()
    client.post("/v1/chat/completions", json=BODY)
    assert up.urls == ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"]


@pytest.mark.parametrize("kw, env", [
    ({"openai_base_url": GEMINI, "openai_upstream": "https://api.openai.com"}, {}),
    ({"openai_base_url": GEMINI}, {"SULCI_OPENAI_UPSTREAM": "https://api.openai.com"}),
    ({"openai_upstream": "https://api.openai.com"}, {"SULCI_OPENAI_BASE_URL": GEMINI}),
])
def test_both_is_refused(make, monkeypatch, kw, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="not both"):
        make(**kw)


def test_a_base_url_without_a_scheme_is_refused(make):
    with pytest.raises(ValueError, match="http:// or https://"):
        make(openai_base_url="generativelanguage.googleapis.com/v1beta/openai")


def test_the_cli_passes_it_and_explains_a_conflict(monkeypatch):
    pytest.importorskip("uvicorn")
    from sulci.proxy import __main__ as cli
    import uvicorn
    got = {}
    monkeypatch.setattr("sulci.proxy.app.build_app", lambda **kw: got.update(kw) or object())
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    cli.main(["--openai-base-url", GEMINI])
    assert got["openai_base_url"] == GEMINI and got["openai_upstream"] is None
    monkeypatch.undo()
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="not both"):
        cli.main(["--openai-base-url", GEMINI, "--openai-upstream", "https://api.openai.com"])
