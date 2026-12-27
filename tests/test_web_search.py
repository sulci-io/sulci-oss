# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0114 (1.18.1): a call that searches the web is never looked up and never stored, in sulci-proxy and the LangChain,
LlamaIndex and LiteLLM adapters. The hosted chat route's rule (sulci-platform 0803), for any provider."""
import json
import sys

import pytest

from sulci import Cache
from sulci.chat_rules import searches_the_web

Q, OLD, NEW = "What does a cinema ticket cost?", "A cinema ticket costs $23.50.", "A cinema ticket costs $25."


class Same:
    """Every text gets one vector: any lookup that runs finds what is stored."""
    dimension = 4

    def embed(self, _text):
        return [1.0, 0.0, 0.0, 0.0]


def new_cache(tmp_path, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / "db"), embedding_model=Same(), threshold=0.85, telemetry=False, **kw)


SEARCHES = [
    ("gpt-4o-search-preview", {}), ("gpt-5-search-api", {}), ("o4-mini-deep-research", {}), ("sonar-pro", {}),
    ("perplexity/sonar", {}), ("openai/gpt-4o:online", {}), ("groq/compound-mini", {}), ("compound-beta", {}),
    ("m", {"web_search_options": {}}), ("m", {"plugins": [{"id": "web"}]}), ("m", {"plugins": [{"id": "new-one"}]}),
    ("m", {"plugins": [{"id": "response-healing"}, {"id": "web"}]}), ("m", {"search_parameters": {"mode": "auto"}}),
    ("m", {"plugins": ["web"]}), ("m", {"plugins": {"id": "web"}}), ("m", {"search_parameters": "auto"}),
    ("m", {"search_parameters": {}}), ("m", {"enable_search": True}), ("m", {"extra_body": {"enable_search": True}}),
    ("m", {"search_recency_filter": "day"}), ("m", {"tools": [{"type": "web_search_preview"}]}),
    ("m", {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}), ("m", {"tools": [{"google_search": {}}]}),
    ("m", {"tools": [{"type": "openrouter:web_search"}]}), ("m", {"tools": [{"type": "x_search"}]})]
DOES_NOT = [
    ("gpt-4o-mini", {"temperature": 0}), ("nousresearch/hermes-4-70b", {}), ("my-research-model", {}), ("compounder-7b", {}),
    (None, {}), ("m", {"enable_search": False, "web_search_options": None}), ("m", {"plugins": []}),
    ("m", {"plugins": [{"id": "file-parser"}, {"id": "response-healing"}]}), ("m", {"plugins": [{"id": "web", "enabled": False}]}),
    ("m", {"search_parameters": {"mode": "off"}}), ("m", {"tools": [{"type": "file_search"}, {"type": "function", "name": "web_search"}]}),
    ("m", {"tools": "x", "plugins": None, "extra_body": "x"})]


@pytest.mark.parametrize("model,params", SEARCHES)
def test_a_call_that_searches_the_web(model, params):
    assert searches_the_web(model, params) and searches_the_web(model, None, params)


@pytest.mark.parametrize("model,params", DOES_NOT)
def test_a_call_that_does_not(model, params):
    assert not searches_the_web(model, params, None, "x")


def test_a_tool_that_is_an_object():
    """oss-0115: LlamaIndex's Google LLM takes its built-in tool as an object, not a dict."""
    class Tool:
        def __init__(self, **kw):
            self.kw = kw

        def model_dump(self, exclude_none=False):
            return {k: v for k, v in self.kw.items() if v is not None or not exclude_none}
    assert searches_the_web("m", {"tools": [Tool(google_search={}, code_execution=None)]})
    assert not searches_the_web("m", {"tools": [Tool(google_search=None, code_execution={}), object(), None]})


# ── sulci-proxy ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def proxy(tmp_path):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from sulci.proxy.app import build_app
    sent = []

    def upstream(req):
        body = json.loads(req.content)
        sent.append(body)
        if body.get("stream"):
            chunk = {"id": "x", "object": "chat.completion.chunk", "model": body["model"]}
            parts = [{**chunk, "choices": [{"index": 0, "delta": {"content": NEW}, "finish_reason": None}]},
                     {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=(
                "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n").encode())
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"], "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": NEW}}]})

    def make(share=True, **kw):
        # share: one scope for every model, so only the rule can keep a search away from what is stored
        cache = new_cache(tmp_path, **kw)
        app = build_app(cache, client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)), share_across_models=share)
        client = TestClient(app)

        def ask(model="gpt-4o-mini", headers=None, **body):
            return client.post("/v1/chat/completions", headers={"authorization": "Bearer x", **(headers or {})}, json={
                "model": model, "messages": [{"role": "user", "content": Q}], **body})
        return ask, sent, cache, client
    return make


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model,params", [c for c in SEARCHES if "tools" not in c[1]])
def test_the_proxy_neither_serves_nor_stores_it(proxy, model, params, stream):
    ask, sent, cache, _ = proxy()
    extra = {"stream": True} if stream else {}
    for _ in range(2):
        r = ask(model, **params, **extra)
        assert (r.headers["x-sulci-cache"], r.headers["x-sulci-reason"]) == ("bypass", "web_search") and NEW in r.text
    assert len(sent) == 2 and all(sent[0].get(k) == v for k, v in params.items())      # forwarded as it came
    assert cache.get(Q)[0] is None and cache.stats()["hits"] == 0
    cache.set(Q, OLD)
    assert OLD not in ask(model, **params, **extra).text and len(sent) == 3


def test_the_proxy_still_caches_the_rest(proxy):
    ask, sent, _, _ = proxy()
    assert ask("nousresearch/hermes-4-70b").headers["x-sulci-cache"] == "miss"
    assert ask("nousresearch/hermes-4-70b").headers["x-sulci-cache"] == "hit" and len(sent) == 1


def test_other_reasons_come_first_and_the_feed_says_web_search(proxy):
    ask, _, _, client = proxy()
    ask(web_search_options={})
    assert ask(web_search_options={}, tools=[{"type": "web_search"}]).headers["x-sulci-reason"] == "tools"
    assert [(c["cache"], c["reason"]) for c in client.get("/calls").json()["calls"]] == [("bypass", "web_search"), ("bypass", "tools")]


def test_a_search_in_a_session_is_not_cached_either(proxy):
    ask, sent, _, _ = proxy(context_window=2)
    for _ in range(2):
        assert ask("sonar", headers={"x-sulci-session-id": "s"}).headers["x-sulci-reason"] == "web_search"
    assert len(sent) == 2


def test_an_observing_proxy_counts_it_as_not_cacheable(proxy, tmp_path):
    ask, _, cache, _ = proxy(observe=True, observe_path=str(tmp_path / "o.db"))
    r = ask("sonar")
    assert r.headers["x-sulci-reason"] == "web_search" and "x-sulci-observe" not in r.headers
    from sulci.observe import measure
    assert "web_search" in json.dumps(measure([cache._observer.path]), default=str)


# ── the adapters ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("llm,searches", [
    ("[('model', 'gpt-4o-search-preview'), ('stop', None)]", True), ("[('model_name', 'sonar'), ('stop', None)]", True),
    ("[('model', 'm'), ('web_search_options', {}), ('stop', None)]", True),
    ("[('model', 'm'), ('extra_body', {'plugins': [{'id': 'web'}]})]", True),
    ("[('model', 'm'), ('search_parameters', {'mode': 'auto'})]", True),
    ('{"kwargs": {"model_name": "sonar-pro"}, "lc": 1}---[(\'stop\', None)]', True),
    ('{"kwargs": {"model": "m", "model_kwargs": {"enable_search": true}}, "lc": 1}---[(\'stop\', None)]', True),
    ('{"lc": 1, "repr": "ChatX(model=\'openai/gpt-4o:online\')", "type": "not_implemented"}---[(\'stop\', None)]', True),
    ("[('_type', 'perplexitychat'), ('stop', None)]", True),
    ("[('model', 'nousresearch/hermes-4'), ('web_search_options', None), ('stop', ['search'])]", False),
    ('{"kwargs": {"model": "m", "enable_search": false}, "name": "ResearchBot", "lc": 1}---[(\'stop\', None)]', False),
    ("[('model', 'm'), ('extra_body', {'plugins': [{'id': 'file-parser'}]}), ('search_parameters', {'mode': 'off'})]", False)])
def test_langchain(tmp_path, llm, searches, chat):
    pytest.importorskip("langchain_core")
    from langchain_core.load import dumps
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import Generation
    from sulci.integrations.langchain import SulciCache
    c = SulciCache(backend="sqlite", db_path=str(tmp_path / "lc"), embedding_model=Same(), telemetry=False, namespace_by_llm=False)
    prompt = dumps([HumanMessage(content=Q)]) if chat else Q
    c.update(prompt, llm, [Generation(text=NEW)])
    assert (c._default_cache.get(Q)[0] is None) is searches
    c._default_cache.set(Q, OLD)
    assert (c.lookup(prompt, llm) is None) is searches


@pytest.mark.parametrize("ask", [{"messages": [{"role": "user", "content": Q}]}, {"input": Q}])
@pytest.mark.parametrize("model,params", SEARCHES + [("m", {"metadata": {"sulci_model": "sonar"}})])
def test_litellm(tmp_path, model, params, ask):
    ll = pytest.importorskip("sulci.integrations.litellm", reason="litellm not installed")
    a = ll.SulciLiteLLMCache(new_cache(tmp_path), namespace_by_model=False)
    a.set_cache("k", {"choices": [{"message": {"content": NEW}, "finish_reason": "stop"}]}, model=model, **ask, **params)
    assert a.sulci.get(Q)[0] is None
    a.sulci.set(Q, json.dumps(OLD))
    assert a.get_cache("k", model=model, **ask, **params) is None               # as the async lookup, which gets every field
    assert a.get_cache("k", model="gpt-4o-mini", **ask) == OLD


@pytest.mark.parametrize("own,call", [({"model": "sonar"}, {}), ({"model_name": "gpt-4o-search-preview"}, {}), ({}, {"web_search_options": {}}),
                                      ({"additional_kwargs": {"extra_body": {"enable_search": True}}}, {}),
                                      ({"built_in_tools": [{"type": "web_search_preview"}]}, {})])
def test_llamaindex(tmp_path, own, call):
    if sys.version_info < (3, 10):
        pytest.skip("sulci[llamaindex] requires Python 3.10+")
    pytest.importorskip("llama_index.core")
    from typing import Any
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata, MessageRole
    from llama_index.core.llms import CustomLLM
    from sulci.integrations.llamaindex import SulciCacheLLM

    class Fixed(CustomLLM):
        model: Any = "m"
        model_name: Any = None
        additional_kwargs: Any = None
        built_in_tools: Any = None

        @property
        def metadata(self):
            return LLMMetadata(model_name="fixed")

        def complete(self, prompt, formatted=False, **kw):
            return CompletionResponse(text=NEW)

        def stream_complete(self, prompt, formatted=False, **kw):
            yield self.complete(prompt)

        def chat(self, messages, **kw):
            return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=NEW))
    msgs = [ChatMessage(role=MessageRole.USER, content=Q)]
    for settings, params, answer in ((own, call, NEW), ({}, {}, OLD)):          # the same LLM without the search is cached
        llm = SulciCacheLLM(llm=Fixed(**settings), backend="sqlite", db_path=str(tmp_path / answer[-4:]), embedding_model="minilm")
        llm._sulci_cache = c = Cache(backend="sqlite", db_path=str(tmp_path / answer[-4:]), embedding_model=Same(), telemetry=False)
        if answer == NEW:
            llm.chat(msgs, **params), llm.complete(Q, **params)
            assert c.get(Q)[0] is None
        c.set(Q, OLD)
        assert llm.chat(msgs, **params).message.content == answer and llm.complete(Q, **params).text == answer
