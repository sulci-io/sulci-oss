# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0090 (1.12.0): only an answer the model finished normally is stored, everywhere the library stores one.

Found on 2026-12-13 in the oss-0089 VS Code walk: two Anthropic requests at max_tokens=200 through
`sulci-proxy --observe`, and the would-be hit's cached answer ended mid-word. Until 1.12.0 every store path kept such an
answer (sulci.llm documented it since 1.3.0), and sulci-proxy served it later labelled stop / end_turn. Sulci Cloud's
chat route stores only finish "stop" (gateway routes/chat.py _not_storable); these tests hold the library to the same
rule (design claude/SULCI-DESIGN-2026-12-13-finish-reason.md, D1-D4):

  D1  a normal ending is OpenAI "stop", Anthropic "end_turn" / "stop_sequence", Gemini "STOP"; anything else is not
      stored, unknown endings included; the answer is still returned
  D2  no ending reported: not stored by sulci-proxy, the sulci.llm helpers and LiteLLM; stored by LangChain and
      LlamaIndex, which wrap many LLMs that report none
  D3  one rule, sulci.chat_rules (its Anthropic table held to the gateway's in test_chat_rules_parity.py)
  D4  with_usage(..., finish=) and cached_call(...)["stored"]

Offline: the fake embedder, mock upstreams and fake LLMs. Optional integrations import inside their tests, so this
module collects on Python 3.9 (publish.yml runs tests/ in one process there).
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pytest

import sulci
from sulci import Cache, chat_rules as r, llm

Q = "What is a semantic cache?"
# The walk's reword was "what's a semantic cache" (MiniLM: a would-be hit). The fake embedder scores that 0.80, below
# 0.85, so it is no hit here; this one scores 0.913. Every test that expects no hit has a control that makes one.
Q2 = "what is a semantic cache please"
CUT = "A semantic cache converts each query into an embedding and searches for previously cached que"
FULL = "A semantic cache answers a question with a stored answer to one that means the same."


def _cache(tmp_path, fake_embedder, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / "db"), embedding_model=fake_embedder, threshold=0.85,
                 telemetry=False, **kw)


# ── D1/D3: the rule ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("reason,finish,blocked", [
    ("stop", "stop", None), ("end_turn", "stop", None), ("stop_sequence", "stop", None), ("STOP", "stop", None),
    ("length", "length", "finish_length"), ("max_tokens", "length", "finish_length"),
    ("MAX_TOKENS", "length", "finish_length"), ("model_context_window_exceeded", "length", "finish_length"),
    ("content_filter", "content_filter", "finish_content_filter"), ("refusal", "content_filter", "finish_content_filter"),
    ("SAFETY", "content_filter", "finish_content_filter"), ("tool_use", "tool_calls", "finish_tool_calls"),
    ("tool_calls", "tool_calls", "finish_tool_calls"), ("pause_turn", "length", "finish_length"),
    ("a_reason_added_next_year", "length", "finish_length"), ("", "missing", "finish_missing"),
    (None, None, None),
])
def test_every_ending_is_named_and_only_a_normal_one_is_stored(reason, finish, blocked):
    assert r.normal_finish(reason) == finish
    assert r.finish_blocks(r.normal_finish(reason)) == blocked


def test_an_sdk_enum_is_read_by_its_name():
    assert r.normal_finish(NS(name="MAX_TOKENS")) == "length" and r.normal_finish(NS(name="STOP")) == "stop"


def test_finish_of_reads_each_shape():
    assert r.finish_of({"choices": [{"finish_reason": "length"}]}, "openai") == "length"
    assert r.finish_of({"choices": [{"message": {}}]}, "openai") == r.FINISH_MISSING
    assert r.finish_of({"stop_reason": "max_tokens"}, "anthropic") == "length"
    assert r.finish_of({"content": []}, "anthropic") == "length"            # the gateway: none at all is "length"
    assert r.finish_of(NS(choices=[NS(finish_reason="stop")])) == "stop"    # an SDK object
    assert r.finish_of(NS(stop_reason="end_turn")) == "stop"
    assert r.finish_of({"candidates": [{"finishReason": "MAX_TOKENS"}]}) == "length"
    assert r.finish_of({"done_reason": "length"}) == "length"                # Ollama
    assert r.finish_of({"model_name": "x"}) is None                         # an adapter's metadata that says nothing
    assert r.finish_of(None) is None and r.finish_of(None, "openai") == r.FINISH_MISSING


# ── D4: Cache.set and cached_call ─────────────────────────────────────────────────────────────────────────────────
def test_a_cut_off_answer_is_returned_and_not_stored(tmp_path, fake_embedder):
    cache = _cache(tmp_path, fake_embedder)
    out = cache.cached_call(Q, lambda q: sulci.with_usage(CUT, None, finish="max_tokens"))
    assert out["response"] == CUT and type(out["response"]) is str
    assert out["source"] == "llm" and out["stored"] is False
    assert cache.get(Q)[0] is None


def test_a_finished_answer_is_stored_and_says_so(tmp_path, fake_embedder):
    cache = _cache(tmp_path, fake_embedder)
    assert cache.cached_call(Q, lambda q: sulci.with_usage(FULL, None, finish="end_turn"))["stored"] is True
    hit = cache.cached_call(Q, lambda q: pytest.fail("a hit calls no LLM"))
    assert hit["response"] == FULL and "stored" not in hit


def test_an_llm_fn_that_says_nothing_is_stored_as_before(tmp_path, fake_embedder):
    cache = _cache(tmp_path, fake_embedder)
    assert cache.cached_call(Q, lambda q: FULL)["stored"] is True
    cache2 = Cache(backend="sqlite", db_path=str(tmp_path / "db2"), embedding_model=fake_embedder, telemetry=False)
    assert cache2.cached_call(Q, lambda q: sulci.with_usage(FULL, None))["stored"] is True


def test_finish_may_be_the_response_itself(tmp_path, fake_embedder):
    cache = _cache(tmp_path, fake_embedder)
    resp = NS(stop_reason="max_tokens")
    assert cache.cached_call(Q, lambda q: sulci.with_usage(CUT, None, finish=resp))["stored"] is False
    assert sulci.with_usage("x", None, finish={"model": "m"}).finish == r.FINISH_MISSING


def test_set_skips_the_entry_but_records_the_conversation_turn(tmp_path, fake_embedder):
    cache = _cache(tmp_path, fake_embedder, context_window=4)
    stored, reason = cache._set(Q, sulci.with_usage(CUT, None, finish="length"), session_id="s1", with_reason=True)
    assert (stored, reason) == (False, "finish_length")
    assert cache.get_context("s1").depth == 2           # the user turn and the answer the user got
    assert cache.get(Q)[0] is None


def test_a_subclass_whose_set_runs_reports_unknown(tmp_path, fake_embedder):
    class Audited(Cache):
        def set(self, query, response, **kw):
            return super().set(query, response, **kw)
    cache = Audited(backend="sqlite", db_path=str(tmp_path / "db"), embedding_model=fake_embedder, telemetry=False)
    out = cache.cached_call(Q, lambda q: sulci.with_usage(CUT, None, finish="length"))
    assert out["stored"] is None and cache.get(Q)[0] is None   # the rule still held, inside Cache._set


def test_the_walk_observe_mode_finds_no_would_be_hit_on_a_fragment(tmp_path, fake_embedder):
    from sulci import observe
    obs = tmp_path / "obs.db"
    cache = _cache(tmp_path, fake_embedder, observe=True, observe_path=str(obs))
    cache.cached_call(Q, lambda q: sulci.with_usage(CUT, None, finish="max_tokens"))
    cache.cached_call(Q2, lambda q: sulci.with_usage(CUT, None, finish="max_tokens"))
    m = observe.measure([str(obs)])
    assert m["calls"] == 2 and m["by_label"].get("would_hit", 0) == 0 and m["pairs"]["kept"] == 0
    # the control: finished answers make the same two calls a would-be hit and a review pair
    obs2 = tmp_path / "obs2.db"
    cache2 = Cache(backend="sqlite", db_path=str(tmp_path / "db2"), embedding_model=fake_embedder, threshold=0.85,
                   telemetry=False, observe=True, observe_path=str(obs2))
    cache2.cached_call(Q, lambda q: sulci.with_usage(FULL, None, finish="end_turn"))
    cache2.cached_call(Q2, lambda q: sulci.with_usage(FULL, None, finish="end_turn"))
    m2 = observe.measure([str(obs2)])
    assert m2["by_label"].get("would_hit") == 1 and m2["pairs"]["kept"] == 1


def test_the_observe_report_names_cut_off_answers_and_leaves_a_would_be_hit_paired(tmp_path, fake_embedder):
    """A cut-off answer to a new question is "not stored, finish_length" in the report's Not cacheable section. A
    would-be hit stays "paired" even when its fresh answer is cut off: the cache would have answered it (its cached
    answer is a finished one), so it is not a call the cache could not take."""
    from sulci import observe
    obs = tmp_path / "obs.db"
    cache = _cache(tmp_path, fake_embedder, observe=True, observe_path=str(obs))
    cache.cached_call("How do I rotate an API key?", lambda q: sulci.with_usage(CUT, None, finish="max_tokens"))
    cache.cached_call(Q, lambda q: sulci.with_usage(FULL, None, finish="end_turn"))
    out = cache.cached_call(Q2, lambda q: sulci.with_usage(CUT, None, finish="max_tokens"))
    assert out["stored"] is False
    m = observe.measure([str(obs)])
    assert m["by_label"].get("would_hit") == 1 and m["pairs"]["kept"] == 1
    assert m["not_cacheable_by_reason"] == [{"label": "not_stored", "reason": "finish_length", "count": 1}]


def test_a_session_error_after_a_cut_off_answer_names_the_ending(tmp_path, fake_embedder):
    from sulci.sessions.errors import SulciSessionError
    cache = _cache(tmp_path, fake_embedder, context_window=4)

    def broken(*a, **k):
        raise SulciSessionError("the store is down")
    cache._record_turn = broken
    with pytest.raises(SulciSessionError, match=r"no entry was stored \(finish_length\)"):
        cache.set(Q, sulci.with_usage(CUT, None, finish="length"), session_id="s1")


# ── D2: the sulci.llm helpers ─────────────────────────────────────────────────────────────────────────────────────
def _anthropic(stop_reason):
    return NS(messages=NS(create=lambda **kw: NS(content=[NS(type="text", text=CUT)], usage=None,
                                                  stop_reason=stop_reason)))


def _openai(finish_reason):
    return NS(chat=NS(completions=NS(create=lambda **kw: NS(
        choices=[NS(message=NS(content=CUT, tool_calls=None), finish_reason=finish_reason)], usage=None))))


def _gemini(finish_reason):
    return NS(models=NS(generate_content=lambda **kw: NS(text=CUT, usage_metadata=None, function_calls=None,
                                                         candidates=[NS(finish_reason=finish_reason)])))


@pytest.mark.parametrize("helper,stored", [
    (lambda: llm.anthropic(_anthropic("max_tokens"), model="m"), False),
    (lambda: llm.anthropic(_anthropic("refusal"), model="m"), False),
    (lambda: llm.anthropic(_anthropic(None), model="m"), False),           # D2: none reported
    (lambda: llm.anthropic(_anthropic("end_turn"), model="m"), True),
    (lambda: llm.openai(_openai("length"), model="m"), False),
    (lambda: llm.openai(_openai(None), model="m"), False),
    (lambda: llm.openai(_openai("stop"), model="m"), True),
    (lambda: llm.gemini(_gemini(NS(name="MAX_TOKENS")), model="m"), False),
    (lambda: llm.gemini(_gemini("STOP"), model="m"), True),
])
def test_each_helper_stores_only_a_normal_ending(tmp_path, fake_embedder, helper, stored):
    cache = _cache(tmp_path, fake_embedder)
    out = cache.cached_call(Q, helper())
    assert out["response"] == CUT and out["stored"] is stored
    assert (cache.get(Q)[0] is not None) is stored


def test_the_managed_backend_is_not_sent_a_cut_off_answer():
    cache = Cache(backend="sulci", api_key="sk-sulci-" + "t" * 32, telemetry=False)
    sent = []

    class Resp:
        status_code = 200

        def __init__(self, body):
            self._body = body

        def raise_for_status(self):
            return None

        def json(self):
            return self._body

    def post(path, json=None, **k):
        sent.append(path)
        return Resp({"response": None, "similarity": 0.0, "context_depth": 0} if path.endswith("/get")
                    else {"status": "ok", "stored": True})
    cache._backend._client.post = post
    out = cache.cached_call(Q, llm.anthropic(_anthropic("max_tokens"), model="m"))
    assert out["response"] == CUT and out["stored"] is False
    assert "/v1/cache/set" not in sent
    out = cache.cached_call(Q, llm.anthropic(_anthropic("end_turn"), model="m"))
    assert out["stored"] is None and "/v1/cache/set" in sent    # the gateway decides, as before


# ── D1/D2: sulci-proxy ────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def proxy(tmp_path, fake_embedder):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from sulci.proxy.app import build_app

    made = []

    def make(openai_finish="stop", anthropic_stop="end_turn", **kw):
        calls = []
        made.append(1)

        def handler(req):
            calls.append(req)
            body = json.loads(req.content)
            if req.url.path.endswith("/messages"):
                out = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                       "content": [{"type": "text", "text": CUT}], "usage": {"input_tokens": 1, "output_tokens": 1}}
                if anthropic_stop is not None:
                    out["stop_reason"] = anthropic_stop
                return httpx.Response(200, json=out)
            choice = {"index": 0, "message": {"role": "assistant", "content": CUT}}
            if openai_finish is not None:
                choice["finish_reason"] = openai_finish
            return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"],
                                             "choices": [choice],
                                             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = build_app(client=client, backend="sqlite", db_path=str(tmp_path / f"px{len(made)}"),
                        embedding_model=fake_embedder, threshold=0.85, **kw)
        return TestClient(app), calls
    return make


def _openai_call(c, q=Q, **body):
    rr = c.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q}],
                                               **body}, headers={"authorization": "Bearer sk-x"})
    return rr.headers.get("x-sulci-cache"), rr.headers.get("x-sulci-reason"), rr.json()


def _anthropic_call(c, q=Q):
    rr = c.post("/v1/messages", json={"model": "claude-haiku-5-5", "max_tokens": 200,
                                      "messages": [{"role": "user", "content": q}]},
                headers={"x-api-key": "sk-ant-x", "anthropic-version": "2023-06-01"})
    return rr.headers.get("x-sulci-cache"), rr.headers.get("x-sulci-reason"), rr.json()


@pytest.mark.parametrize("finish,reason", [("length", "finish_length"), ("content_filter", "finish_content_filter"),
                                           (None, "finish_missing")])
def test_the_proxy_answers_a_cut_off_openai_reply_and_stores_nothing(proxy, finish, reason):
    c, calls = proxy(openai_finish=finish)
    label, why, body = _openai_call(c)
    assert (label, why) == ("miss-uncacheable", reason)
    assert body["choices"][0]["message"]["content"] == CUT and body["choices"][0].get("finish_reason") == finish
    label, _, _ = _openai_call(c)
    assert label == "miss" or label == "miss-uncacheable"
    assert len(calls) == 2                                     # never served from the cache


def test_the_walk_two_anthropic_requests_at_max_tokens_200(proxy):
    """The 12-13 walk, as it ran: the reworded question was served (observe: would-hit) a fragment."""
    c, calls = proxy(anthropic_stop="max_tokens")
    assert _anthropic_call(c, Q)[:2] == ("miss-uncacheable", "finish_length")
    label, why, body = _anthropic_call(c, Q2)
    assert label == "miss-uncacheable" and body["stop_reason"] == "max_tokens" and len(calls) == 2
    # the control: the same two requests, finished, on a store of their own, are a miss and then a hit
    c2, calls2 = proxy(anthropic_stop="end_turn")
    assert _anthropic_call(c2, Q)[0] == "miss"
    assert _anthropic_call(c2, Q2)[0] == "hit" and len(calls2) == 1


def test_the_proxy_still_stores_and_serves_a_finished_reply(proxy):
    c, calls = proxy(openai_finish="stop", anthropic_stop="end_turn")
    assert _openai_call(c)[0] == "miss" and _openai_call(c)[0] == "hit"
    assert _anthropic_call(c, "How do I rotate an API key?")[0] == "miss"
    label, _, body = _anthropic_call(c, "How do I rotate an API key?")
    assert label == "hit" and body["stop_reason"] == "end_turn"


def _observed(c, q):
    rr = c.post("/v1/messages", json={"model": "claude-haiku-5-5", "max_tokens": 200,
                                      "messages": [{"role": "user", "content": q}]},
                headers={"x-api-key": "sk-ant-x", "anthropic-version": "2023-06-01"})
    return rr.headers.get("x-sulci-observe")


@pytest.mark.parametrize("stop,second", [("max_tokens", "would-miss"), ("end_turn", "would-hit")])
def test_an_observed_proxy_records_no_would_be_hit_on_a_fragment(proxy, tmp_path, stop, second):
    """The walk's observe run: a fragment is no would-be hit (end_turn is the control that makes one)."""
    c, _ = proxy(anthropic_stop=stop, observe=True, observe_path=str(tmp_path / f"obs-{stop}.db"))
    assert _observed(c, Q) == "would-miss"
    assert _observed(c, Q2) == second


# ── D2: LiteLLM (absence: not stored, as the proxy) ───────────────────────────────────────────────────────────────
@pytest.fixture
def litellm_cache(tmp_path, fake_embedder):
    pytest.importorskip("litellm")   # ModuleNotFoundError: skipped on every pytest (the adapter raises ImportError)
    from sulci.integrations.litellm import SulciLiteLLMCache
    return SulciLiteLLMCache(_cache(tmp_path, fake_embedder), namespace_by_model=False)


def _ll(text, finish="stop"):
    choice = {"index": 0, "message": {"role": "assistant", "content": text}}
    if finish is not None:
        choice["finish_reason"] = finish
    return {"id": "c", "object": "chat.completion", "choices": [choice]}


@pytest.mark.parametrize("finish,stored", [("stop", True), ("length", False), ("content_filter", False),
                                           (None, False)])
def test_litellm_stores_only_a_normal_ending(litellm_cache, finish, stored):
    msgs = [{"role": "user", "content": Q}]
    litellm_cache.set_cache("k", _ll(CUT, finish), messages=msgs)
    assert (litellm_cache.get_cache("k", messages=msgs) is not None) is stored


def test_litellm_wrapped_value_and_plain_string(litellm_cache):
    msgs = [{"role": "user", "content": Q}]
    litellm_cache.set_cache("k", {"timestamp": 1, "response": json.dumps(_ll(CUT, "length"))}, messages=msgs)
    assert litellm_cache.get_cache("k", messages=msgs) is None
    litellm_cache.set_cache("k", "plain text", messages=msgs)     # not a response: nothing to read, stored as before
    assert litellm_cache.get_cache("k", messages=msgs) == "plain text"


def test_litellm_end_to_end_a_finished_mock_response_is_still_cached(tmp_path, fake_embedder):
    litellm = pytest.importorskip("litellm")
    from litellm.caching.caching import Cache as LiteLLMCache
    from sulci.integrations.litellm import SulciLiteLLMCache
    adapter = SulciLiteLLMCache(_cache(tmp_path, fake_embedder), namespace_by_model=False)
    saved = litellm.cache
    try:
        litellm.cache = LiteLLMCache(type="local")
        litellm.cache.cache = adapter
        msgs = [{"role": "user", "content": Q}]
        litellm.completion(model="gpt-4o-mini", messages=msgs, mock_response=FULL, caching=True)
        assert adapter.get_cache("k", messages=msgs) is not None
    finally:
        litellm.cache = saved


# ── D2: LangChain (absence: stored) ───────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def lc(tmp_path, fake_embedder):
    pytest.importorskip("langchain_core")
    from sulci.integrations.langchain import SulciCache
    return SulciCache(backend="sqlite", db_path=str(tmp_path / "lc"), embedding_model=fake_embedder, threshold=0.85,
                      telemetry=False, namespace_by_llm=False)


LLM_STRING = "[('_type', 'fake'), ('stop', None)]"


@pytest.mark.parametrize("info,stored", [({"finish_reason": "length"}, False), ({"finish_reason": "stop"}, True),
                                         ({"done_reason": "length"}, False), (None, True)])
def test_langchain_completion_generation(lc, info, stored):
    from langchain_core.outputs import Generation
    lc.update(Q, LLM_STRING, [Generation(text=CUT, generation_info=info)])
    assert (lc.lookup(Q, LLM_STRING) is not None) is stored


@pytest.mark.parametrize("meta,stored", [({"stop_reason": "max_tokens"}, False), ({"finish_reason": "length"}, False),
                                         ({"stop_reason": "end_turn"}, True), ({"model_name": "m"}, True), ({}, True)])
def test_langchain_chat_generation(lc, meta, stored):
    from langchain_core.load import dumps
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration
    prompt = dumps([HumanMessage(content=Q)])
    lc.update(prompt, LLM_STRING, [ChatGeneration(message=AIMessage(content=CUT, response_metadata=meta))])
    assert (lc.lookup(prompt, LLM_STRING) is not None) is stored


# ── D2: LlamaIndex (absence: stored) ──────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def li(tmp_path, fake_embedder):
    if sys.version_info < (3, 10):
        pytest.skip("sulci[llamaindex] requires Python 3.10+")
    pytest.importorskip("llama_index.core")
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata, MessageRole
    from llama_index.core.llms import CustomLLM
    from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
    from sulci.integrations.llamaindex import SulciCacheLLM

    class FakeLLM(CustomLLM):
        raw: object = None
        calls: int = 0

        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(model_name="fake")

        @llm_completion_callback()
        def complete(self, prompt, formatted=False, **kw):
            self.calls += 1
            return CompletionResponse(text=CUT, raw=self.raw)

        @llm_completion_callback()
        def stream_complete(self, prompt, formatted=False, **kw):
            yield self.complete(prompt)

        @llm_chat_callback()
        def chat(self, messages, **kw):
            self.calls += 1
            return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=CUT), raw=self.raw)

        @llm_chat_callback()
        def stream_chat(self, messages, **kw):
            yield self.chat(messages)

    def make(raw):
        fake = FakeLLM(raw=raw)
        w = SulciCacheLLM(llm=fake)
        w._sulci_cache = _cache(tmp_path, fake_embedder)
        return w, fake, (lambda q: ChatMessage(role=MessageRole.USER, content=q))
    return make


@pytest.mark.parametrize("raw,stored", [({"choices": [{"finish_reason": "length"}]}, False),
                                        ({"stop_reason": "max_tokens"}, False),
                                        ({"stop_reason": "end_turn"}, True), (None, True)])
def test_llamaindex_complete_and_chat(li, raw, stored):
    w, fake, U = li(raw)
    w.complete(Q)
    w.complete(Q)
    assert fake.calls == (1 if stored else 2)
    w.chat([U("How do I rotate an API key?")])
    w.chat([U("How do I rotate an API key?")])
    assert fake.calls == (2 if stored else 4)
