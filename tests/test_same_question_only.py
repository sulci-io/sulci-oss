# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0113 (1.18.0): an answer the identifier guard turns away only for an amount or a clock time is kept for its own
question, through sulci-proxy and the LangChain, LiteLLM and LlamaIndex adapters. Offline: stub upstreams and embedders.
The case tables are sulci-platform's (0792, gateway/tests/test_same_question.py)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from sulci import Cache
from sulci import _same_question as S

Q, A = "How do I bake bread?", "Bake at 450\u00b0F with 500g of flour."
NEAR = "How do I bake rye bread?"


class Same:
    """Every text gets the same vector but for a nudge, so each question is a near-perfect match for every other."""
    dimension = 384

    def embed(self, text):
        v = [1.0] + [b / 255 * 0.05 for b in hashlib.sha256(text.encode()).digest()[:7]]
        n = sum(x * x for x in v) ** 0.5
        return [x / n for x in v] + [0.0] * 376

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]


def new_cache(tmp_path, **kw):
    return Cache(backend="sqlite", db_path=str(tmp_path / "c"), embedding_model=Same(), threshold=0.85, telemetry=False, **kw)


# ── the rule ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("same", ["how do i bake bread?", "  How do I\nbake   bread? ", "HOW DO I BAKE BREAD?"])
def test_capitals_and_spacing_are_the_same_question(same):
    assert S.question_key(same) == S.question_key(Q)


@pytest.mark.parametrize("other", ["How do I bake bread", NEAR, "What is the best way to bake bread?", ""])
def test_any_other_wording_is_not(other):
    assert S.question_key(other) != S.question_key(Q)


@pytest.mark.parametrize("a,b", [("How do I convert mW to MW?", "How do I convert MW to mW?"),
                                 ("Is Mbps bigger than MBps?", "Is MBps bigger than Mbps?"),
                                 ("Is Mb/s the same as MB/s?", "Is MB/s the same as Mb/s?"),
                                 ("Is five Mbps enough?", "Is five MBps enough?"), ("Is it an Mg dose?", "Is it an mg dose?")])
def test_capitals_that_carry_meaning_make_two_questions(a, b):
    assert S.question_key(a) != S.question_key(b)


@pytest.mark.parametrize("q,a,kept", [
    (Q, A, True), ("Can I upload a 25 MB file?", "Yes.", True), ("Can I upload a 250 MB file?", "Yes.", True),
    ("Is a $5,200 laptop covered?", "Up to $1,200.", True), ("Is there a 9:30 train?", "Take the 10:45.", True),
    ("Give me a strong password", "Xk9mP2vLq7", False), ("Generate a ticket number", "48213", False),
    ("Pick a random number", "The number is 7319.", False), (Q, "At 450\u00b0F it shows F21.", False),
    ("What does error E24 mean?", "E42 means a dirty lens.", False), ("What does error 404 mean?", "Not found.", False),
    ("When was it built?", "In 1998, at a cost of $2,000.", False),
    (Q, "Bake at **350-400\u00b0F** (175 \u00b0C), or 350\u00b0F/175\u00b0C in a fan oven, for 1.5 hours.", True),
    (Q, "Use 1,000 g of flour. It costs $1,200/month, about 100%.", True), (Q, "Take 250-gram loaves.", True),
    ("How long is the walk?", "About 2,400 steps, or 120 minutes; 100 km/h by car.", False),       # steps: not a unit
    # 0792's review: a code beside an amount, or joined to a sign, is not an amount
    (Q, "OTP: 482913\n\n10 minutes until it expires.", False), (Q, "Ticket 48213, 24 hours to reply", False),
    (Q, "482913 - 10 minutes", False), (Q, "482913 or 10 minutes", False), (Q, "Order 48213, 77120, 5 days", False),
    (Q, "Mountain$4821River", False), (Q, "Blue$4821!", False), (Q, "kfjw$83921", False), (Q, "\u00a373921kVw", False),
    (Q, "tR!48213%x", False), (Q, "SAVE-7731% off", False), (Q, "4829 C", False), (Q, "hunter-2026%", False),
    (Q, "Room 301 am", False), (Q, "9:30-A7", False), (Q, "TKT-48213\n24 hours", False),
    (Q, "Error E 240 times out: clean the lens.", False), (Q, "It is 482913F", False), (Q, "482913v", False),
    ("What is a good door passcode?", "4821g", False), ("I'd like a coupon", "$482", False),
    (Q, "150 \u20ac, or US$150, or USD 150.", True), (Q, "Bake at 450 F, or 350\u00b0F-375\u00b0F, or 230C/210C.", True),
    (Q, "|Flour|500 g|\n|Pro|$149|\n`350 ml`, 250ml+, <500 g", True),
    ("How do I pick a mattress?", "Budget about $450.", True), ("Do I need a ticket for the museum?", "It is $150.", True),
    ("Generate a price", "$48,213", False), ("Give me a promo code", "250 kg", False), ("Pick a number", "$731", False)])
def test_only_amounts_and_times_are_kept(q, a, kept):
    assert S.may_be_kept(q, a) is kept


def test_the_cases_shared_with_sulci_cloud():
    """oss-0115: sulci-platform's gateway/app/services/same_question.py and this module are two copies of one rule. Both
    repos hold the same file of cases, so a change on one side alone fails there. sulci-platform writes it."""
    data = json.loads((Path(__file__).parent / "fixtures" / "same_question_parity.json").read_text(encoding="utf-8"))
    assert len(data["keys"]) > 1000 and len(data["kept"]) > 3000 and 1000 < sum(k for *_, k in data["kept"]) < 2000
    assert [q for q, key in data["keys"] if S.question_key(q)[:16] != key] == []
    assert [(q, a) for q, a, kept in data["kept"] if S.may_be_kept(q, a) is not kept] == []


@pytest.mark.parametrize("a,b,same", [("Is it open?", "is it open?", True), ("How do I bake Bread?", "How do I bake bread?", True),
                                      ("Is Rye nice?", "is rye nice?", True), ("MW or kW?", "mw or kW?", False),
                                      ("Is plan 5 for IT staff?", "Is Plan 5 for IT staff?", False)])
def test_which_capitals_count(a, b, same):
    assert (S.question_key(a) == S.question_key(b)) is same


# ── the cache ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_kept_answer_is_in_a_scope_only_its_question_reads(tmp_path):
    c = new_cache(tmp_path)
    may, own = S.how_to_store(c, Q, A)
    assert may and own
    c._set(Q, A, own_scope=own)
    yes = lambda _r: True                                                          # noqa: E731
    assert c.get(Q)[0] is None and c.get(NEAR)[0] is None                          # a plain lookup never finds it
    assert S.lookup(c, NEAR, yes)[0] is None and S.lookup(c, Q, yes, tenant_id="t")[0] is None
    assert S.lookup(c, Q.lower(), yes)[0] == A
    st = c.stats()
    assert (st["hits"], st["misses"]) == (1, 4)                                    # one lookup counts once


@pytest.mark.parametrize("backend,module", [("qdrant", "qdrant_client"), ("faiss", "faiss"), ("chroma", "chromadb")])
def test_the_other_local_backends_keep_it_apart_too(tmp_path, backend, module):
    pytest.importorskip(module)
    c = Cache(backend=backend, db_path=str(tmp_path / "b"), embedding_model=Same(), threshold=0.85, telemetry=False)
    c._set(Q, A, own_scope=S.own_scope(None, Q))
    assert c.get(Q)[0] is None and S.lookup(c, NEAR, lambda r: True)[0] is None
    assert S.lookup(c, Q, lambda r: True)[0] == A


def test_which_answers_get_a_scope_of_their_own(tmp_path):
    """oss-0115: nothing failed when one of these conditions was changed."""
    assert S.own_scope(None, Q) == f"q{S.question_key(Q)}" and S.own_scope("t", Q) == f"t::q{S.question_key(Q)}"
    c = new_cache(tmp_path)
    assert S.how_to_store(c, Q, "In a hot oven.") == (True, None), "an answer the guard lets through is for every question"
    assert S.how_to_store(c, Q, A, tenant_id="t") == (True, S.own_scope("t", Q))

    class Own(Cache):
        def set(self, *a, **kw):
            return super().set(*a, **kw)
    mine = Own(backend="sqlite", db_path=str(tmp_path / "own"), embedding_model=Same(), telemetry=False)
    assert S.how_to_store(mine, Q, A) == (False, None), "a set of the caller's own does not know the scope"
    replaced = new_cache(tmp_path)
    replaced.set = lambda *a, **kw: None
    assert S.how_to_store(replaced, Q, A) == (False, None)
    c._is_remote_transport = True
    assert S.how_to_store(c, Q, A) == (False, None), "nor does the managed backend"


def test_it_hides_no_other_answer_and_the_events_name_the_callers_scope(tmp_path):
    seen = []

    class Sink:
        def emit(self, e):
            seen.append(e)
    c = new_cache(tmp_path, event_sink=Sink())
    c._set(Q, A, tenant_id="t", own_scope=S.own_scope("t", Q))
    c.set("How do I bake a loaf?", "Knead, rest and bake until golden.", tenant_id="t")
    assert S.lookup(c, NEAR, lambda r: "450" not in r, tenant_id="t")[0].startswith("Knead")
    assert S.lookup(c, Q, lambda r: False, tenant_id="t")[0] == A                  # the shared answer turned away, its own not
    assert [e.event_type for e in seen] == ["set", "set", "hit", "hit"] and {e.tenant_id for e in seen} == {"t"}
    assert not seen[-1].metadata.get("refused")


def test_an_expired_kept_answer_is_not_served(tmp_path, monkeypatch):
    c = new_cache(tmp_path, ttl_seconds=60)
    c._set(Q, A, own_scope=S.own_scope(None, Q))
    import sulci.core as core
    real = core.time.time
    monkeypatch.setattr(core.time, "time", lambda: real() + 61)
    assert S.lookup(c, Q, lambda r: True)[0] is None


def test_a_lookup_blended_with_a_conversation_does_not_read_it(tmp_path):
    c = new_cache(tmp_path, context_window=4, context_threshold=0.5)
    c._set(Q, A, own_scope=S.own_scope(None, Q))
    c.set("My oven is small.", "Noted.", session_id="s")
    assert S.lookup(c, Q, lambda r: "450" in r, session_id="s")[::2] == (None, 2)
    assert S.lookup(c, Q, lambda r: "450" in r)[0] == A


def test_a_users_refused_hit_is_still_a_miss_everywhere(tmp_path):
    """The review: without accept= the turned-away answer was counted as a hit and recorded in the conversation."""
    seen = []

    class Sink:
        def emit(self, e):
            seen.append(e)
    c = new_cache(tmp_path, personalized=True, event_sink=Sink())
    c.set("What does error E24 mean?", "E24 is a drain fault.", user_id="u")
    assert S.lookup(c, "What does error E42 mean?", lambda r: "E42" in r, user_id="u", session_id="s")[0] is None
    assert (c.stats()["hits"], c.stats()["misses"]) == (0, 1)
    assert seen[-1].event_type == "miss" and seen[-1].metadata.get("refused")
    c.set("What does error E42 mean?", "E42 is a lens fault.", user_id="u", session_id="s")
    assert S.lookup(c, "What does error E42 mean?", lambda r: "E42" in r, user_id="u")[0] == "E42 is a lens fault."


def test_a_backend_that_does_not_keep_tenants_apart_keeps_nothing(tmp_path):
    c = new_cache(tmp_path)
    real = c._backend

    class Loose:
        def search(self, embedding, threshold, *, tenant_id=None, user_id=None, now=None):
            return real.search(embedding, threshold, now=now)

        def store(self, **kw):
            real.store(**{**kw, "tenant_id": None})
    c._backend = Loose()
    c.set("What does error E24 mean?", "E24 is a drain fault.")
    assert S.how_to_store(c, Q, A) == (False, None)
    assert S.lookup(c, "What does error E42 mean?", lambda r: "E42" in r)[0] is None
    Loose.ENFORCES_TENANT_ISOLATION = True                                         # and one that says so, wrongly
    Loose.search_match = lambda self, embedding, threshold, **kw: (
        *self.search(embedding, threshold, **kw), "What does error E24 mean?")
    assert S.lookup(c, "What does error E42 mean?", lambda r: "E42" in r)[0] is None


def test_a_failing_second_search_is_a_counted_miss(tmp_path):
    c = new_cache(tmp_path)
    real, calls = c._backend.search, []

    def search(*a, **kw):
        calls.append(kw["tenant_id"])
        if kw["tenant_id"]:
            raise OSError("gone")
        return real(*a, **kw)
    c._backend.search = search
    assert S.lookup(c, Q, lambda r: True)[0] is None and len(calls) == 2
    assert (c.stats()["hits"], c.stats()["misses"]) == (0, 1)
    assert S.lookup(c, "Generate a price", lambda r: True)[0] is None and len(calls) == 3    # nothing is ever kept for it


def test_replaced_methods_still_run(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    m = MagicMock(spec=Cache)
    m.get.return_value = ("Yes.", 0.9, 0)
    assert S.lookup(m, Q, lambda r: True)[0] == "Yes." and S.how_to_store(m, Q, A) == (False, None)
    c, real, calls = new_cache(tmp_path), Cache.get, []

    def traced(self, *a, **kw):
        calls.append(a)
        return real(self, *a, **kw)
    monkeypatch.setattr(Cache, "get", traced)
    S.lookup(c, Q, lambda r: True)
    assert len(calls) == 1 and S.how_to_store(c, Q, A) == (False, None)
    c.set("Is it open?", "Yes.")
    monkeypatch.setattr(Cache, "get", lambda self, query, tenant_id=None: real(self, query, tenant_id=tenant_id))
    assert S.lookup(c, "Is it open?", lambda r: True)[0] == "Yes."                  # one that does not take accept=
    assert S.lookup(c, "Is it open?", lambda r: False)[0] is None


def test_nothing_is_kept_for_a_user_or_a_replaced_cache(tmp_path):
    """delete_user erases by tenant and user, so an entry in another scope would survive it."""
    c = new_cache(tmp_path, personalized=True)
    assert S.how_to_store(c, Q, A, user_id="u1") == (False, None)

    class Audited(Cache):
        def set(self, *a, **k):
            return super().set(*a, **k)
    d = Audited(backend="sqlite", db_path=str(tmp_path / "d"), embedding_model=Same(), telemetry=False)
    assert S.how_to_store(d, Q, A) == (False, None) and S.how_to_store(object(), Q, A) == (False, None)
    d.set(Q, A)
    assert S.lookup(d, Q, lambda r: False)[0] is None and S.lookup(d, Q, lambda r: True)[0] == A


# ── sulci-proxy ──────────────────────────────────────────────────────────────────────────────────────────────────────
CASES = [(Q, A, NEAR), ("Can I upload a 25 MB file?", "Yes, you can.", "Can I upload a 50 MB file?"),
         ("Is the desk open at 5pm?", "It closes at 7pm.", "Is the desk open at 8pm?")]


@pytest.fixture
def proxy(tmp_path):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from sulci.proxy.app import build_app
    state = {"calls": 0, "reply": "", "cache": None}

    def upstream(req):
        state["calls"] += 1
        body = json.loads(req.content)
        if body.get("stream"):
            chunk = {"id": "x", "object": "chat.completion.chunk", "model": body["model"]}
            parts = [{**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": state["reply"]}, "finish_reason": None}]},
                     {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            data = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data.encode())
        if req.url.path.endswith("/messages"):
            return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                                             "content": [{"type": "text", "text": state["reply"]}], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": 1, "output_tokens": 1}})
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"], "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": state["reply"]}}]})

    def make(**kw):
        state["cache"] = new_cache(tmp_path, personalized=True, **kw)
        app = build_app(state["cache"], client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
        client = TestClient(app)

        def ask(q, reply="Here is another answer.", path="/v1/chat/completions", headers=None, system=None, **body):
            state["reply"] = reply
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
            r = client.post(path, json={"model": "gpt-4o-mini", "messages": msgs, "max_tokens": 99, **body},
                            headers={"authorization": "Bearer sk-x", **(headers or {})})
            return r.headers.get("x-sulci-cache"), r.text, r.headers
        return ask, state
    return make


@pytest.mark.parametrize("q,answer,other", CASES)
@pytest.mark.parametrize("system", [None, "You are a kind helper."])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_the_proxy_keeps_an_answer_for_its_own_question_only(proxy, q, answer, other, system, path):
    if system and path.endswith("messages"):
        pytest.skip("Anthropic's system prompt is not a message")
    ask, state = proxy()
    assert ask(q, answer, path, system=system)[0] == "miss"
    label, text, _ = ask(q, path=path, system=system)
    assert label == "hit" and json.dumps(answer)[1:-1] in json.dumps(json.loads(text)) and state["calls"] == 1
    assert ask(other, path=path, system=system)[0] == "miss" and state["calls"] == 2
    assert ask(q, path=path, system="Another prompt.")[0] == "miss" or path.endswith("messages")


def test_the_proxys_streams_share_it(proxy):
    ask, state = proxy()
    assert ask(Q, "Bake at 450 degrees, or 475 \u00b0F.", stream=True)[0] == "miss"      # "450 degrees" and an amount
    assert ask(Q, "x", stream=True)[0] == "hit" and ask(Q, "x")[0] == "hit" and state["calls"] == 1


@pytest.mark.parametrize("q,answer,extra", [
    ("Generate a login code", "OTP: 482913\n\n10 minutes until it expires.", {}),
    ("Give me a strong password", "Try Xk9mP2vLq7.", {}), (Q, "At 450\u00b0F it shows F21.", {})])
def test_the_proxy_still_never_stores_a_code(proxy, q, answer, extra):
    ask, state = proxy()
    for _ in range(2):
        label, _, headers = ask(q, answer, **extra)
        assert label == "miss-uncacheable" and headers["x-sulci-reason"] == "identifier_guard"
    assert state["calls"] == 2


def test_the_proxy_keeps_nothing_for_a_named_user_and_erasure_stays_complete(proxy):
    ask, state = proxy()
    assert ask(Q, A, headers={"x-sulci-user-id": "u1"})[0] == "miss-uncacheable"
    assert state["cache"].delete_user("u1")["entries"] == 0


def test_an_observing_proxy_would_hit_and_pairs_the_answers(proxy, tmp_path):
    ask, state = proxy(observe=True, observe_path=str(tmp_path / "o.db"))
    assert ask(Q, A)[2]["x-sulci-observe"] == "would-miss"
    label, text, headers = ask(Q, "Fresh.")
    assert label == "miss" and headers["x-sulci-observe"] == "would-hit" and "Fresh." in text
    import sqlite3
    path = state["cache"]._observer.path
    rows = sqlite3.connect(path).execute("SELECT question, cached, fresh FROM observe_pairs").fetchall()
    assert rows == [(Q, A, "Fresh.")]
    assert ask(NEAR, "Rye.")[2]["x-sulci-observe"] == "would-miss"


# ── the adapters ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("q,answer,other", CASES)
def test_langchain(tmp_path, q, answer, other):
    pytest.importorskip("langchain_core")
    from langchain_core.load import dumps
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import Generation
    from sulci.integrations.langchain import SulciCache
    c = SulciCache(backend="sqlite", db_path=str(tmp_path / "lc"), embedding_model=Same(), threshold=0.85, telemetry=False,
                   namespace_by_llm=False)
    llm = "[('_type', 'fake'), ('stop', None)]"
    p = lambda t: dumps([HumanMessage(content=t)])                                 # noqa: E731
    c.update(p(q), llm, [Generation(text=answer)])
    assert c.lookup(p(q), llm)[0].text == answer and c.lookup(p(other), llm) is None
    assert c._default_cache.get(q)[0] is None


@pytest.mark.parametrize("q,answer,other", CASES)
def test_litellm(tmp_path, q, answer, other):
    ll = pytest.importorskip("sulci.integrations.litellm", reason="litellm not installed")
    a = ll.SulciLiteLLMCache(new_cache(tmp_path, personalized=True), namespace_by_model=False)
    value = {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
    m = lambda t: [{"role": "user", "content": t}]                                 # noqa: E731
    a.set_cache("k", value, messages=m(q))
    assert a.get_cache("k", messages=m(q)) == value and a.get_cache("k", messages=m(other)) is None


@pytest.mark.parametrize("q,answer,other", CASES)
def test_llamaindex(tmp_path, q, answer, other):
    if sys.version_info < (3, 10):
        pytest.skip("sulci[llamaindex] requires Python 3.10+")
    pytest.importorskip("llama_index.core")
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata, MessageRole
    from llama_index.core.llms import CustomLLM
    from sulci.integrations.llamaindex import SulciCacheLLM

    class Fixed(CustomLLM):
        reply: str = ""
        calls: int = 0

        @property
        def metadata(self):
            return LLMMetadata(model_name="fixed")

        def complete(self, prompt, formatted=False, **kw):
            return CompletionResponse(text=self.reply)

        def stream_complete(self, prompt, formatted=False, **kw):
            yield self.complete(prompt)

        def chat(self, messages, **kw):
            self.calls += 1
            return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self.reply))
    llm = Fixed(reply=answer)
    w = SulciCacheLLM(llm=llm)
    w._sulci_cache = new_cache(tmp_path)
    ask = lambda t: w.chat([ChatMessage(role=MessageRole.USER, content=t)]).message.content   # noqa: E731
    assert ask(q) == answer
    llm.reply = "Here is another answer."
    assert ask(q) == answer and llm.calls == 1
    assert ask(other) == "Here is another answer." and llm.calls == 2
