# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0086: sulci-proxy keeps conversations and users apart, with or without headers.

Before oss-0086 the proxy keyed a request on its last user message alone: a chat app that only set a base URL was
served another conversation's follow-up answer, and one user's answer under another user's system prompt (findings
of 2026-12-13; F1 and F2 of 2026-10-30). These tests are that reproduction, and each rule of sulci.chat_rules as the
proxy applies it. Offline: the fake embedder, a mock upstream that answers with the conversation it was sent.
"""
import json

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from sulci import Cache  # noqa: E402
from sulci.proxy.app import build_app  # noqa: E402


class Upstream:
    def __init__(self, reply=None):
        self.calls = 0
        self.reply = reply

    def handler(self, req):
        self.calls += 1
        body = json.loads(req.content)
        if req.url.path.endswith("/messages"):
            text = self.reply or "ANSWER: " + " | ".join(
                m["content"] if isinstance(m["content"], str) else "[blocks]" for m in body["messages"])
            return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                                             "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": 1, "output_tokens": 1}})
        text = self.reply or "ANSWER: " + " | ".join(
            str(m.get("content")) for m in body["messages"] if m["role"] != "system")
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"],
                                         "choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": text}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


@pytest.fixture
def proxy(tmp_path, fake_embedder):
    def make(reply=None, cache=None, **kw):
        up = Upstream(reply)
        client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
        if cache is None:
            app = build_app(client=client, backend="sqlite", db_path=str(tmp_path / "db"),
                            embedding_model=fake_embedder, threshold=0.85, **kw)
        else:
            app = build_app(cache, client=client, **kw)
        return TestClient(app), up
    return make


def chat(c, messages, system=None, headers=None, **body):
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    r = c.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": msgs, **body},
               headers={"authorization": "Bearer sk-x", **(headers or {})})
    return r.headers.get("x-sulci-cache"), r.headers.get("x-sulci-reason"), r.json()["choices"][0]["message"]["content"]


U = lambda t: {"role": "user", "content": t}          # noqa: E731
A = lambda t: {"role": "assistant", "content": t}     # noqa: E731


# ── the 12-13 reproduction ───────────────────────────────────────────────────────────────────────────────────────────

def test_another_conversations_follow_up_is_not_served(proxy):
    c, up = proxy()
    label, why, _ = chat(c, [U("My printer shows error E42"), A("..."), U("How do I fix it?")])
    assert (label, why) == ("miss-followup", "not_first_turn")
    label, _, text = chat(c, [U("My VPN will not connect"), A("..."), U("How do I fix it?")])
    assert label == "miss-followup" and "VPN" in text and up.calls == 2


def test_one_users_answer_is_not_served_under_another_users_system_prompt(proxy):
    c, _ = proxy()
    chat(c, [U("What plan am I on?")], system="You help Alice (customer 1001).")
    label, _, text = chat(c, [U("What plan am I on?")], system="You help Bob (customer 2002).")
    assert label == "miss" and "Alice" not in text
    assert chat(c, [U("What plan am I on?")], system="You help Alice (customer 1001).")[0] == "hit"


def test_a_question_about_ones_own_record_is_never_cached(proxy):
    c, up = proxy()
    for _ in range(2):
        label, why, _ = chat(c, [U("What is my account balance?")])
        assert (label, why) == ("bypass", "record_or_now")
    assert up.calls == 2


def test_personal_details_in_the_system_prompt_are_never_cached(proxy):
    c, _ = proxy()
    label, why, _ = chat(c, [U("How do I reset my password?")], system="The user is jane.doe@example.com")
    assert (label, why) == ("bypass", "context_email")


# ── F1: the tool loop ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_tool_loops_final_answer_is_not_stored_under_the_question(proxy):
    c, up = proxy()
    loop = [U("What's the refund status of order 812?"),
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t", "type": "function",
                                                                    "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t", "content": "refunded"}]
    assert chat(c, loop)[0] == "miss-followup"
    assert chat(c, [U("What's the refund status of order 812?")])[0] == "bypass"   # a record: never cached anyway
    assert chat(c, [U("How do I request a refund?"), A("x"), {"role": "tool", "tool_call_id": "t", "content": "y"},
                    U("How do I request a refund?")])[0] == "miss-followup"
    assert chat(c, [U("How do I request a refund?")])[0] == "miss"                  # the loop stored nothing
    assert up.calls == 4


def test_a_request_offering_tools_is_never_cached(proxy):
    c, _ = proxy()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    assert chat(c, [U("How do I reset my password?")], tools=tools)[:2] == ("bypass", "tools")


# ── F2: what the answer depends on besides the question ─────────────────────────────────────────────────────────────

def test_sampling_settings_share_and_answer_shaping_settings_do_not(proxy):
    c, _ = proxy()
    chat(c, [U("How do I reset my password?")], temperature=0.2)
    assert chat(c, [U("How do I reset my password?")], temperature=0.9)[0] == "hit"
    assert chat(c, [U("How do I reset my password?")], response_format={"type": "json_object"})[0] == "miss"


def test_a_single_turn_request_with_no_system_prompt_keys_as_in_1_9_0(tmp_path, fake_embedder, proxy):
    """No system prompt, no answer-shaping field: the scope is the 1.9.0 one (model only), so a cache written by
    1.9.0 keeps serving after the upgrade."""
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "old"), embedding_model=fake_embedder, threshold=0.85)
    cache.set("How do I reset my password?", "Use the sign-in page.", tenant_id="gpt-4o-mini")
    c, up = proxy(cache=cache)
    label, _, text = chat(c, [U("How do I reset my password?")], max_tokens=300)
    assert (label, text, up.calls) == ("hit", "Use the sign-in page.", 0)


# ── the per-user header ──────────────────────────────────────────────────────────────────────────────────────────────

def test_users_never_share_with_the_header(proxy):
    c, _ = proxy()
    chat(c, [U("Which laptop model should I order?")], headers={"x-sulci-user-id": "alice"})
    assert chat(c, [U("Which laptop model should I order?")], headers={"x-sulci-user-id": "bob"})[0] == "miss"
    assert chat(c, [U("Which laptop model should I order?")], headers={"x-sulci-user-id": "alice"})[0] == "hit"
    assert chat(c, [U("Which laptop model should I order?")])[0] == "miss"      # the shared area is separate


def test_the_header_is_refused_by_a_cache_that_is_not_personalized(tmp_path, fake_embedder, proxy):
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "np"), embedding_model=fake_embedder)
    c, up = proxy(cache=cache)
    r = c.post("/v1/chat/completions", json={"model": "m", "messages": [U("hi there friend")]},
               headers={"x-sulci-user-id": "alice"})
    assert r.status_code == 400 and r.headers["x-sulci-cache"] == "refused" and up.calls == 0
    assert r.json()["error"]["code"] == "sulci_user_unsupported"


def test_the_header_is_not_forwarded_upstream(proxy):
    seen = {}
    c, up = proxy()
    orig = up.handler
    up.handler = lambda req: (seen.update(dict(req.headers)), orig(req))[1]
    c.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(up.handler))
    chat(c, [U("How do I reset my password?")], headers={"x-sulci-user-id": "alice"})
    assert not any(k.lower().startswith("x-sulci-") for k in seen)


# ── the store rules ──────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply,why", [("Sorry, I can't help with that.", "refusal"),
                                       ("Restart it to clear E42.", "identifier_guard"),
                                       ("Email help@example.com to reset it.", "answer_email")])
def test_answers_that_must_not_be_shared_are_not_stored(proxy, reply, why):
    c, up = proxy(reply=reply)
    assert chat(c, [U("How do I reset my password?")])[:2] == ("miss-uncacheable", why)
    assert chat(c, [U("How do I reset my password?")])[0] == "miss-uncacheable" and up.calls == 2


def test_a_hit_naming_other_identifiers_is_turned_away(tmp_path, fake_embedder, proxy):
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "ids"), embedding_model=fake_embedder, threshold=0.0,
                  personalized=True)
    cache.set("What does error E42 mean?", "E42 means the tray is empty.", tenant_id="gpt-4o-mini")
    c, up = proxy(cache=cache)
    label, _, text = chat(c, [U("What does error E24 mean?")])
    assert label != "hit" and "E42" not in text and up.calls == 1


class _OneMeaning:
    """Every text embeds the same: two questions that differ only in a number score 0.96-0.99 with MiniLM."""
    dimension = 4

    def embed(self, text):
        return [1.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("stored,answer,asked", [
    ("Is 1,000 mg of paracetamol safe?", "Yes, 1,000 mg is a usual dose.", "Is 2,000 mg of paracetamol safe?"),
    ("Can I return shoes after 30 days?", "Yes, within 30 days.", "Can I return shoes after 90 days?"),
    ("Is the desk open at 9 am?", "Yes, it opens at 9 am.", "Is the desk open at 11 pm?"),             # oss-0112
    ("Does delivery take 5 days?", "Yes, 5 days.", "Does delivery take 5 business days?")])
def test_another_quantitys_answer_is_turned_away(tmp_path, proxy, stored, answer, asked):
    """oss-0110, oss-0112: through 1.17.1 (clock times and business days: 1.17.2) the second question was served the first one's answer."""
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "q"), embedding_model=_OneMeaning(), threshold=0.85)
    c, up = proxy(reply=answer, cache=cache)
    assert chat(c, [U(stored)])[0] == "miss" and chat(c, [U(stored)])[0] == "hit"       # the right one still hits
    assert chat(c, [U(asked)])[0] != "hit" and up.calls == 2


# ── sessions (D3), standalone, the managed backend (D2), Anthropic ───────────────────────────────────────────────────

def test_with_a_session_header_the_library_session_rules_apply(proxy):
    c, _ = proxy(context_window=4, context_threshold=0.80)          # as `sulci-proxy` builds a local Cache
    h = {"x-sulci-session-id": "conv-1"}
    assert chat(c, [U("How do I reset my password?")], headers=h)[0] == "miss"
    label, why, _ = chat(c, [U("How do I reset my password?"), A("..."), U("How do I add a printer?")], headers=h)
    assert (label, why) == ("miss-followup", "context_dependent")       # looked up, not stored (sulci 1.1.1)
    assert chat(c, [U("How do I reset my password?"), A("..."), U("Does that take long?")],
                headers=h)[:2] == ("miss-followup", "followup_words")


def test_standalone_lifts_the_first_turn_rules_only(proxy):
    c, _ = proxy()
    h = {"x-sulci-standalone": "true"}
    assert chat(c, [U("x"), A("y"), U("How do I reset an Outlook password?")], headers=h)[0] == "miss"
    assert chat(c, [U("How do I reset an Outlook password?")])[0] == "hit"
    assert chat(c, [U("x"), A("y"), U("Where is my order?")], headers=h)[:2] == ("bypass", "record_or_now")


def test_on_the_managed_backend_a_system_prompt_is_not_cached(proxy, monkeypatch):
    c, up = proxy()
    sulci_cache = c.app.state.cache
    calls = []
    monkeypatch.setattr(sulci_cache, "get", lambda *a, **k: calls.append(k) or (None, 0.0, 0))
    # Rebuild as managed: the decision reads the flag captured at build time.
    import sulci.proxy.app as appmod
    monkeypatch.setattr(sulci_cache, "_is_remote_transport", True, raising=False)
    c2 = TestClient(appmod.build_app(sulci_cache, client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler)),
                                     share_across_models=True))
    assert chat(c2, [U("How do I reset my password?")], system="You are Acme's help desk.")[:2] == \
        ("bypass", "fingerprint_on_managed")
    assert calls == []


def test_anthropic_messages_follow_the_same_rules(proxy):
    c, _ = proxy()

    def msg(messages, system=None):
        body = {"model": "claude-haiku-5-5", "max_tokens": 300, "messages": messages}
        if system:
            body["system"] = system
        r = c.post("/v1/messages", json=body, headers={"x-api-key": "k"})
        return r.headers.get("x-sulci-cache"), r.headers.get("x-sulci-reason")

    assert msg([U("How do I reset my password?")]) == ("miss", None)
    assert msg([U("How do I reset my password?")])[0] == "hit"                    # max_tokens is not in the scope
    assert msg([U("How do I reset my password?")], system="Answer as Acme staff.")[0] == "miss"
    tool_result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}
    assert msg([U("How do I reset my password?"),
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]},
                tool_result]) == ("miss-followup", "not_first_turn")
