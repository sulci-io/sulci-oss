# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0088: SulciLiteLLMCache applies the hosted chat route's rules, as sulci-proxy and the LlamaIndex adapter do.

Before oss-0088 the adapter embedded every message's content joined, so one user's answer was served under another
user's system prompt (M1, 2026-12-13: 0.88-0.97 with MiniLM) and a conversation's follow-up could be served another's.
And with the default namespace_by_model=True a SYNC litellm.completion was never served at all: LiteLLM passes the model
to the store but not to a sync lookup (litellm 1.96.2, Cache._get_safe_cache_lookup_kwargs). Offline: fake embedder,
LiteLLM's own mock_response for the end-to-end tests.
"""
from __future__ import annotations

import pytest

from sulci import Cache

ll = pytest.importorskip("sulci.integrations.litellm", reason="litellm not installed")
from sulci.integrations.litellm import SulciLiteLLMCache  # noqa: E402

S = lambda t: {"role": "system", "content": t}      # noqa: E731
U = lambda t: {"role": "user", "content": t}        # noqa: E731
A = lambda t: {"role": "assistant", "content": t}   # noqa: E731
ALICE = "You are the billing assistant for Alice Moreau, account 1182, on the Pro plan."
BOB = "You are the billing assistant for Bob Tanaka, account 2291, on the Business plan."


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}   # oss-0090


@pytest.fixture
def make(tmp_path, fake_embedder):
    def build(personalized=True, **kw):
        cache = Cache(backend="sqlite", db_path=str(tmp_path / f"ll-{personalized}-{len(kw)}"),
                      embedding_model=fake_embedder, threshold=0.85, telemetry=False, personalized=personalized)
        return SulciLiteLLMCache(cache, namespace_by_model=False, **kw)
    return build


def test_a_system_prompt_is_part_of_the_scope(make):
    a = make()
    a.set_cache("k", answer("You are on the Pro plan."), messages=[S(ALICE), U("What plan am I on?")])
    assert a.get_cache("k", messages=[S(ALICE), U("What plan am I on?")]) is not None
    assert a.get_cache("k", messages=[S(BOB), U("What plan am I on?")]) is None
    assert a.get_cache("k", messages=[U("What plan am I on?")]) is None


def test_another_conversations_follow_up_is_not_served(make):
    a = make()
    convo = [U("My export job keeps failing."), A("Which error do you see?"), U("How do I fix it?")]
    a.set_cache("k", answer("Restart the export worker."), messages=convo)
    other = [U("My login page is blank."), A("Which browser?"), U("How do I fix it?")]
    assert a.get_cache("k", messages=other) is None
    assert a.get_cache("k", messages=[U("How do I fix it?")]) is None   # follow-up words: never looked up


def test_a_first_question_is_still_cached_and_keyed_on_the_question(make):
    a = make()
    a.set_cache("k", answer("Settings, then API keys."), messages=[U("How do I rotate my API key?")])
    assert a.get_cache("k", messages=[U("How do I rotate my API key?")]) is not None


def test_records_tools_choices_streams_and_refusals_are_not_stored(make):
    a = make()
    a.set_cache("k", answer("It ships Tuesday."), messages=[U("Where is my order?")])
    assert a.get_cache("k", messages=[U("Where is my order?")]) is None
    q = [U("What does the Pro plan include?")]
    a.set_cache("k", answer("Pro includes X."), messages=q, tools=[{"type": "function", "function": {"name": "f"}}])
    a.set_cache("k", answer("Pro includes X."), messages=q, n=2)
    a.set_cache("k", answer("Pro includes X."), messages=q, stream=True)
    a.set_cache("k", answer("I'm sorry, but I can't help with that."), messages=q)
    tool_call = {"choices": [{"message": {"role": "assistant", "content": None,
                                          "tool_calls": [{"id": "1", "type": "function",
                                                          "function": {"name": "f", "arguments": "{}"}}]}}]}
    a.set_cache("k", tool_call, messages=q)
    assert a.get_cache("k", messages=q) is None


def test_an_answer_naming_other_identifiers_is_not_served(make):
    a = make()
    a.set_cache("k", answer("Invoice INV-1001 is paid."), messages=[U("Is invoice INV-1001 paid?")])
    assert a.get_cache("k", messages=[U("Is invoice INV-1002 paid?")]) is None


def test_sulci_user_id_keeps_users_apart(make):
    a = make()
    q = [U("What is my monthly limit?")]
    a.set_cache("k", answer("Ten thousand requests a month."), messages=q, metadata={"sulci_user_id": "alice"})
    assert a.get_cache("k", messages=q, metadata={"sulci_user_id": "alice"}) is not None
    assert a.get_cache("k", messages=q, metadata={"sulci_user_id": "bob"}) is None


def test_sulci_user_id_with_an_unpersonalized_cache_is_not_cached(make):
    a = make(personalized=False)
    q = [U("What is my monthly limit?")]
    a.set_cache("k", answer("Ten thousand requests a month."), messages=q, metadata={"sulci_user_id": "alice"})
    assert a.get_cache("k", messages=q, metadata={"sulci_user_id": "alice"}) is None
    assert a.get_cache("k", messages=q) is None   # and nothing was stored in the shared scope


def test_an_adapter_built_cache_is_personalized(tmp_path, fake_embedder):
    a = SulciLiteLLMCache(backend="sqlite", db_path=str(tmp_path / "built"), embedding_model=fake_embedder,
                          telemetry=False)
    assert a.sulci.personalized is True


def test_on_the_managed_backend_a_system_prompt_is_not_cached(make, monkeypatch):
    a = make()
    monkeypatch.setattr(a.sulci, "_is_remote_transport", True, raising=False)
    key, _scope, reason = a._scope(messages=[S(ALICE), U("What plan am I on?")])
    assert key is None and reason == "fingerprint_on_managed"
    key, _scope, reason = a._scope(messages=[U("What plan am I on?")])
    assert key == "What plan am I on?"


def test_the_model_comes_from_metadata_and_is_said_once(make, caplog):
    a = make()
    a.namespace_by_model = True
    q = [U("What does the Pro plan include?")]
    a.set_cache("k", answer("Pro includes X."), messages=q, model="gpt-4o", metadata={"sulci_model": "gpt-4o"})
    assert a.get_cache("k", messages=q, metadata={"sulci_model": "gpt-4o"}) is not None
    assert a.get_cache("k", messages=q, metadata={"sulci_model": "gpt-4o-mini"}) is None
    with caplog.at_level("WARNING"):
        a.get_cache("k", messages=q)
        a.get_cache("k", messages=q)
    assert sum("shared across models" in r.getMessage() for r in caplog.records) == 1


def test_the_default_install_serves_a_sync_completion(tmp_path, fake_embedder):
    """The regression: with namespace_by_model=True (the default) LiteLLM's sync lookup carries no model, so 1.10.0
    stored under the model and looked up under nothing, and the second call went upstream."""
    import litellm
    previous = getattr(litellm, "cache", None)
    cache = Cache(backend="sqlite", db_path=str(tmp_path / "e2e"), embedding_model=fake_embedder, threshold=0.85,
                  telemetry=False)
    try:
        ll.install(cache)   # namespace_by_model=True
        msgs = [U("How do I rotate my API key?")]
        first = litellm.completion(model="gpt-4o", messages=msgs, mock_response="Settings, then API keys.",
                                   caching=True)
        second = litellm.completion(model="gpt-4o", messages=msgs, mock_response="UPSTREAM AGAIN", caching=True)
        assert first.choices[0].message.content == "Settings, then API keys."
        assert second.choices[0].message.content == "Settings, then API keys."
        bob = litellm.completion(model="gpt-4o", messages=[S(BOB), U("How do I rotate my API key?")],
                                 mock_response="BOB'S ANSWER", caching=True)
        assert bob.choices[0].message.content == "BOB'S ANSWER"
    finally:
        litellm.cache = previous
