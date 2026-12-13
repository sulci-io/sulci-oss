# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0088: SulciCache (LangChain) applies the hosted chat route's rules to chat models, as sulci-proxy does.

A chat model hands the cache `prompt = langchain_core.load.dumps(messages)` (message ids cleared): before oss-0088 that
JSON, system prompt and earlier turns included, was the embedded key, so one user's answer was served under another
user's system prompt (M1, 2026-12-13: 0.90-0.97 with MiniLM on a text form of the key). A completion LLM's plain prompt
keeps its key. Offline: the fake embedder and LangChain's FakeListChatModel.
"""
import pytest

pytest.importorskip("langchain_core")
from langchain_core.globals import get_llm_cache, set_llm_cache  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.load import dumps  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402

from sulci.integrations.langchain import SulciCache  # noqa: E402

ALICE = "You are the billing assistant for Alice Moreau, account 1182, on the Pro plan."
BOB = "You are the billing assistant for Bob Tanaka, account 2291, on the Business plan."
LLM = "[('_type', 'fake'), ('stop', None)]"


@pytest.fixture
def cache(tmp_path, fake_embedder):
    return SulciCache(backend="sqlite", db_path=str(tmp_path / "lc"), embedding_model=fake_embedder, threshold=0.85,
                      telemetry=False, namespace_by_llm=False)


def gen(text):
    from langchain_core.outputs import Generation
    return [Generation(text=text)]


def test_the_serialized_messages_are_read_back():
    from sulci.integrations.langchain import _lc_messages
    msgs = _lc_messages(dumps([SystemMessage(content=ALICE), HumanMessage(content="What plan am I on?")]))
    assert msgs == [{"role": "system", "content": ALICE}, {"role": "user", "content": "What plan am I on?"}]
    assert _lc_messages("What plan am I on?") is None            # a completion LLM's plain prompt
    assert _lc_messages("[1, 2, 3]") is None


def test_a_system_prompt_is_part_of_the_scope(cache):
    alice = dumps([SystemMessage(content=ALICE), HumanMessage(content="What plan am I on?")])
    bob = dumps([SystemMessage(content=BOB), HumanMessage(content="What plan am I on?")])
    cache.update(alice, LLM, gen("You are on the Pro plan."))
    assert cache.lookup(alice, LLM) is not None
    assert cache.lookup(bob, LLM) is None


def test_another_conversations_follow_up_is_not_served(cache):
    convo = dumps([HumanMessage(content="My export job keeps failing."), AIMessage(content="Which error?"),
                   HumanMessage(content="How do I fix it?")])
    cache.update(convo, LLM, gen("Restart the export worker."))
    other = dumps([HumanMessage(content="My login page is blank."), AIMessage(content="Which browser?"),
                   HumanMessage(content="How do I fix it?")])
    assert cache.lookup(other, LLM) is None


def test_a_first_question_is_cached_on_the_question(cache):
    q = dumps([HumanMessage(content="How do I rotate my API key?")])
    cache.update(q, LLM, gen("Settings, then API keys."))
    assert cache.lookup(q, LLM)[0].text == "Settings, then API keys."
    assert cache._default_cache.get("How do I rotate my API key?")[0] == "Settings, then API keys."


def test_records_bound_tools_and_refusals_are_not_stored(cache):
    order = dumps([HumanMessage(content="Where is my order?")])
    cache.update(order, LLM, gen("It ships Tuesday."))
    assert cache.lookup(order, LLM) is None
    q = dumps([HumanMessage(content="What does the Pro plan include?")])
    tools = "[('_type', 'fake'), ('stop', None), ('tools', [{'type': 'function'}])]"
    cache.update(q, tools, gen("Pro includes X."))
    cache.update(q, LLM, gen("I'm sorry, but I can't help with that."))
    assert cache.lookup(q, LLM) is None


def test_a_plain_prompt_keeps_its_key(cache):
    cache.update("What is semantic caching?", LLM, gen("Caching by meaning."))
    assert cache.lookup("What is semantic caching?", LLM)[0].text == "Caching by meaning."


def test_on_the_managed_backend_a_system_prompt_is_not_cached(cache, monkeypatch):
    monkeypatch.setattr(cache._default_cache, "_is_remote_transport", True, raising=False)
    alice = dumps([SystemMessage(content=ALICE), HumanMessage(content="What plan am I on?")])
    key, tenant, reason = cache._scope(alice, LLM, cache._default_cache)
    assert key is None and reason == "fingerprint_on_managed"


def test_end_to_end_a_chat_model_keeps_two_users_apart(cache):
    previous = get_llm_cache()
    set_llm_cache(cache)
    try:
        alice = FakeListChatModel(responses=["You are on the Pro plan.", "UPSTREAM AGAIN"])
        q = [SystemMessage(content=ALICE), HumanMessage(content="What plan am I on?")]
        assert alice.invoke(q).content == "You are on the Pro plan."
        assert alice.invoke(q).content == "You are on the Pro plan."      # served from Sulci
        bob = FakeListChatModel(responses=["You are on the Business plan."])
        assert bob.invoke([SystemMessage(content=BOB), HumanMessage(content="What plan am I on?")]).content \
            == "You are on the Business plan."
    finally:
        set_llm_cache(previous)
