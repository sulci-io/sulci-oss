# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0086: SulciCacheLLM.chat applies the hosted chat route's rules, as sulci-proxy does.

Before oss-0086 the adapter keyed a chat on its last user message alone, so without a session_id another
conversation's follow-up answer, or one user's answer under another's system prompt, could be served. Offline: a mock
LLM that answers with the conversation it was given, and the fake embedder.
"""
import sys

import pytest

# As tests/test_integrations_llamaindex.py: on 3.9, llama-index-core's dependency banks raises TypeError at import
# (3.10 syntax), which importorskip does not catch; publish.yml's 3.9 gate runs `pytest tests/` and the collection
# error failed it (PR #231). tests.yml already leaves the LlamaIndex step out on 3.9.
if sys.version_info < (3, 10):
    pytest.skip("sulci[llamaindex] requires Python 3.10+ (banks uses 3.10 syntax)", allow_module_level=True)

pytest.importorskip("llama_index.core")
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata, MessageRole  # noqa: E402
from llama_index.core.llms import CustomLLM  # noqa: E402
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback  # noqa: E402

from sulci import Cache  # noqa: E402
from sulci.integrations.llamaindex import SulciCacheLLM  # noqa: E402


class EchoLLM(CustomLLM):
    calls: int = 0
    reply: str = ""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="echo")

    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw):
        self.calls += 1
        return CompletionResponse(text=self.reply or f"ANSWER: {prompt}")

    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw):
        yield self.complete(prompt)

    @llm_chat_callback()
    def chat(self, messages, **kw):
        self.calls += 1
        text = self.reply or "ANSWER: " + " | ".join(str(m.content) for m in messages if m.role != MessageRole.SYSTEM)
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text))


@pytest.fixture
def wrapped(tmp_path, fake_embedder):
    def make(reply=""):
        llm = EchoLLM(reply=reply)
        w = SulciCacheLLM(llm=llm)
        w._sulci_cache = Cache(backend="sqlite", db_path=str(tmp_path / "li"), embedding_model=fake_embedder,
                               threshold=0.85)
        return w, llm
    return make


S = lambda t: ChatMessage(role=MessageRole.SYSTEM, content=t)      # noqa: E731
U = lambda t: ChatMessage(role=MessageRole.USER, content=t)        # noqa: E731
A = lambda t: ChatMessage(role=MessageRole.ASSISTANT, content=t)   # noqa: E731


def test_another_conversations_follow_up_is_not_served(wrapped):
    w, llm = wrapped()
    w.chat([U("My printer shows error E42"), A("..."), U("How do I fix it?")])
    r = w.chat([U("My VPN will not connect"), A("..."), U("How do I fix it?")])
    assert "VPN" in r.message.content and llm.calls == 2


def test_a_system_prompt_is_part_of_the_scope(wrapped):
    w, llm = wrapped()
    w.chat([S("You help Alice (customer 1001)."), U("What plan am I on?")])
    r = w.chat([S("You help Bob (customer 2002)."), U("What plan am I on?")])
    assert llm.calls == 2 and "Alice" not in r.message.content
    w.chat([S("You help Alice (customer 1001)."), U("What plan am I on?")])
    assert llm.calls == 2                                               # Alice's repeat is a hit


def test_a_first_question_is_still_cached(wrapped):
    w, llm = wrapped()
    w.chat([U("How do I reset my password?")])
    w.chat([U("How do I reset my password?")])
    assert llm.calls == 1


def test_records_and_refusals_are_never_cached(wrapped):
    w, llm = wrapped()
    w.chat([U("Where is my order?")]); w.chat([U("Where is my order?")])
    assert llm.calls == 2
    w2, llm2 = wrapped(reply="Sorry, I can't help with that.")
    w2._sulci_cache.clear()
    w2.chat([U("How do I reset my password?")]); w2.chat([U("How do I reset my password?")])
    assert llm2.calls == 2


def test_on_the_managed_backend_a_system_prompt_is_not_cached(wrapped, monkeypatch):
    w, llm = wrapped()
    monkeypatch.setattr(w._sulci_cache, "_is_remote_transport", True, raising=False)
    monkeypatch.setattr(w._sulci_cache, "get", lambda *a, **k: pytest.fail("looked up"))
    w.chat([S("You are Acme's help desk."), U("How do I reset my password?")])
    assert llm.calls == 1
