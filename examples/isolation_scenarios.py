# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
examples/isolation_scenarios.py
===============================
Who can be served whose answers, scenario by scenario, on a local SQLite store.
The Customer Guide, section 6.6, explains the levels; this file shows each one
and checks it with an assert, so a change that breaks a promise fails here.

    python examples/isolation_scenarios.py

    1. One store, the defaults: everyone shares.
    2. Per customer: personalized=True and user_id.
    3. Several businesses in one store: tenant_id (self-hosted only).
    4. Conversations: session_id; a follow-up is answered, not stored.
    5. Erasure: delete_user erases one customer and nothing else.
    6. sulci-proxy (1.10.0): a chat app that sends no headers is not served
       another conversation's follow-up, nor another user's answer. Needs
       `pip install "sulci[proxy]"` (Python 3.10+); skipped without it.

On Sulci Cloud (backend="sulci", api_key=...) scenarios 2, 4 and 5 read the
same. Scenario 3 does not exist there: your Sulci account is the only
partition, every API key on it shares one cache, and tenant_id raises
TypeError. Use one Sulci account per business, or user_id=business_id.

No LLM is called: ask() stands in for one and says who it answered.
The questions repeat word for word, so every hit and miss below is decided by
scope, never by how close two phrasings are.
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

from sulci import Cache


def ask(who: str):
    """A stand-in LLM: its answer names the caller it was produced for."""
    return lambda question: f"[{who}] answer to: {question}"


def main(embedding_model="minilm", root=None) -> None:
    root = Path(root or tempfile.mkdtemp(prefix="sulci_isolation_"))
    opts = dict(backend="sqlite", embedding_model=embedding_model)

    # ── 1. One store, the defaults: everyone shares ──────────────────────────
    cache = Cache(db_path=str(root / "one"), **opts)
    cache.cached_call("How do I reset my password?", ask("alice"))
    r = cache.cached_call("How do I reset my password?", ask("bob"))
    assert r["source"] == "cache" and r["response"].startswith("[alice]")
    # Another Cache on the same store shares it too: the store is the boundary, not the object.
    other = Cache(db_path=str(root / "one"), **opts)
    assert other.get("How do I reset my password?")[0].startswith("[alice]")
    # user_id is ignored without personalized=True: Bob is served Alice's answer.
    cache.set("What plan am I on?", "[alice] You are on Pro.", user_id="alice")
    assert cache.get("What plan am I on?", user_id="bob")[0].startswith("[alice]")
    print("1. defaults: everyone pointing at one store shares, and user_id is ignored")

    # ── 2. Per customer ──────────────────────────────────────────────────────
    cache = Cache(db_path=str(root / "per_customer"), personalized=True, **opts)
    cache.cached_call("How do I reset my password?", ask("first caller"))        # no user_id: the shared area
    cache.cached_call("What plan am I on?", ask("alice"), user_id="alice")       # Alice's own area
    assert cache.cached_call("What plan am I on?", ask("alice"), user_id="alice")["source"] == "cache"
    r = cache.cached_call("What plan am I on?", ask("bob"), user_id="bob")
    assert r["source"] == "llm" and r["response"].startswith("[bob]")
    assert cache.cached_call("How do I reset my password?", ask("anyone"))["source"] == "cache"
    # A call with a user_id sees only that user's answers, never the shared area.
    assert cache.get("How do I reset my password?", user_id="alice")[0] is None
    print("2. personalized=True: Alice's answer stays hers; general questions stay shared")

    # ── 3. Several businesses in one store (self-hosted) ─────────────────────
    cache = Cache(db_path=str(root / "businesses"), personalized=True, **opts)
    cache.cached_call("What are your opening hours?", ask("acme"), tenant_id="acme")
    assert cache.cached_call("What are your opening hours?", ask("globex"), tenant_id="globex")["source"] == "llm"
    cache.cached_call("Where is my invoice?", ask("acme/alice"), tenant_id="acme", user_id="alice")
    assert cache.get("Where is my invoice?", tenant_id="acme", user_id="bob")[0] is None
    print("3. tenant_id: businesses never share; customers inside one are kept apart")

    # ── 4. Conversations ─────────────────────────────────────────────────────
    # context_threshold: calibrate it on your own follow-ups (docs/context-threshold.md); 0.80 is for this demo.
    cache = Cache(db_path=str(root / "conversations"), context_window=4, context_threshold=0.80, **opts)
    cache.cached_call("My printer shows error E42", ask("ticket-1"), session_id="ticket-1")
    r = cache.cached_call("How do I fix it?", ask("ticket-1 follow-up"), session_id="ticket-1")
    assert r["source"] == "llm"                                    # a follow-up is answered by the model...
    for q in ("How do I fix it?", "My printer shows error E42"):   # ...and its answer is not stored
        assert "follow-up" not in (cache.get(q)[0] or "")
    r = cache.cached_call("How do I fix it?", ask("ticket-2"), session_id="ticket-2")
    assert "follow-up" not in r["response"]                        # another conversation never gets it
    print("4. session_id: a follow-up is answered, not stored, and not served elsewhere")

    # ── 5. Erasure ───────────────────────────────────────────────────────────
    cache = Cache(db_path=str(root / "erasure"), personalized=True, **opts)
    cache.set("What plan am I on?", "You are on Pro.", user_id="alice")
    cache.set("How do I reset my password?", "Use the sign-in page.")
    counts = cache.delete_user("alice")
    assert counts["entries"] == 1
    assert cache.get("What plan am I on?", user_id="alice")[0] is None
    assert cache.get("How do I reset my password?")[0] == "Use the sign-in page."
    print(f"5. delete_user('alice') erased {counts} and left the shared answer")

    # ── 6. sulci-proxy, a chat app that sends no headers (1.10.0) ────────────
    try:
        import json as _json
        import httpx
        from fastapi.testclient import TestClient
        from sulci.proxy.app import build_app
    except ImportError:
        print('6. skipped: pip install "sulci[proxy]" (Python 3.10+) to run it')
    else:
        def upstream(req):   # a stand-in model: its answer repeats the conversation it was sent
            body = _json.loads(req.content)
            text = "ANSWER: " + " | ".join(str(m["content"]) for m in body["messages"] if m["role"] != "system")
            return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                          "message": {"role": "assistant", "content": text}}]})
        proxy = TestClient(build_app(client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
                                     db_path=str(root / "proxy"), **opts))

        def ask_proxy(messages, system=None):
            msgs = ([{"role": "system", "content": system}] if system else []) + messages
            r = proxy.post("/v1/chat/completions", json={"model": "m", "messages": msgs})
            return r.headers["x-sulci-cache"], r.json()["choices"][0]["message"]["content"]

        U = lambda t: {"role": "user", "content": t}          # noqa: E731
        A = lambda t: {"role": "assistant", "content": t}     # noqa: E731
        ask_proxy([U("My printer shows error E42"), A("..."), U("How do I fix it?")])
        label, text = ask_proxy([U("My VPN will not connect"), A("..."), U("How do I fix it?")])
        assert label == "miss-followup" and "printer" not in text
        ask_proxy([U("What plan am I on?")], system="You help Alice (customer 1001).")
        label, text = ask_proxy([U("What plan am I on?")], system="You help Bob (customer 2002).")
        assert label == "miss" and "Alice" not in text
        print("6. sulci-proxy: no other conversation's follow-up, no other user's answer, with no headers sent")

    print("All isolation scenarios held.")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # the context_threshold note; this file sets one on purpose
        main()
