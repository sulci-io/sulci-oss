# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci.integrations.langchain
─────────────────────────────
Context-aware semantic cache adapter for LangChain, backed by Sulci.

This module is the canonical home of SulciCache inside the sulci package.
The same class is also submitted as a PR to langchain_community/cache.py
so it appears in the official LangChain cache integrations listing.

Usage:
    from langchain.globals import set_llm_cache
    from sulci.integrations.langchain import SulciCache

    set_llm_cache(SulciCache(backend="sqlite"))

Or, once merged into langchain-community:
    from langchain_community.cache import SulciCache
    from langchain.globals import set_llm_cache

    set_llm_cache(SulciCache(backend="sqlite"))

Install:
    pip install "sulci[langchain]"
    # which installs: sulci + langchain-core
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import TYPE_CHECKING, Any, Optional, Sequence

logger = logging.getLogger(__name__)

# langchain-core is optional — guard the import clearly.
try:
    from langchain_core.caches import BaseCache
    from langchain_core.outputs import Generation
except ImportError as _lc_err:  # pragma: no cover
    raise ImportError(
        "langchain-core is required for sulci.integrations.langchain.\n"
        "Install: pip install \"sulci[langchain]\"\n"
        "or:      pip install langchain-core"
    ) from _lc_err


# oss-0088: LangChain's serialized message types → the chat completions roles sulci.chat_rules reads.
_LC_ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool", "function": "tool"}
# A request whose model was bound to tools carries them in llm_string's parameters: ('tools', [...]).
_LC_TOOLS = re.compile(r"\('(?:tools|functions)', \[(?!\])")
# oss-0114: llm_string is the model's serialized form (JSON, or a repr inside it) and the call's parameters (a repr). These
# read the model's name in it, and a parameter that makes the provider search the web, in either form.
_LC_MODEL = re.compile(r"\b\w*(?:model|deployment)\w*['\"]?\s*[:,=]\s*\\?['\"]([^'\"\\]+)", re.IGNORECASE)
_LC_WEB = re.compile(
    r"\b(?:web_search_options|enable_search|web_search|search_mode|search_recency_filter|search_domain_filter)['\"]?\s*[:,=]"
    r"(?!\s*(?:None|null|False|false)\b)"
    r"|\bsearch_parameters['\"]?\s*[:,=]\s*\{(?![^{}]*['\"]mode['\"]\s*:\s*['\"]off['\"])"
    r"|\bplugins['\"]?\s*[:,=]\s*\[[^\]]*['\"]id['\"]\s*:\s*['\"]web"
    r"|['\"]_type['\"]\s*[:,]\s*['\"]perplexity"           # ChatPerplexity names its type here, not its model
    r"|['\"]type['\"]\s*:\s*['\"][\w:]*(?:web|live|google|browser|x)_?search")


def _lc_searches_the_web(llm_string: str) -> bool:
    """oss-0114: chat_rules.searches_the_web, read from LangChain's ``llm_string``."""
    from sulci import chat_rules
    text = llm_string or ""
    return bool(_LC_WEB.search(text)) or any(chat_rules.searches_the_web(m) for m in _LC_MODEL.findall(text))


def _lc_messages(prompt: str) -> Optional[list]:
    """oss-0088: a chat model's ``prompt`` is ``langchain_core.load.dumps(messages)`` (ids cleared, so deterministic):
    a JSON list of serialized messages. Returns them in the chat completions shape, or None when PROMPT is not one
    (a completion LLM's plain prompt), which keeps 1.10.0's behaviour."""
    if not isinstance(prompt, str) or not prompt.startswith("["):
        return None
    try:
        items = json.loads(prompt)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(items, list) or not items:
        return None
    out = []
    for item in items:
        if not isinstance(item, dict) or item.get("lc") != 1 or not isinstance(item.get("kwargs"), dict):
            return None
        kw = item["kwargs"]
        kind = kw.get("type")
        role = kw.get("role") if kind == "chat" else _LC_ROLES.get(kind)
        if role is None:
            return None
        msg = {"role": role, "content": kw.get("content")}
        if kw.get("tool_calls"):
            msg["tool_calls"] = kw["tool_calls"]
        out.append(msg)
    return out


def _generation_finish(generation: Any) -> Optional[str]:
    """oss-0090: how a LangChain generation ended, or None when it does not say. Chat models put the provider's
    reason in ``message.response_metadata`` (``finish_reason`` for OpenAI and Gemini, ``stop_reason`` for Anthropic);
    ``generation_info`` carries it for completion models and for some chat models."""
    from sulci import chat_rules as _rules
    message = getattr(generation, "message", None)
    for meta in (getattr(message, "response_metadata", None), getattr(generation, "generation_info", None)):
        if isinstance(meta, dict) and meta:
            found = _rules.finish_of(meta)
            if found is not None:
                return found
    return None


class SulciCache(BaseCache):
    """
    Context-aware semantic cache for LangChain, backed by Sulci.

    Unlike exact-match caches (``InMemoryCache``, ``SQLiteCache``) and
    stateless semantic caches (``GPTCache``, ``RedisSemanticCache``),
    **This adapter is stateless.** LangChain's cache interface hands the cache
    a prompt and an LLM string, never a conversation, so no ``session_id``
    reaches sulci and no prior turn is blended. ``context_window`` is
    therefore has no effect with the stock ``lookup``/``update``, and a
    non-zero one logs a warning (0.10.1). It is still forwarded, for a
    subclass that passes its own ``session_id``
    (``examples/langchain_example.py``). Otherwise use
    ``sulci.integrations.llamaindex`` or ``Cache.cached_call(..., session_id=...)``.

    **How much it helps depends on your query mix, and we are not going to
    put a number here.** Run
    ``python3 benchmark/run.py --use-sulci --fresh --no-sweep --context``
    against the public corpus, or better, point it at your own traffic.
    ``--use-sulci`` is not optional for a figure you intend to read: without
    it the harness measures a built-in TF-IDF engine that ships in no
    product, and that engine choice can invert the conclusion rather than
    scale it. The corpus is
    125 follow-ups across 25 sessions — the harness prints "do not publish a
    figure from this corpus without the n" for a reason.

    .. note::
       A per-domain gain table used to live in this docstring: 32% → 88%
       (+56 pp) for customer support, +16 pp for developer Q&A. **It was
       withdrawn 2026-08-11 and must not be restored.** Three defects, any
       one of which disqualifies it:

       1. It was measured on the built-in TF-IDF engine, not the shipped
          MiniLM embedder, and said so nowhere. On MiniLM the same corpus
          gives roughly a fifth of that delta.
       2. It carried no n. The corpus is 125 follow-ups.
       3. By 2026-08-11 it no longer reproduced even on TF-IDF: the
          canonical run gives +55 pp / +20 pp, against a published
          +56 / +16.

       The claims register (``sulci-platform docs/marketing/CLAIMS.md``)
       records the per-domain table as withdrawn, not renumbered. Numbers in
       this file ship to PyPI and were mirrored into two upstream PRs; treat
       any figure here as published, because it is.

    Args:
        namespace_by_llm (bool):
            When ``True`` (default) each unique LLM configuration (model
            name, temperature, …) is stored in a separate cache partition
            so a GPT-4o response is never returned for a Claude query.
            Set to ``False`` to share one cache across all models.
        **kwargs:
            All remaining arguments are forwarded to ``sulci.Cache``::

                backend         "sqlite"|"chroma"|"qdrant"|"faiss"|
                                "redis"|"milvus"|"sulci"  (default "chroma",
                                sulci.Cache's; name the one you installed)
                threshold       Cosine similarity cutoff 0–1  (default: 0.85
                                locally; the tenant's setting on "sulci",
                                else 0.85)
                embedding_model "minilm"|"mpnet"|"bge"|"openai"
                ttl_seconds     Entry lifetime in seconds (None = no expiry)
                context_window  No effect with the stock lookup (warns);
                                used by a subclass that passes session_id
                api_key         Sulci Cloud key (backend="sulci")
                gateway_url     Custom gateway for Enterprise VPC deployments
                                (default: https://api.sulci.io)
                personalized    No effect here: this adapter never
                                passes a user_id  (default False)
                db_path         On-disk path for SQLite/FAISS backends

    Examples:
        # Self-hosted SQLite — zero infrastructure
        set_llm_cache(SulciCache(backend="sqlite"))

        # A stricter threshold
        set_llm_cache(SulciCache(backend="sqlite", threshold=0.90))

        # Qdrant — production deployment
        set_llm_cache(SulciCache(backend="qdrant", ttl_seconds=86400))

        # Managed Sulci Cloud
        set_llm_cache(SulciCache(backend="sulci", api_key="sk-sulci-..."))
        # or via env var: SULCI_API_KEY=sk-sulci-...
        set_llm_cache(SulciCache(backend="sulci"))
    """

    def __init__(
        self,
        *,
        namespace_by_llm: bool = True,
        **kwargs: Any,
    ) -> None:
        # Lazy import: sulci is only required at instantiation time,
        # not when langchain_community.cache is imported.
        try:
            from sulci import Cache as _Cache
        except ImportError as exc:
            raise ImportError(
                "sulci is required for SulciCache.\n"
                "Install: pip install \"sulci[sqlite]\"  # or another backend"
            ) from exc

        # namespace_by_llm has no effect with the managed cloud backend —
        # Sulci Cloud handles tenant isolation server-side via API key.
        # Creating per-LLM db_path partitions spins up phantom
        # SulciCloudBackend instances that all hit the same cloud namespace.
        if namespace_by_llm and kwargs.get("backend") == "sulci":
            logger.warning(
                "SulciCache: namespace_by_llm=True has no effect when "
                "backend='sulci'. Sulci Cloud handles isolation server-side. "
                "Set namespace_by_llm=False to suppress this warning."
            )
            namespace_by_llm = False

        # 0.10.1: the stock lookup()/update() pass no session_id (LangChain's cache interface carries no
        # conversation), so with them a context_window does nothing — say so. It is still forwarded: a subclass
        # that passes its own session_id (examples/langchain_example.py, ContextAwareSulciCache) uses it.
        if (kwargs.get("context_window") and type(self).lookup is SulciCache.lookup
                and type(self).update is SulciCache.update):
            logger.warning(
                "SulciCache: context_window has no effect with the stock lookup(): "
                "LangChain's cache interface passes no conversation, so every lookup "
                "is stateless. Use sulci.integrations.llamaindex, "
                "Cache.cached_call(..., session_id=...), or a subclass that passes "
                "session_id (examples/langchain_example.py)."
            )

        self._namespace_by_llm = namespace_by_llm
        self._kwargs            = kwargs
        self._default_cache     = _Cache(**kwargs)
        self._ns_caches: dict[str, Any] = {}
        self._Cache = _Cache  # keep reference for namespace clone construction

    # ── Namespace helpers ──────────────────────────────────────────────────────

    def _cache_for(self, llm_string: str) -> Any:
        """
        Return the sulci.Cache instance for this llm_string.

        When namespace_by_llm=True each unique LLM config gets its own
        on-disk partition (db_path suffixed with an 8-char MD5 hash) so
        models never share cached responses.
        """
        if not self._namespace_by_llm:
            return self._default_cache

        if llm_string not in self._ns_caches:
            ns     = hashlib.md5(llm_string.encode()).hexdigest()[:8]
            kwargs = dict(self._kwargs)
            base   = kwargs.pop("db_path", "./sulci_lc")
            kwargs["db_path"] = f"{base}_{ns}"
            self._ns_caches[llm_string] = self._Cache(**kwargs)

        return self._ns_caches[llm_string]

    # ── BaseCache interface ────────────────────────────────────────────────────

    def _scope(self, prompt: str, llm_string: str, cache: Any) -> tuple:
        """oss-0088: (key, tenant_id, reason) for a lookup or a store. A chat model's request applies the rules of
        Sulci Cloud's chat completions route (sulci.chat_rules): only a conversation's first question is cached, never
        a follow-up's words, a question about one record or right now, personal details or a request offering tools,
        and the system prompt is part of the scope (a tenant_id fingerprint locally; on backend="sulci", which cannot
        take it into the key, such a request is not cached). key is None when the cache must not be used. A plain
        prompt (a completion LLM) keeps 1.10.0's key. oss-0114: neither is cached when the call searches the web."""
        if _lc_searches_the_web(llm_string):
            return None, None, "web_search"
        messages = _lc_messages(prompt)
        if messages is None:
            return prompt, None, None
        from sulci import chat_rules
        body: dict = {"messages": messages}
        if _LC_TOOLS.search(llm_string or ""):
            body["tools"] = ["(bound)"]
        decision = chat_rules.classify(body)
        if not decision.cacheable:
            return None, None, decision.reason
        fp = chat_rules.scope_fingerprint({"messages": messages})
        if fp and getattr(cache, "_is_remote_transport", False):
            return None, None, "fingerprint_on_managed"
        return decision.query, (f"fp{fp}" if fp else None), None

    def lookup(
        self,
        prompt: str,
        llm_string: str,
    ) -> Optional[list[Generation]]:
        """
        Called by LangChain before every LLM API call.

        Returns a list containing one Generation on a semantic cache hit,
        or None on a miss.  All errors are swallowed — a cache failure
        must never raise an exception in the caller's application.
        """
        try:
            # sulci.Cache.get() always returns a 3-tuple:
            # (response: str|None, similarity: float, context_depth: int)
            cache = self._cache_for(llm_string)
            key, tenant, reason = self._scope(prompt, llm_string, cache)
            if key is None:
                logger.debug("sulci lookup: not cached (%s)", reason)
                return None
            scope = {"tenant_id": tenant} if tenant else {}
            if key is prompt:
                response, similarity, depth = cache.get(key, **scope)
            else:
                # oss-0088: B8's identifier guard, E42's answer never answers E24. oss-0113: inside the lookup, so a hit
                # it turns away counts as a miss, and then an answer kept for this very question.
                from sulci import _same_question, chat_rules
                response, similarity, depth = _same_question.lookup(
                    cache, key, lambda r: chat_rules.answer_allowed(key, r), **scope)
            if response is None:
                return None
            logger.debug(
                "sulci HIT  sim=%.3f  depth=%d  prompt=%r",
                similarity, depth, prompt[:60],
            )
            return [Generation(text=response)]
        except Exception:
            logger.warning(
                "sulci lookup error — treating as cache miss", exc_info=True
            )
            return None

    def update(
        self,
        prompt: str,
        llm_string: str,
        return_val: Sequence[Generation],
    ) -> None:
        """
        Called by LangChain after every successful LLM API call.

        Stores the first Generation text in the Sulci cache.  Errors
        are swallowed — a failed cache write must never crash the app.
        """
        if not return_val:
            return
        try:
            cache = self._cache_for(llm_string)
            key, tenant, reason = self._scope(prompt, llm_string, cache)
            if key is None:
                logger.debug("sulci update: not stored (%s)", reason)
                return
            text = return_val[0].text
            # oss-0090 (1.12.0): an answer the model did not finish normally (OpenAI finish_reason "length", Anthropic
            # stop_reason "max_tokens", a content filter, an unknown ending) is not stored. Read from the message's
            # response_metadata (chat models) or generation_info (both); a model that reports neither — many local
            # ones — is stored as before (sulci.chat_rules.finish_blocks, design D2).
            from sulci import chat_rules as _rules
            why = _rules.finish_blocks(_generation_finish(return_val[0]))
            if why:
                logger.debug("sulci update: not stored (%s)", why)
                return
            scope = {"tenant_id": tenant} if tenant else {}
            own = None
            if key is not prompt:
                # oss-0088: a tool call, a refusal, an answer naming other identifiers and an answer with personal
                # details are not stored (the proxy's store rules).
                from sulci import _same_question, chat_rules
                message = getattr(return_val[0], "message", None)
                if getattr(message, "tool_calls", None) or not (text or "").strip():
                    return
                may, own = _same_question.how_to_store(
                    cache, key, text, tenant_id=tenant)
                if chat_rules.is_refusal(text) or not may or chat_rules.personal_details(text):
                    return
            if own is None:
                cache.set(key, text, **scope)
            else:                                   # oss-0113: for this question only
                cache._set(key, text, own_scope=own, **scope)
            logger.debug("sulci SET  prompt=%r", key[:60])
        except Exception:
            logger.warning("sulci update error — skipping store", exc_info=True)

    def clear(self, **kwargs: Any) -> None:
        """Evict all entries across the default cache and all NS partitions.

        0.9.3: a failure propagates — on the managed backend, ``SulciErasureError`` when the gateway
        does not confirm the erasure — instead of being logged and ignored: clear() is an erasure, not
        a cache read. A partition is forgotten only once it has been cleared, so one that failed is
        still there to clear again.
        """
        self._default_cache.clear()
        for llm_string in list(self._ns_caches):
            self._ns_caches[llm_string].clear()
            del self._ns_caches[llm_string]

    # ── Async overrides ────────────────────────────────────────────────────────
    # LangChain recommends overriding these to avoid spawning excess threads.
    # We delegate to the synchronous implementations via run_in_executor so
    # the event loop is never blocked.

    async def alookup(
        self,
        prompt: str,
        llm_string: str,
    ) -> Optional[list[Generation]]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.lookup, prompt, llm_string)

    async def aupdate(
        self,
        prompt: str,
        llm_string: str,
        return_val: Sequence[Generation],
    ) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.update, prompt, llm_string, return_val)

    async def aclear(self, **kwargs: Any) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.clear)

    # ── Extras ────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """
        Return Sulci cache statistics from the default cache partition.

        Keys: hits, misses, hit_rate, saved_cost, total_queries,
              active_sessions.
        """
        return self._default_cache.stats()

    def __repr__(self) -> str:
        s = self._default_cache.stats()
        return (
            f"SulciCache("
            f"hit_rate={s.get('hit_rate', 0):.1%}, "
            f"hits={s.get('hits', 0)}, "
            f"misses={s.get('misses', 0)}, "
            f"saved=${s.get('saved_cost', 0):.2f})"
        )
