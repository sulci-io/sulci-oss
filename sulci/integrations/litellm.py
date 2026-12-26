# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci.integrations.litellm
───────────────────────────
Sulci as the cache layer inside LiteLLM.

LiteLLM is a routing/gateway layer: it normalises 100+ providers behind one
call and offers exact-match and stateless-semantic caches. It has no
context-aware cache. This adapter supplies one, so a LiteLLM deployment gets
multi-turn hit rates without changing any call site.

Usage:

    from sulci.integrations.litellm import install
    install(backend="sqlite", context_window=4)

    import litellm
    litellm.completion(model="gpt-4o", messages=[...])   # now cached

Or explicitly, if you want to own the wiring:

    import litellm
    from litellm.caching import Cache as LiteLLMCache
    from sulci.integrations.litellm import SulciLiteLLMCache

    litellm.cache = LiteLLMCache(type="local")
    litellm.cache.cache = SulciLiteLLMCache(backend="sqlite")

Install:
    pip install "sulci[litellm]"
    # which installs: sulci + litellm>=1.90.0

⚠️  API NOTE — MEASURED, NOT RECALLED (introspected 2026-08-11, litellm 1.96.0).
    **LiteLLM has no `custom` cache type.** `LiteLLMCacheType` is exactly
    {local, redis, redis-semantic, valkey-semantic, s3, disk, qdrant-semantic,
    azure-blob, gcs}. `Cache(type="custom", custom_cache=...)` does not exist
    and never did. The only injection point is *replacing the inner
    implementation after construction* — `litellm.cache.cache = <BaseCache>` —
    which is what `install()` does. If a future LiteLLM adds a first-class
    custom type, switch to it; until then this is the supported shape and it
    is the one their own semantic caches are wired through.

Token counts (1.3.0, oss-0053): on the managed backend (``backend="sulci"``)
    every stored response carries its own ``usage`` — LiteLLM normalises every
    provider to OpenAI's ``prompt_tokens`` / ``completion_tokens`` — so each
    later hit is credited to the dashboard's Tokens Saved. The whole call's
    counts: a hit avoids the whole call. Not sent for a streamed call:
    LiteLLM caches the assembled stream, and when the provider sent no usage
    in its chunks LiteLLM estimates the counts — never guessed here. Not sent
    for more than one choice (``n`` > 1), nor for embeddings (LiteLLM caches
    those without a ``usage``). A response whose counts cannot be read is
    stored without them. Local backends are sent none (they store no counts).

Conversations, system prompts and users (1.11.0, oss-0088): a chat call (``messages``) applies the rules of Sulci
    Cloud's chat completions route (``sulci.chat_rules``), as ``sulci-proxy`` and the LlamaIndex adapter do since
    1.10.0. Without a session only a conversation's first question is looked up or stored; follow-up words,
    questions about one record or right now, personal details anywhere in the request, offered tools, ``n`` > 1 and
    streams never touch the cache; the system prompt is part of the scope (on ``backend="sulci"``, which cannot take
    it into the key, such a call is not cached); refusals and answers naming other identifiers are never stored
    (1.18.0: one that fails only on an amount or a clock time is kept for the same question alone, without a user id).
    A call that searches the web is never stored (1.18.1; see the note on SYNC lookups below).
    ``metadata={"sulci_user_id": ...}`` scopes to one end user (an adapter-built ``Cache`` is ``personalized=True``).
    The Responses-API / embeddings ``input`` path keeps 1.10.0's behaviour.

⚠️  MEASURED 2026-12-13 (litellm 1.96.2 and 1.113.4): a SYNC call's lookup gets only ``messages``/``input`` and
    ``metadata`` (``Cache._get_safe_cache_lookup_kwargs``); the store and the async lookup get every kwarg. So the
    scope uses only what both sides see. Until 1.11.0, ``namespace_by_model`` scoped the store by the model and the
    sync lookup by nothing, and a sync call was never served. The model now comes from
    ``metadata={"sulci_model": ...}``; without it answers are shared across models, and the adapter says so once.
    For the same reason a sync lookup can't see that a call offers tools or searches the web: such a call is never
    stored, but it can be served the answer another call stored for the question. The async lookup sees it. For a sync
    call that searches the web, pass ``cache={"no-cache": True}``.

⚠️  The `key` argument LiteLLM passes to `get_cache`/`set_cache` is a hash of
    the whole request, so it is useless as a semantic lookup. The prompt
    arrives in `kwargs["messages"]` (chat) or `kwargs["input"]` (Responses
    API) — the same contract `RedisSemanticCache._get_prompt_from_kwargs`
    reads. This adapter mirrors that helper rather than inventing its own.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# litellm is optional — guard the import clearly.
try:
    from litellm.caching.base_cache import BaseCache
except ImportError as _ll_err:  # pragma: no cover
    raise ImportError(
        "litellm is required for sulci.integrations.litellm.\n"
        'Install: pip install "sulci[litellm]"\n'
        "or:      pip install litellm"
    ) from _ll_err

from sulci import Cache
from sulci._usage import accepts_usage, checked_usage
from sulci.sessions.errors import SulciSessionError

__all__ = ["SulciLiteLLMCache", "install"]


def _usage_from_value(value: Any) -> Any:
    """oss-0053: the raw usage object inside what LiteLLM hands ``set_cache`` — ``{"timestamp", "response"}`` with
    the response as a JSON string (``model_dump_json``) or a dict — or a response given directly. None if none."""
    if isinstance(value, dict) and "response" in value:
        value = value["response"]
    if isinstance(value, (bytes, str)):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
    if isinstance(value, dict):
        return value.get("usage")
    return getattr(value, "usage", None)


def _prompt_from_kwargs(**kwargs: Any) -> Optional[str]:
    """
    Flatten a LiteLLM request into the string Sulci embeds.

    Mirrors ``RedisSemanticCache._get_prompt_from_kwargs``: chat requests
    carry ``messages``; Responses-API requests carry ``input``.
    """
    messages = kwargs.get("messages")
    if messages:
        parts = []
        for m in messages:
            if isinstance(m, dict):
                content = m.get("content")
            else:  # pydantic message objects
                content = getattr(m, "content", None)
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(
                        block.get("text"), str
                    ):
                        parts.append(block["text"])
        prompt = "\n".join(p for p in parts if p).strip()
        return prompt or None

    raw_input = kwargs.get("input")
    if raw_input is None:
        return None
    if isinstance(raw_input, str):
        return raw_input.strip() or None
    parts = []
    if isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                content = item.get("content")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and isinstance(
                            block.get("text"), str
                        ):
                            parts.append(block["text"])
    prompt = "\n".join(p for p in parts if p).strip()
    return prompt or None


def _chat_messages(messages: Any) -> list:
    """oss-0088: LiteLLM's messages (dicts or pydantic objects) as the chat completions shape sulci.chat_rules reads."""
    out = []
    for m in messages or []:
        if isinstance(m, dict):
            role, content, calls = m.get("role"), m.get("content"), m.get("tool_calls")
        else:
            role, content, calls = getattr(m, "role", None), getattr(m, "content", None), getattr(m, "tool_calls", None)
        msg = {"role": role, "content": content}
        if calls:
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def _unwrap(value: Any) -> Any:
    """What LiteLLM caches — ``{"timestamp": ..., "response": <JSON>}``, or the response itself — as the response
    dict when it is one (``_answer``'s reading, for oss-0090's ``_finish``)."""
    v = value
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    if isinstance(v, dict) and "response" in v and "choices" not in v:
        v = v["response"]
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return v
    if hasattr(v, "model_dump"):
        v = v.model_dump()
    return v


def _finish(value: Any) -> Optional[str]:
    """oss-0090: how the cached chat response ended (``chat_rules.finish_of``, OpenAI's shape: LiteLLM translates
    every provider's ending to ``finish_reason``, and the response it hands ``set_cache`` carries it — measured on
    litellm 1.96.2 with ``mock_response``); ``FINISH_MISSING`` for a response that says nothing. ``None`` for a value
    that is not a response at all (a plain string), which has no ending to read and is stored as before."""
    from sulci import chat_rules
    v = _unwrap(value)
    return chat_rules.finish_of(v, "openai") if isinstance(v, dict) else None


def _answer(value: Any) -> tuple:
    """oss-0088: (text, is_tool_call) of what LiteLLM caches — ``{"timestamp": ..., "response": <JSON>}``, or the
    response itself. (None, False) when there is no chat answer to read (an embedding, a shape not known)."""
    v = value
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v, False
    if isinstance(v, dict) and "response" in v and "choices" not in v:
        v = v["response"]
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return v, False
    if hasattr(v, "model_dump"):
        v = v.model_dump()
    if not isinstance(v, dict):
        return None, False
    choices = v.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None, False
    msg = choices[0].get("message") or {}
    return msg.get("content"), bool(msg.get("tool_calls") or msg.get("function_call"))


_USER_UNSUPPORTED = object()


class SulciLiteLLMCache(BaseCache):
    """
    Context-aware semantic cache for LiteLLM, backed by Sulci.

    Args:
        cache: An existing :class:`sulci.Cache`, or None to build one.
        namespace_by_model: When True (default), a response cached for one
            model is never served for another — the model name becomes part
            of the Sulci ``tenant_id``. 1.11.0: LiteLLM does not pass the model
            to a sync lookup, so the model is read from
            ``metadata={"sulci_model": ...}``; a call without it shares across
            models, and the adapter says so once per process. Set False to
            share across models and silence that. 1.0.1: on the managed backend
            (``backend="sulci"``) models cannot be kept apart — the Sulci account
            behind the API key is the only partition — so it is turned off
            there with a warning.
        session_key: Which LiteLLM metadata key carries the conversation id
            used for context blending. Defaults to ``"sulci_session_id"``;
            pass it as ``metadata={"sulci_session_id": ...}`` on the call.
        **cache_kwargs: Passed to :class:`sulci.Cache`.

    Mirrors the ``namespace_by_llm`` decision in
    :mod:`sulci.integrations.langchain` deliberately — the two adapters
    should not disagree about isolation defaults.
    """

    def __init__(
        self,
        cache: Optional[Cache] = None,
        *,
        namespace_by_model: bool = True,
        session_key: str = "sulci_session_id",
        **cache_kwargs: Any,
    ) -> None:
        if cache is not None and cache_kwargs:
            raise TypeError(
                "SulciLiteLLMCache() takes either an existing `cache` or "
                "`**cache_kwargs`, not both."
            )
        # oss-0088 (D3): an adapter-built Cache is personalized, so metadata={"sulci_user_id": ...} scopes; a call
        # without it uses the shared scope, exactly as an unpersonalized Cache did.
        if cache is None:
            cache_kwargs.setdefault("personalized", True)
        self.sulci: Cache = cache if cache is not None else Cache(**cache_kwargs)
        # 1.0.1 (G33): the model was the tenant_id, which the managed backend never sent — answers were shared across
        # models while namespace_by_model said otherwise. It now refuses a tenant_id (TypeError), which this adapter
        # would turn into a miss on every call. Say so once and share, as SulciCache's namespace_by_llm does
        # (a log warning, not warnings.warn: a caller's -W error must not turn it into an exception).
        if namespace_by_model and getattr(self.sulci, "_is_remote_transport", False):
            logger.warning(
                "SulciLiteLLMCache: namespace_by_model=True cannot isolate models on the managed backend "
                "(backend='sulci'): the Sulci account behind the API key is the only partition. Responses are shared "
                "across models. Pass namespace_by_model=False to silence this, or use one Sulci account per model."
            )
            namespace_by_model = False
        self.namespace_by_model = namespace_by_model
        self.session_key = session_key
        self._usage_warned = False   # oss-0053: say once that counts could not be read, not on every set
        self._model_warned = False   # oss-0088: say once that a call without sulci_model shares across models
        self._user_warned = False    # oss-0088: say once that sulci_user_id needs a personalized Cache

    # ── helpers ──────────────────────────────────────────────────────────
    def _tenant(self, **kwargs: Any) -> Optional[str]:
        """The model scope. oss-0088 (D6): from ``metadata={"sulci_model": ...}``, which LiteLLM hands a sync lookup
        as well as the store; ``kwargs["model"]`` reaches only the store and the async lookup, so scoping by it
        stored under the model and looked up under nothing (no sync call was ever served)."""
        if not self.namespace_by_model:
            return None
        meta = kwargs.get("metadata") or {}
        model = meta.get("sulci_model") if isinstance(meta, dict) else None
        if model:
            return str(model)
        if not self._model_warned:
            self._model_warned = True
            logger.warning(
                "SulciLiteLLMCache: LiteLLM does not pass the model to a cache lookup, so answers are shared across "
                "models. Pass metadata={'sulci_model': <model>} on calls whose models must not share, or "
                "namespace_by_model=False to silence this."
            )
        return None

    def _user(self, **kwargs: Any) -> Any:
        """oss-0088 (D3): ``metadata={"sulci_user_id": ...}``. With a Cache that is not personalized the id would be
        ignored and the answer shared, so the call is not cached instead (said once)."""
        meta = kwargs.get("metadata") or {}
        user = meta.get("sulci_user_id") if isinstance(meta, dict) else None
        if not user:
            return None
        if not getattr(self.sulci, "personalized", False):
            if not self._user_warned:
                self._user_warned = True
                logger.warning(
                    "SulciLiteLLMCache: metadata['sulci_user_id'] needs a Cache built with personalized=True; "
                    "those calls are not cached."
                )
            return _USER_UNSUPPORTED
        return str(user)

    def _scope(self, **kwargs: Any) -> tuple:
        """oss-0088: (key, scope kwargs for Cache.get/set, reason). key is None when the cache must not be used;
        reason says why. A chat call (``messages``) applies sulci.chat_rules; an ``input`` call keeps 1.10.0's key.
        oss-0114: neither is cached when the call searches the web."""
        from sulci import chat_rules
        meta = kwargs.get("metadata")
        if (chat_rules.searches_the_web(kwargs.get("model"), kwargs)
                or chat_rules.searches_the_web(meta.get("sulci_model") if isinstance(meta, dict) else None)):
            return None, {}, "web_search"
        messages = kwargs.get("messages")
        session = self._session(**kwargs)
        if not messages:
            prompt = _prompt_from_kwargs(**kwargs)
            if prompt is None:
                return None, {}, "no_prompt"
            return prompt, {"tenant_id": self._tenant(**kwargs), "session_id": session}, None
        msgs = _chat_messages(messages)
        body: dict = {"messages": msgs}
        for field in ("tools", "functions", "n", "stream"):   # seen by the store only; a sync lookup never sees them
            if field in kwargs:
                body[field] = kwargs[field]
        decision = chat_rules.classify(body, standalone=self._standalone(**kwargs), in_session=bool(session))
        if not decision.cacheable:
            return None, {}, decision.reason
        fp = chat_rules.scope_fingerprint({"messages": msgs})   # the system prompt: both sides see the messages
        if fp and getattr(self.sulci, "_is_remote_transport", False):
            return None, {}, "fingerprint_on_managed"
        user = self._user(**kwargs)
        if user is _USER_UNSUPPORTED:
            return None, {}, "user_unsupported"
        parts = [p for p in (self._tenant(**kwargs), f"fp{fp}" if fp else None) if p]
        scope = {"tenant_id": "::".join(parts) if parts else None, "session_id": session}
        if user:
            scope["user_id"] = user
        return decision.query, scope, None

    def _standalone(self, **kwargs: Any) -> bool:
        """oss-0051: ``metadata={"sulci_standalone": True}`` stores this call's answer even when its session already
        holds a turn (sulci 1.1.1 stores no follow-up otherwise)."""
        meta = kwargs.get("metadata") or {}
        return isinstance(meta, dict) and meta.get("sulci_standalone") is True

    def _session(self, **kwargs: Any) -> Optional[str]:
        meta = kwargs.get("metadata") or {}
        if isinstance(meta, dict):
            sid = meta.get(self.session_key)
            if sid:
                return str(sid)
        return None

    def _usage(self, value: Any, **kwargs: Any) -> Optional[dict]:
        """oss-0053: the response's token counts, checked, on the managed backend only — else None. Never raises:
        the response has been paid for, and it is stored whether or not its counts are. None for a streamed call
        (LiteLLM may have estimated its counts) and for more than one choice (one is served on a hit)."""
        if not getattr(self.sulci, "_is_remote_transport", False):
            return None
        if kwargs.get("stream") or kwargs.get("n") not in (None, 1):
            return None
        raw = _usage_from_value(value)
        if raw is None:
            return None
        try:
            return checked_usage(raw)
        except (TypeError, ValueError) as exc:
            if not self._usage_warned:
                self._usage_warned = True
                logger.warning("sulci set_cache: token counts not recorded (stored without them): %s", exc)
            return None

    @staticmethod
    def _decode(stored: Any) -> Any:
        """Round-trip whatever ``set_cache`` stored back into a response."""
        if stored is None:
            return None
        if isinstance(stored, bytes):
            stored = stored.decode("utf-8")
        if isinstance(stored, str):
            try:
                return json.loads(stored)
            except json.JSONDecodeError:
                return stored
        return stored

    # ── BaseCache contract ───────────────────────────────────────────────
    def get_cache(self, key: str, **kwargs: Any) -> Any:
        prompt, scope, reason = self._scope(**kwargs)
        if prompt is None:
            logger.debug("sulci get_cache: not cached (%s)", reason)
            return None
        try:
            if kwargs.get("messages"):
                # oss-0088: B8's identifier guard, E42's answer never answers E24. oss-0113: inside the lookup, so a hit
                # it turns away counts as a miss, and then an answer kept for this very question.
                from sulci import _same_question, chat_rules

                def allowed(stored):
                    text, _tool = _answer(stored)
                    return not isinstance(text, str) or chat_rules.answer_allowed(prompt, text)
                resp, similarity, _depth = _same_question.lookup(self.sulci, prompt, allowed, **scope)
            else:
                resp, similarity, _depth = self.sulci.get(prompt, **scope)
        except Exception as exc:
            logger.warning("sulci get_cache failed, treating as miss: %s", exc)
            return None

        # LiteLLM's own semantic caches surface the score this way; match it
        # so existing dashboards keep working.
        kwargs.setdefault("metadata", {})["semantic-similarity"] = (
            similarity if resp is not None else 0.0
        )
        return self._decode(resp)

    def set_cache(self, key: str, value: Any, **kwargs: Any) -> None:
        prompt, scope, reason = self._scope(**kwargs)
        if prompt is None:
            logger.debug("sulci set_cache: not stored (%s)", reason)
            return
        own = None
        if kwargs.get("messages"):
            # oss-0088: a tool call, a refusal, an answer naming other identifiers and an answer with personal
            # details are not stored (the proxy's store rules).
            from sulci import _same_question, chat_rules
            text, tool_call = _answer(value)
            if tool_call or not isinstance(text, str) or not text.strip():
                return
            # oss-0090 (1.12.0): only an answer the model finished normally (finish_reason "stop"), as the proxy.
            why = chat_rules.finish_blocks(_finish(value))
            if why:
                logger.debug("sulci set_cache: not stored (%s)", why)
                return
            may, own = _same_question.how_to_store(
                self.sulci, prompt, text, tenant_id=scope.get("tenant_id"), user_id=scope.get("user_id"))
            if chat_rules.is_refusal(text) or not may or chat_rules.personal_details(text):
                return
        try:
            payload = (
                value
                if isinstance(value, str)
                else json.dumps(value, default=str)
            )
        except (TypeError, ValueError) as exc:
            logger.warning("sulci set_cache: unserialisable value: %s", exc)
            return
        try:
            extra = {"standalone": True} if self._standalone(**kwargs) else {}   # oss-0051
            usage = self._usage(value, **kwargs)   # oss-0053
            if usage is not None and accepts_usage(self.sulci.set):
                extra["usage"] = usage
            if own is None:
                self.sulci.set(prompt, payload, **scope, **extra)
            else:                                   # oss-0113: for this question only
                self.sulci._set(prompt, payload, own_scope=own, **scope, **extra)
        except SulciSessionError as exc:
            logger.warning("sulci set_cache: the conversation turn was not recorded: %s", exc)   # says whether stored (oss-0049)
        except Exception as exc:
            logger.warning("sulci set_cache failed: %s", exc)

    async def async_get_cache(self, key: str, **kwargs: Any) -> Any:
        # sulci.Cache is sync; keep the event loop free.
        return await asyncio.get_running_loop().run_in_executor(
            None, lambda: self.get_cache(key, **kwargs)
        )

    async def async_set_cache(self, key: str, value: Any, **kwargs: Any) -> None:
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: self.set_cache(key, value, **kwargs)
        )

    async def async_set_cache_pipeline(
        self, cache_list: list, **kwargs: Any
    ) -> None:
        for entry in cache_list:
            try:
                k, v = entry
            except (TypeError, ValueError):
                continue
            await self.async_set_cache(k, v, **kwargs)

    def disconnect(self) -> None:  # pragma: no cover - parity with BaseCache
        pass

    # ── observability ────────────────────────────────────────────────────
    def stats(self) -> dict:
        """Passthrough to :meth:`sulci.Cache.stats`."""
        return self.sulci.stats()


def install(
    cache: Optional[Cache] = None,
    *,
    namespace_by_model: bool = True,
    session_key: str = "sulci_session_id",
    **cache_kwargs: Any,
) -> "SulciLiteLLMCache":
    """
    Wire Sulci in as LiteLLM's cache and return the adapter.

    Constructs a ``litellm.caching.Cache`` (any type — the inner
    implementation is immediately replaced) and swaps in
    :class:`SulciLiteLLMCache`. See the module docstring for why this is the
    injection point rather than a ``type="custom"`` argument.
    """
    import litellm
    from litellm.caching import Cache as _LiteLLMCache

    adapter = SulciLiteLLMCache(
        cache,
        namespace_by_model=namespace_by_model,
        session_key=session_key,
        **cache_kwargs,
    )
    container = _LiteLLMCache(type="local")
    container.cache = adapter
    litellm.cache = container
    return adapter
