# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci.proxy.app
────────────────
An OpenAI- and Anthropic-compatible HTTP shim that caches on the way through.

This is the zero-code-change door. Point any SDK, CLI or containerised agent
at this process and every model call it makes is cached — no import, no
adapter, no cooperation from the caller:

    export OPENAI_BASE_URL=http://localhost:8787/v1
    export ANTHROPIC_BASE_URL=http://localhost:8787

Run:
    sulci-proxy --backend sqlite --db-path ./sulci_db --port 8787

Install:
    pip install "sulci[sqlite,proxy]"
    # which installs: sulci + fastapi + uvicorn (httpx is already mandatory), and the
    # local embedder the default sqlite backend needs. "sulci[proxy]" alone cannot
    # start with a local backend: sentence-transformers is missing (oss-0089).

DESIGN DECISIONS, so they are not re-litigated
──────────────────────────────────────────────
1. **Streams are learned from (1.16.0, oss-0105) and answered from the cache (1.17.0, oss-0107).** A request with
   ``"stream": true`` is read by the rules as the same request unstreamed and looked up in the same scope. It is
   forwarded as it arrives, unchanged and unbuffered, and ``sulci.proxy.streams.StreamReader`` reads the same bytes
   beside it. Only when the stream ends with the provider's end marker is the assembled answer stored, with the checks
   a non-streamed answer gets; one cut off, broken off or over 64 KB of text is not (``stream_incomplete``,
   ``stream_too_long``, ``stream_unreadable``). The same question is then a hit, streamed or not, whichever way it was
   first asked. A hit on a stream is a stream in the route's own format, with the headers of any hit
   (``openai_stream``, ``anthropic_stream``): the provider's events in their order, the text in pieces of at most 40
   characters, zero usage (no tokens were used), and no pause between pieces, since arriving at once is the point.
   Before 1.17.0 a stream the cache could answer went to the model (``bypass``, ``stream``); before 1.16.0 every
   stream passed through uncached.
2. **Only the last user turn is embedded**, with prior turns supplied as
   session context — that is what ``context_window`` is for. Embedding the
   whole flattened transcript would make every turn a unique key and defeat
   the cache. A miss after a session's first turn is a follow-up: answered,
   recorded, not stored (``x-sulci-cache: miss-followup``) unless the request
   sends ``x-sulci-standalone: true`` (1.2.0).
3. **Tool-call responses are not cached.** A response with ``tool_calls`` /
   ``tool_use`` is a control-flow instruction whose arguments are usually
   state-dependent. Serving a stale one sends an agent to the wrong file.
4. **Auth headers are forwarded, never stored or logged.** The proxy holds
   no credentials of its own. Its own ``x-sulci-*`` request headers are
   stripped before forwarding (1.2.0; before, tenant and session ids went to
   the provider on every miss).

   ⚠️  **BUT A CACHE HIT IS NOT AUTHENTICATED.** The Authorization header is
   forwarded upstream only on a MISS. On a hit the response is served from
   the store and the header is never checked by anyone — so an invalid,
   expired or absent key still returns 200 for any question already in the
   cache. This is inherent to every caching proxy (LiteLLM, Portkey and
   Helicone all share it) and it is why `--host` defaults to `127.0.0.1`.
   Treat read access to the proxy as equivalent to read access to the cache
   contents. Do not bind it to 0.0.0.0 on a shared network without putting
   your own authentication in front of it.
5. **Token counts on the managed backend (1.3.0, oss-0053).** On ``--backend sulci`` a stored reply carries the
   upstream response's own ``usage`` (OpenAI ``prompt_tokens`` / ``completion_tokens``, Anthropic ``input_tokens``
   plus prompt-cache counts / ``output_tokens``), so every later hit on it is credited to the dashboard's Tokens
   Saved — the whole call's counts, because a hit avoids the whole call. A finished stream that is stored carries
   the counts the stream reported, if any (decision 1); tool-call replies are never stored (decision 3); a reply with more than one choice (``n`` > 1)
   is stored without counts — one choice is cached, so the call's counts would over-credit every hit; a reply whose
   ``usage`` cannot be read is stored without counts. Local backends are sent none: they store no counts (self-hosted Tokens Saved would be a
   telemetry change — sulci-platform #822).
6. **The cache key includes the model** unless ``--share-across-models``.
   1.0.1: not on the managed backend (``--backend sulci``), whose partition is the Sulci account behind the API key
   (every key on one account shares its cache) — there the proxy shares across models (with a warning) and answers
   ``x-sulci-tenant-id`` with 400.

7. **Observe mode (1.5.0, oss-0070): ``--observe``.** Every call goes upstream and the upstream answer is returned;
   the Cache records what it would have served (``sulci.observe``) and ``x-sulci-observe`` says so: ``would-hit``,
   ``would-miss`` or ``would-refuse``. The upstream's token counts are recorded with it (what a hit would have
   saved), on a local backend too. A stream is looked up like any call (1.16.0), so it gets a verdict too. Refused with
   ``--backend sulci``: there the key's Observe mode in the dashboard does it.

8. **The hosted chat route's rules (1.10.0, oss-0086).** ``sulci.chat_rules`` decides, per request, whether the cache
   may be used at all, as Sulci Cloud's chat completions route does on the server. Without ``x-sulci-session-id`` only
   a conversation's first question is looked up or stored: before 1.10.0 a request carrying earlier turns was keyed
   on its last user message alone, so a chat app that only set a base URL could be served another conversation's
   follow-up answer, and a tool loop's final answer was stored under the original question (F1, 2026-10-30).
   Follow-up words, questions about one record or right now, personal details anywhere in the request, requests
   offering tools and calls that search the web (``web_search``, oss-0114, 1.18.1) never touch the cache, streamed or
   not (decision 1); refusals, answers naming other identifiers or quantities and answers carrying personal details are never stored; a hit naming others is turned away. An answer that fails only
   on an amount or a clock time is kept for the same question alone (oss-0113, 1.18.0). The system prompt and the
   answer-shaping settings are part of the scope (``tenant::model::fp<16 hex>``, F2) on a local backend; on
   ``--backend sulci``, which refuses ``tenant_id``, such a request is not cached (``fingerprint_on_managed``).
   ``x-sulci-user-id`` scopes to one end user (a proxy-built Cache is personalized; an injected one that is not
   answers the header with 400). ``x-sulci-reason`` says why a response skipped the cache. With
   ``x-sulci-session-id`` the first-question rule gives way to the library's session rules (oss-0086 D3).

9. **Only a finished answer is stored (1.12.0, oss-0090).** A reply whose OpenAI ``finish_reason`` is not ``stop``,
   or whose Anthropic ``stop_reason`` is not ``end_turn`` / ``stop_sequence`` (``max_tokens``, ``refusal``,
   ``pause_turn``, anything unknown), or that reports none, is answered and not stored: ``x-sulci-cache:
   miss-uncacheable``, ``x-sulci-reason: finish_length`` (``finish_content_filter``, ``finish_missing``, …), as the
   hosted route's ``_not_storable``. Until 1.12.0 such a reply was stored and every later hit served it labelled
   ``stop`` / ``end_turn``: an answer cut off at 200 tokens went to a request that allowed 4,000, as if complete. The
   token limit is still not part of the scope (``sulci.chat_rules._NOT_SETTINGS``).

10. **The per-call feed (1.13.0, oss-0092): ``GET /calls``.** The last ``calls`` calls (default 200; ``--calls 0`` turns it
   off and the route answers 404), oldest first, each with what this proxy returned: ``x-sulci-cache``,
   ``x-sulci-reason`` and ``x-sulci-observe``, the similarity of a hit, the HTTP status, the time and the model name.
   ``?since=<seq>`` returns only newer calls and ``?limit=`` caps them. **No request or response text, and no tenant,
   user or session id**: whether the call carried each header is a boolean. Kept in memory only, so a restart empties
   it (``seq`` starts again at 1). ``/stats`` gains ``"calls"``: totals by label and by reason since the proxy started.
   It is read like ``/stats``, with no authentication (decision 4): it holds less than the cache it sits beside. A stream
   is recorded when it ends (1.16.0), so its ``ms`` is the time to its last byte and its label is the store's outcome,
   or ``hit`` for one answered from the cache (1.17.0).

11. **Any OpenAI-compatible provider (oss-0095): ``--openai-base-url``.** It takes exactly what an OpenAI SDK's
   ``base_url`` takes, and a miss on ``/v1/chat/completions`` is forwarded to ``<base>/chat/completions``. So a
   provider's documented base URL is pasted unchanged: Gemini's ``https://generativelanguage.googleapis.com/v1beta/openai/``
   forwards to ``…/v1beta/openai/chat/completions``. ``--openai-upstream`` keeps its meaning (a host, to which
   ``/v1/chat/completions`` is appended); giving both is refused. The caching rules do not change with the provider.

⚠️  CORRECTNESS WARNING — the one that matters in CI.
    A cached answer is keyed on the prompt. The repository is not in the
    prompt. A cached "the auth module looks fine" from three commits ago is a
    confidently wrong review of new code. Pass ``x-sulci-tenant-id`` with a
    commit SHA or tree hash for any workload where the answer depends on
    state that changes. The proxy cannot infer this for you.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import httpx
    from fastapi import APIRouter, FastAPI, Request, Response
    from fastapi.responses import JSONResponse, StreamingResponse
except ImportError as _px_err:  # pragma: no cover
    raise ImportError(
        "fastapi and uvicorn are required for sulci.proxy.\n"
        'Install: pip install "sulci[proxy]"\n'
        "or:      pip install fastapi uvicorn"
    ) from _px_err

from sulci import Cache
from sulci import _same_question, chat_rules
from sulci._usage import accepts_usage, checked_usage
from sulci.sessions.errors import SulciSessionError
from sulci.proxy.streams import StreamReader, anthropic_stream, openai_stream

__all__ = ["build_app", "extract_prompt", "is_cacheable_response"]

OPENAI_UPSTREAM_DEFAULT = "https://api.openai.com"
ANTHROPIC_UPSTREAM_DEFAULT = "https://api.anthropic.com"

# Hop-by-hop and length-dependent headers must not be copied verbatim.
_STRIP_RESPONSE_HEADERS = {
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}
_STRIP_REQUEST_HEADERS = {"host", "content-length", "accept-encoding"}
# oss-0051: the proxy's own headers (x-sulci-tenant-id, x-sulci-session-id, x-sulci-standalone) are for the proxy.
# Before oss-0051 they were forwarded to OpenAI / Anthropic with every miss — an app's tenant and conversation ids
# sent to the provider. Stripped by prefix, so a future x-sulci-* header cannot leak either.
_STRIP_REQUEST_PREFIX = "x-sulci-"
# oss-0051: why a miss was not cached, from Cache._set's reason (self-hosted only; the managed transport does not say).
_SKIP_LABELS = {"context_dependent": "miss-followup", "session_unavailable": "miss-session-unavailable"}


def usage_from_payload(payload: Any) -> Optional[dict]:
    """oss-0053: the upstream response's own token counts, checked — or None when it has none or they cannot be
    read. Never raises: by now the call has been paid for, and the reply is stored whether or not its counts are."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("usage")
    if raw is None:
        return None
    try:
        return checked_usage(raw)
    except (TypeError, ValueError) as exc:
        logger.warning("sulci-proxy: the reply's token counts were not recorded: %s", exc)
        return None



# ── payload helpers ──────────────────────────────────────────────────────
def _text_from_content(content: Any) -> str:
    """Flatten OpenAI/Anthropic content, which may be str or block list."""
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
    return "\n".join(parts)


def extract_prompt(body: dict) -> Optional[str]:
    """
    Return the text to embed: the LAST user turn.

    Returns None when there is no user turn to key on, which the caller
    must treat as "do not cache this request" rather than as an error.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        text = _text_from_content(msg.get("content")).strip()
        if text:
            return text
    return None


def is_cacheable_response(payload: dict) -> bool:
    """
    False for tool-calling responses — see design decision 3.
    """
    if not isinstance(payload, dict):
        return False
    # OpenAI
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or {}
        if isinstance(message, dict) and message.get("tool_calls"):
            return False
        if choice.get("finish_reason") == "tool_calls":
            return False
    # Anthropic
    if payload.get("stop_reason") == "tool_use":
        return False
    for block in payload.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            return False
    return True


def _openai_envelope(text: str, model: str) -> dict:
    return {
        "id": "chatcmpl-sulci-cached",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        # Zero, honestly: no tokens were consumed upstream. Billing
        # reconciliations depend on this not being a fabricated number.
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _anthropic_envelope(text: str, model: str) -> dict:
    return {
        "id": "msg_sulci_cached",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def _openai_text(payload: dict) -> Optional[str]:
    for choice in payload.get("choices") or []:
        if isinstance(choice, dict):
            msg = choice.get("message") or {}
            if isinstance(msg, dict):
                text = _text_from_content(msg.get("content"))
                if text:
                    return text
    return None


def _anthropic_text(payload: dict) -> Optional[str]:
    text = _text_from_content(payload.get("content"))
    return text or None


# ── app ──────────────────────────────────────────────────────────────────
# ── oss-0092 (1.13.0): the per-call feed (design decision 10) ───────────────────────────────────────────────────────

CALLS_DEFAULT = 200
CALLS_MAX = 10_000


class _CallFeed:
    """The last ``capacity`` calls' labels, in memory. Never request or response text, never an id."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._ring: "collections.deque[dict]" = collections.deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._seq = 0
        self.dropped = 0
        self.by_cache: "collections.Counter[str]" = collections.Counter()
        self.by_reason: "collections.Counter[str]" = collections.Counter()

    def add(self, record: dict) -> None:
        with self._lock:
            self._seq += 1
            record["seq"] = self._seq
            if len(self._ring) == self.capacity:
                self.dropped += 1
            self._ring.append(record)
            self.by_cache[record["cache"] or "none"] += 1
            if record["reason"]:
                self.by_reason[record["reason"]] += 1

    def page(self, since: int, limit: int) -> dict:
        with self._lock:
            newer = [dict(r) for r in self._ring if r["seq"] > since][:limit]
            return {"calls": newer, "next": newer[-1]["seq"] if newer else max(since, 0),
                    "dropped": self.dropped, "capacity": self.capacity}

    def totals(self) -> dict:
        with self._lock:
            return {"total": self._seq, "by_cache": dict(self.by_cache), "by_reason": dict(self.by_reason),
                    "dropped": self.dropped}


def _feed_capacity(calls: Any) -> int:
    if isinstance(calls, bool) or not isinstance(calls, int) or not 0 <= calls <= CALLS_MAX:
        raise ValueError(f"calls must be an int from 0 (off) to {CALLS_MAX}, not {calls!r}")
    return calls


def build_app(
    cache: Optional[Cache] = None,
    *,
    openai_upstream: Optional[str] = None,
    anthropic_upstream: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    share_across_models: bool = False,
    timeout: float = 600.0,
    client: Optional[Any] = None,
    calls: int = CALLS_DEFAULT,
    **cache_kwargs: Any,
) -> FastAPI:
    """
    Build the proxy app.

    Args:
        cache: An existing :class:`sulci.Cache`, or None to build one.
        openai_upstream / anthropic_upstream: The host misses are forwarded to; the route's own path is appended.
        openai_base_url: Instead of ``openai_upstream``, an OpenAI SDK ``base_url``; misses go to
            ``<openai_base_url>/chat/completions`` (oss-0095, design decision 11). Not with ``openai_upstream``.
        share_across_models: If True, drop the model from the cache scope.
        client: Inject an ``httpx.AsyncClient`` (used by the test suite).
        calls: How many recent calls ``GET /calls`` keeps (1.13.0, design decision 10); 0 turns the feed off.
        **cache_kwargs: Passed to :class:`sulci.Cache`.
    """
    capacity = _feed_capacity(calls)
    # oss-0095 (design decision 11): an SDK-style base URL, or the host as before. Checked
    # before the Cache is built, so a misconfigured proxy stops before it loads the embedding model. Both is ambiguous: refused.
    openai_base_url = openai_base_url or os.environ.get("SULCI_OPENAI_BASE_URL") or None
    openai_host = openai_upstream or os.environ.get("SULCI_OPENAI_UPSTREAM") or None
    if openai_base_url and openai_host:
        raise ValueError(
            "sulci-proxy: give --openai-base-url (SULCI_OPENAI_BASE_URL) or --openai-upstream "
            "(SULCI_OPENAI_UPSTREAM), not both: the base URL is an SDK's base_url (…/chat/completions is appended), "
            "the upstream is a host (/v1/chat/completions is appended)."
        )
    if openai_base_url:
        if not openai_base_url.startswith(("http://", "https://")):
            raise ValueError(f"sulci-proxy: --openai-base-url must start with http:// or https://, not {openai_base_url!r}")
        openai_target = openai_base_url.rstrip("/") + "/chat/completions"
    else:
        openai_target = (openai_host or OPENAI_UPSTREAM_DEFAULT).rstrip("/") + "/v1/chat/completions"
    openai_upstream = openai_target  # kept for anything that reads the name
    if cache is not None and cache_kwargs:
        raise TypeError(
            "build_app() takes either an existing `cache` or `**cache_kwargs`, "
            "not both."
        )
    # oss-0086: a proxy-built Cache is personalized, so x-sulci-user-id scopes. A request without the header uses
    # user_id=None, the shared scope, exactly as an unpersonalized Cache did: nothing changes for it.
    if cache is None:
        cache_kwargs.setdefault("personalized", True)
    sulci_cache = cache if cache is not None else Cache(**cache_kwargs)
    personalized = bool(getattr(sulci_cache, "personalized", False))
    # Cache.get's accept= (oss-0064) on a plain local Cache; the managed backend refuses it, and a subclass may not take
    # it, so there the identifier guard runs on the returned hit instead.
    can_accept = type(sulci_cache).get is Cache.get and "get" not in vars(sulci_cache)
    # 1.0.1 (G33): the managed backend's partition is the Sulci account behind the API key. Model scoping cannot exist there (it was a
    # tenant_id, never sent): share across models and say so. A tenant header is refused per request below.
    managed = bool(getattr(sulci_cache, "_is_remote_transport", False))
    # 1.5.0 (oss-0070): a Cache built with observe=True (the Cache refuses it on the managed backend).
    observing = getattr(sulci_cache, "_observer", None) is not None
    if managed and not share_across_models:
        logger.warning("sulci-proxy: --backend sulci cannot scope by model (the Sulci account behind the API key is the only partition); "
                       "responses are shared across models. Pass --share-across-models to silence this.")
        share_across_models = True

    anthropic_upstream = (
        anthropic_upstream
        or os.environ.get("SULCI_ANTHROPIC_UPSTREAM")
        or ANTHROPIC_UPSTREAM_DEFAULT
    ).rstrip("/")
    anthropic_target = anthropic_upstream + "/v1/messages"

    app = FastAPI(title="sulci-proxy", version="1")
    app.state.cache = sulci_cache
    app.state.client = client or httpx.AsyncClient(timeout=timeout)
    feed = _CallFeed(capacity) if capacity else None
    app.state.calls = feed
    router = APIRouter()

    def _standalone(request: Request) -> bool:
        """oss-0051: ``x-sulci-standalone: true`` (or 1 / yes) says the request's last user turn stands on its own —
        a self-contained rewrite of a follow-up, or an agent prompt carrying its own state — so its answer is stored
        even when ``x-sulci-session-id`` already holds a turn (sulci 1.1.1 stores no follow-up otherwise)."""
        return (request.headers.get("x-sulci-standalone") or "").strip().lower() in ("1", "true", "yes")

    def _scope(request: Request, body: dict) -> tuple:
        tenant = request.headers.get("x-sulci-tenant-id") or None   # 0.9.3: an empty header is no tenant
        if not share_across_models:
            model = str(body.get("model") or "")
            tenant = f"{tenant}::{model}" if tenant else model or None
        return tenant, request.headers.get("x-sulci-session-id")

    def _fwd_headers(request: Request) -> dict:
        return {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _STRIP_REQUEST_HEADERS and not k.lower().startswith(_STRIP_REQUEST_PREFIX)
        }

    async def _passthrough(request: Request, upstream: str, path: str, raw: bytes, reason: str,
                           label: str = "bypass", extra: Optional[dict] = None):
        """Forward verbatim. Used for a stream the cache may not answer (tools, a follow-up, …) and for a body that is
        not a JSON object (``unreadable``). oss-0104: ``reason`` goes out as ``x-sulci-reason`` beside the label, as
        every other bypass says why (1.10.0); the feed records it from the header."""
        req = app.state.client.build_request(
            request.method,
            upstream,
            content=raw,
            headers=_fwd_headers(request),
            params=dict(request.query_params),
        )
        resp = await app.state.client.send(req, stream=True)
        headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in _STRIP_RESPONSE_HEADERS
        }
        headers["x-sulci-cache"] = label
        headers["x-sulci-reason"] = reason
        headers.update(extra or {})
        # oss-0105: decoded bytes. Content-Encoding is stripped above (and the forwarded request carries httpx's own
        # Accept-Encoding), so forwarding aiter_raw() would hand the caller compressed bytes it can't read.
        return StreamingResponse(
            resp.aiter_bytes(),
            status_code=resp.status_code,
            headers=headers,
            background=None,
        )

    async def _tee(request: Request, upstream: str, raw: bytes, api: str, observed, guard_reason, store,
                   path: str = "") -> Response:
        """oss-0105 (1.16.0, M3 step A): a cacheable streamed miss. Every chunk reaches the caller as it arrives,
        unchanged and unbuffered (decoded: Content-Encoding is stripped, as in _passthrough); a StreamReader reads the
        same chunks beside it. Once the provider's end marker has been passed on, the assembled answer goes to STORE
        with the checks a non-streamed answer gets; without the marker nothing is stored. oss-0109 (1.17.1): the marker
        decides, not the end of the connection. A provider closes a moment after it, and the OpenAI SDK hangs up as
        soon as it has read it, so waiting for the close lost the answer. The
        headers go out first, so they say what was known then (``miss``, an observe verdict); the store's outcome
        (``miss-uncacheable`` with its reason, a follow-up label) reaches the feed and /stats, which record a stream
        when it ends: its ``ms`` is the time to the last byte."""
        req = app.state.client.build_request(
            "POST", upstream, content=raw, headers=_fwd_headers(request), params=dict(request.query_params))
        try:
            resp = await app.state.client.send(req, stream=True)
        except Exception as exc:
            logger.error("upstream request failed: %s", exc)
            return JSONResponse(
                {"error": {"message": f"upstream request failed: {exc}", "type": "sulci_proxy_error"}},
                status_code=502, headers={"x-sulci-cache": "error"})
        headers = {k: v for k, v in resp.headers.items() if k.lower() not in _STRIP_RESPONSE_HEADERS}
        headers["x-sulci-cache"] = "miss"
        if guard_reason:
            headers["x-sulci-reason"] = guard_reason
        if observed:
            headers["x-sulci-observe"] = observed.replace("_", "-")
        reader = StreamReader(api) if resp.status_code == 200 else None
        started = getattr(request.state, "sulci_started", None) or time.monotonic()

        def settle():
            """Store the answer, or say why not, and record the call. Once per stream."""
            final = dict(headers)
            if reader is not None:
                why_not = reader.why_not()
                if why_not:
                    final["x-sulci-cache"] = "miss-uncacheable"
                    final["x-sulci-reason"] = why_not
                else:
                    try:
                        store(reader.payload(), final)
                    except Exception as exc:  # pragma: no cover - a store must never break a call
                        logger.warning("sulci store failed: %s", exc)
            if feed is not None:
                try:
                    feed.add(_record_of(request, path, final, resp.status_code, started))
                except Exception as exc:  # pragma: no cover - the feed must never break a call
                    logger.warning("sulci-proxy: the call feed could not record a call: %s", type(exc).__name__)

        async def forward():
            settled = False
            try:
                async for chunk in resp.aiter_bytes():
                    if reader is not None and not settled:
                        reader.feed(chunk)
                    yield chunk
                    if reader is not None and reader.done and not settled:
                        settled = True      # before the caller's next request, which can follow the marker at once
                        settle()
            finally:
                if not settled:             # no marker, not read, or the caller hung up on the marker itself
                    settle()
                await resp.aclose()

        response = StreamingResponse(forward(), status_code=resp.status_code, headers=headers)
        response.sulci_records_itself = True
        return response

    def _hit_stream(request: Request, path: str, body: dict, api: str, text: str, model: str,
                    headers: dict) -> Response:
        """oss-0107 (1.17.0, M3 step B): a hit on a streamed request, as a stream in the route's format. The feed
        records it when it ends, as any stream (decision 10), including one whose caller left before the end."""
        if api == "anthropic":
            events = anthropic_stream(text, model)
        else:
            options = body.get("stream_options")
            events = openai_stream(text, model, isinstance(options, dict) and bool(options.get("include_usage")))
        started = request.state.sulci_started

        async def send():
            try:
                for event in events:
                    yield event
                    # Not a delay: the loop gets a turn, so other calls aren't held up and a caller who left is
                    # noticed. Nothing here waits, so without it the whole answer is written to a closed socket.
                    await asyncio.sleep(0)
            finally:
                if feed is not None:
                    try:
                        feed.add(_record_of(request, path, headers, 200, started))
                    except Exception as exc:  # pragma: no cover - the feed must never break a call
                        logger.warning("sulci-proxy: the call feed could not record a call: %s", type(exc).__name__)

        response = StreamingResponse(send(), headers={**headers, "cache-control": "no-cache"},
                                     media_type="text/event-stream")
        response.sulci_records_itself = True
        return response

    async def _handle(request: Request, path: str, upstream: str, envelope, text_of) -> Response:
        """oss-0092: every call goes through here, so the feed records exactly what the caller was answered."""
        started = time.monotonic()
        request.state.sulci_started = started
        response = await _handle_call(request, path, upstream, envelope, text_of)
        if feed is not None and not getattr(response, "sulci_records_itself", False):
            try:
                feed.add(_record(request, path, response, started))
            except Exception as exc:  # pragma: no cover - the feed must never break a call
                logger.warning("sulci-proxy: the call feed could not record a call: %s", type(exc).__name__)
        return response

    def _record(request: Request, path: str, response: Response, started: float) -> dict:
        return _record_of(request, path, response.headers, response.status_code, started)

    def _record_of(request: Request, path: str, h, status: int, started: float) -> dict:
        model = None
        try:
            body = json.loads(request._body) if getattr(request, "_body", b"") else {}
            if isinstance(body, dict) and isinstance(body.get("model"), str):
                model = body["model"][:120]
        except Exception:
            model = None
        similarity = None
        raw_sim = h.get("x-sulci-similarity") if h.get("x-sulci-cache") == "hit" else (
            getattr(request.state, "sulci_similarity", None) if h.get("x-sulci-observe") else None)
        try:
            similarity = round(float(raw_sim), 4) if raw_sim is not None else None
        except (TypeError, ValueError):
            similarity = None
        return {
            "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "route": path,
            "model": model,
            "cache": h.get("x-sulci-cache"),
            "reason": h.get("x-sulci-reason"),
            "observe": h.get("x-sulci-observe"),
            "similarity": similarity,
            "status": status,
            "ms": round((time.monotonic() - started) * 1000),
            "scoped": {k: bool((request.headers.get(f"x-sulci-{k}-id") or "").strip())
                       for k in ("session", "user", "tenant")},
        }

    async def _handle_call(
        request: Request, path: str, upstream: str, envelope, text_of
    ) -> Response:
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {}

        # 1.0.1 (G33): on the managed backend a tenant header cannot be honoured — refuse it rather than share one
        # tenant's answers with another, before anything (a streaming passthrough included) goes upstream.
        if managed and request.headers.get("x-sulci-tenant-id"):
            message = ("x-sulci-tenant-id is not supported with the managed backend (--backend sulci): the Sulci "
                       "account behind the API key is the only partition, and every key on one account shares one "
                       "cache. Run one proxy per tenant, each with a key from that tenant's own Sulci account. "
                       "Nothing was sent upstream.")
            payload = ({"type": "error", "error": {"type": "invalid_request_error", "message": message}}
                       if path.endswith("/messages") else
                       {"error": {"message": message, "type": "invalid_request_error",
                                  "code": "sulci_tenant_unsupported"}})
            return JSONResponse(payload, status_code=400, headers={"x-sulci-cache": "refused"})

        # oss-0086: x-sulci-user-id scopes the lookup and the store to one user. A Cache that is not personalized would
        # ignore it and serve one user's answer to another: refused, before anything goes upstream.
        user = (request.headers.get("x-sulci-user-id") or "").strip() or None
        if user and not personalized:
            message = ("x-sulci-user-id needs a personalized Cache (Cache(personalized=True)); this proxy was given one "
                       "that is not, so the header would be ignored. Nothing was sent upstream.")
            payload = ({"type": "error", "error": {"type": "invalid_request_error", "message": message}}
                       if path.endswith("/messages") else
                       {"error": {"message": message, "type": "invalid_request_error",
                                  "code": "sulci_user_unsupported"}})
            return JSONResponse(payload, status_code=400, headers={"x-sulci-cache": "refused"})

        if not isinstance(body, dict):
            # 1.5.0 (oss-0070): an observed proxy counts the call it never looked up.
            if observing:
                sulci_cache._observe_note("unreadable_body")
            return await _passthrough(request, upstream, path, raw, "unreadable")

        api = "anthropic" if path.endswith("/messages") else "openai"
        # oss-0105 (1.16.0, M3 step A, design decision 1): a streamed request is read by the rules as the same request
        # unstreamed, so it is looked up in the same scope, and its finished answer can be stored. "stream" and
        # "stream_options" only say how the answer travels: a hit travels the same way (oss-0107).
        streaming = bool(body.get("stream"))
        rules_body = {k: v for k, v in body.items() if k not in ("stream", "stream_options")} if streaming else body

        tenant, session = _scope(request, body)
        model = str(body.get("model") or "")
        # oss-0086: the hosted chat route's rules (sulci.chat_rules). A request the cache may not answer is forwarded
        # and nothing is stored; x-sulci-cache says which kind and x-sulci-reason why.
        shaped = chat_rules.request_shape(rules_body, api)
        decision = chat_rules.classify(shaped, standalone=_standalone(request), in_session=bool(session))
        if decision.cacheable and chat_rules.searches_the_web(model, body):
            decision = chat_rules.Decision(False, chat_rules.BYPASS, "web_search")   # oss-0114: its answer is about now
        fp = chat_rules.scope_fingerprint(shaped)
        if decision.cacheable and fp:
            if managed:
                # oss-0086 D2 (a): the managed backend refuses tenant_id, so the system prompt and settings cannot be
                # part of the scope there. Not cached rather than shared across system prompts.
                decision = chat_rules.Decision(False, chat_rules.BYPASS, "fingerprint_on_managed")
            else:
                tenant = f"{tenant}::fp{fp}" if tenant else f"fp{fp}"
        prompt = decision.query if decision.cacheable else None
        skip = None if decision.cacheable else (decision.label, decision.reason)
        if skip and observing:
            sulci_cache._observe_note(decision.reason or "uncacheable")
        guard_reason = None
        observed = None
        if skip and streaming:
            # oss-0105: a stream the cache may not answer goes through unchanged, labelled as the same request
            # unstreamed would be (bypass with tools, miss-followup, …), with its reason.
            return await _passthrough(request, upstream, path, raw, skip[1], label=skip[0])

        if prompt:
            try:
                get_kw = dict(tenant_id=tenant, session_id=session)
                if user:
                    get_kw["user_id"] = user
                if can_accept and not managed:
                    # oss-0086: B8's identifier guard inside the lookup, so a turned-away hit counts as a miss.
                    # oss-0113: and an answer kept for this very question may answer it (sulci/_same_question.py).
                    hit, similarity, depth = _same_question.lookup(
                        sulci_cache, prompt, lambda response, _q=prompt: chat_rules.answer_allowed(_q, response), **get_kw)
                else:
                    hit, similarity, depth = sulci_cache.get(prompt, **get_kw)
            except Exception as exc:
                logger.warning("sulci lookup failed, forwarding: %s", exc)
                hit, similarity, depth = None, 0.0, 0
            if hit is not None and (managed or not can_accept) and not chat_rules.answer_allowed(prompt, hit):
                # The managed backend, or a Cache subclass: the guard runs on the returned hit (the gateway has
                # already counted it as a hit). Forwarded, and the fresh answer stored only if it passes the guard.
                hit, guard_reason = None, "identifier_guard"
            observed = sulci_cache._observe_label() if observing else None
            if observed in ("would_hit", "would_refuse"):
                request.state.sulci_similarity = similarity   # oss-0092: the feed's similarity for a verdict
            if hit is not None:
                hit_headers = {
                    "x-sulci-cache": "hit",
                    "x-sulci-similarity": str(similarity),
                    "x-sulci-context-depth": str(depth),
                }
                if streaming:
                    return _hit_stream(request, path, body, api, hit, model, hit_headers)
                return JSONResponse(envelope(hit, model), headers=hit_headers)

        def _store(payload, headers) -> None:
            """The store decision for an answer the model gave (oss-0105: a non-streamed reply, or a finished stream's
            assembled one): only a finished, non-refusing answer that names the question's identifiers and carries no
            personal details is stored, and HEADERS say what happened."""
            if isinstance(payload, dict) and is_cacheable_response(payload):
                text = text_of(payload)
                # oss-0086: never store a refusal, an answer naming other identifiers than the question, or one that
                # carries personal details (the hosted route's store rules). oss-0090 (1.12.0): nor one the model did
                # not finish normally — cut off by max_tokens, a content filter, an unknown ending, or none reported —
                # checked first, as the hosted route does. A hit is served as finished (stop / end_turn), so only a
                # finished answer may become one.
                why_not = own = None
                if text:
                    why_not = chat_rules.finish_blocks(
                        chat_rules.finish_of(payload, "anthropic" if path.endswith("/messages") else "openai"))
                if text and not why_not:
                    if chat_rules.is_refusal(text):
                        why_not = "refusal"
                    else:
                        # oss-0113: an answer the guard turns away only for an amount or a time is stored for this
                        # question alone, in OWN, a scope only it looks in.
                        may, own = _same_question.how_to_store(
                            sulci_cache, prompt, text, tenant_id=tenant, user_id=user)
                        detail = chat_rules.personal_details(text) if may else None
                        why_not = f"answer_{detail}" if detail else None if may else "identifier_guard"
                if why_not:
                    headers["x-sulci-cache"] = "miss-uncacheable"
                    headers["x-sulci-reason"] = why_not
                    text = None
                if text:
                    try:
                        # oss-0051: standalone from the header; and, for a plain Cache, whether the reply was stored
                        # (Cache._set: False for a follow-up), so the response can say why it was not cached.
                        # Cache._set only for Cache's own set: a subclass override or an instance-wrapped set
                        # (redaction, auditing) must run, and then the outcome cannot be read (label stays "miss").
                        kw = {"standalone": True} if _standalone(request) else {}
                        plain = (type(sulci_cache).set is Cache.set and "set" not in vars(sulci_cache)
                                 and hasattr(sulci_cache, "_set"))
                        # oss-0053: the managed backend only (design decision 5). Not for more than one choice:
                        # one is cached and a hit serves one, so the whole call's counts would over-credit it.
                        one_choice = (body.get("n") in (None, 1)
                                      and len(payload.get("choices") or [None]) <= 1)
                        # 1.5.0 (oss-0070): an observed proxy records them too (what a hit would have saved).
                        usage = usage_from_payload(payload) if (managed or observing) and one_choice else None
                        if usage is not None and (plain or accepts_usage(sulci_cache.set)):
                            kw["usage"] = usage
                        if plain:
                            if user:
                                kw["user_id"] = user
                            _stored, reason = sulci_cache._set(
                                prompt, text, tenant_id=tenant, session_id=session, with_reason=True,
                                own_scope=own, **kw
                            )
                            if reason in _SKIP_LABELS:
                                headers["x-sulci-cache"] = _SKIP_LABELS[reason]
                                headers["x-sulci-reason"] = reason
                        else:
                            if user:
                                kw["user_id"] = user
                            sulci_cache.set(prompt, text, tenant_id=tenant, session_id=session, **kw)
                    except SulciSessionError as exc:
                        if getattr(exc, "reason", None) in _SKIP_LABELS:
                            headers["x-sulci-cache"] = _SKIP_LABELS[exc.reason]
                        logger.warning("sulci: the conversation turn was not recorded: %s", exc)   # the message says whether the reply was stored (oss-0049)
                    except Exception as exc:
                        logger.warning("sulci store failed: %s", exc)
            elif isinstance(payload, dict):
                headers["x-sulci-cache"] = "miss-uncacheable"
                # oss-0105: a tool call says why, as the finish check names it (finish_tool_calls).
                why = chat_rules.finish_blocks(
                    chat_rules.finish_of(payload, "anthropic" if path.endswith("/messages") else "openai"))
                if why:
                    headers["x-sulci-reason"] = why

        if streaming:
            # oss-0105 (M3 step A): forwarded as it arrives, unchanged; the answer is assembled beside it and, if the
            # stream ends cleanly, goes to _store. The feed records the call when the stream ends.
            return await _tee(request, upstream, raw, api, observed, guard_reason, _store, path)

        # Miss — forward and buffer.
        try:
            resp = await app.state.client.request(
                "POST",
                upstream,
                content=raw,
                headers=_fwd_headers(request),
                params=dict(request.query_params),
            )
        except Exception as exc:
            logger.error("upstream request failed: %s", exc)
            return JSONResponse(
                {"error": {"message": f"upstream request failed: {exc}",
                           "type": "sulci_proxy_error"}},
                status_code=502,
                headers={"x-sulci-cache": "error"},
            )

        headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in _STRIP_RESPONSE_HEADERS
        }
        headers["x-sulci-cache"] = "miss"
        if skip:
            headers["x-sulci-cache"] = skip[0]
            headers["x-sulci-reason"] = skip[1]
        elif guard_reason:
            headers["x-sulci-reason"] = guard_reason
        if prompt and observed:
            headers["x-sulci-observe"] = observed.replace("_", "-")   # 1.5.0: would-hit / would-miss / would-refuse

        if resp.status_code == 200 and prompt:
            try:
                payload = resp.json()
            except Exception:
                payload = None
            _store(payload, headers)

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=headers,
            media_type=resp.headers.get("content-type"),
        )

    @router.post("/v1/chat/completions")
    async def openai_chat(request: Request) -> Response:
        return await _handle(
            request,
            "/v1/chat/completions",
            openai_target,
            _openai_envelope,
            _openai_text,
        )

    @router.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        return await _handle(
            request,
            "/v1/messages",
            anthropic_target,
            _anthropic_envelope,
            _anthropic_text,
        )

    @router.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @router.get("/stats")
    async def stats() -> dict:
        try:
            out = sulci_cache.stats()
        except Exception as exc:  # pragma: no cover
            out = {"error": str(exc)}
        if feed is not None and isinstance(out, dict):
            out["calls"] = feed.totals()   # oss-0092: totals by label and by reason since the proxy started
        return out

    @router.get("/calls")
    async def recent_calls(since: int = 0, limit: int = 100):
        """oss-0092 (1.13.0, design decision 10): the last calls' labels, oldest first. No text, no ids."""
        if feed is None:
            return JSONResponse({"error": {"message": "the call feed is off (sulci-proxy --calls 0)",
                                           "type": "sulci_feed_off"}}, status_code=404)
        page = feed.page(since, max(1, min(limit, feed.capacity)))
        page["observing"] = observing
        return page

    app.include_router(router)
    return app
