# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.

"""
sulci/core.py
================
Core semantic cache engine — backend-agnostic, context-aware.

Supports backends : Chroma, Qdrant, FAISS, Redis, SQLite, Milvus
Embedding models  : MiniLM / MPNet / BGE (local, free) or OpenAI API
Context-awareness : sliding window per session, blended embedding lookup
"""
import os
import time
import hashlib
import decimal as _decimal
import inspect
import numbers as _numbers
import importlib
import time as _time
import warnings as _warnings
from typing import Optional, Callable, Any, Union
from collections.abc import Mapping

from sulci.context import ContextWindow
from sulci.context import SessionStore as _BuiltinSessionStore

# v0.5.0 — sessions and sinks protocols (additive; see ADR 0004 + ADR 0007)
from sulci.sessions import SessionStore as SessionStoreProtocol
from sulci.sinks import EventSink, NullSink, CacheEvent
from sulci.sinks.protocol import query_hash as _query_hash

# v0.6.0 — Backend + Embedder protocols for instance injection in Cache.__init__
# (sulci-oss #34 C1c + C1d, umbrella #63). Used only in type hints + isinstance
# dispatch; runtime behavior is duck-typed against the protocol's methods.
from sulci.embeddings.protocol import Embedder
from sulci.backends.protocol   import Backend
from sulci._metadata import checked_metadata
from sulci._usage import checked_usage, finish_of as _finish_of, plain_text, usage_of
from sulci import chat_rules as _chat_rules
from sulci._scope_ids import refuse_reserved_scope
from sulci.sessions.scope import scoped_session_id as _scoped_session_id
from sulci.sessions.scope import user_scope as _user_scope
from sulci.sessions.errors import SulciSessionError
from sulci.errors import SulciErasureError, _short

import logging as _logging
import threading as _threading
_log = _logging.getLogger("sulci")


def _sulci_version() -> Optional[str]:
    """1.5.0 (oss-0070): the installed version, for an observe file's run row."""
    import sys as _sys
    return getattr(_sys.modules.get("sulci"), "__version__", None)


# ── v0.5.2 nudge state (D15) ──────────────────────────────────────────────────
# Module-level so we nudge once per process, regardless of how many Cache
# instances the user creates. Suppression order in cache.stats():
#   1. SULCI_QUIET=1 in env       → never show
#   2. sulci._telemetry_enabled   → already connected, no nudge needed
#   3. _NUDGE_SHOWN already True  → suppressed (one-shot per process)
#   4. cache._query_count < 100   → not enough usage yet
# All four checks are O(1). Nudge writes to stderr, never raises.

_NUDGE_THRESHOLD = 100
_NUDGE_SHOWN     = False

# 1.0.1 (G33): why get() and set() refuse a tenant_id on the managed backend (delete_user() has since 0.10.0).
_MANAGED_TENANT_ID_REFUSED = (
    "tenant_id is not accepted on the managed backend (backend='sulci'): the Sulci account behind the API key is the "
    "partition there, and the gateway has no other (every API key on one account shares one cache). Before 1.0.1 it "
    "was dropped without a word, so entries were shared across every tenant_id passed. Use one Sulci account per "
    "tenant. Nothing was read, written or sent."
)

# oss-0079: set_many's ttl_seconds default -- "the Cache's own", told apart from None ("never expires").
_USE_CACHE_TTL = object()


class _ProtocolAdaptedSessionStore:
    """
    Internal adapter — bridges injected SessionStore-protocol stores
    (sulci.sessions.SessionStore: raw vector storage) to the legacy
    surface Cache uses internally (ContextWindow-returning manager).

    Per ADR 0007: rebuilds a transient ContextWindow on every .get(),
    seeded from the inner store's vectors. The returned window's
    add_turn(role='user', embedding=...) is wrapped to round-trip
    user-vector additions back to the inner store. Assistant turns
    stay window-local (the new protocol doesn't carry response text).

    0.10.0: a failed WRITE (append, clear) raises ``SulciSessionError`` from the store's exception; a failed READ
    (get, summary) logs a WARNING on the ``sulci`` logger and degrades to no history. Through 0.9.3 every one of
    them was swallowed silently, so a store that was down looked exactly like a conversation with no history.

    Not part of the public API.
    """

    def __init__(
        self,
        inner:        SessionStoreProtocol,
        query_weight: float,
        decay:        float,
        max_turns:    int,
    ):
        self._inner     = inner
        self._max_turns = max_turns
        self._cfg       = dict(
            max_turns    = max_turns,
            query_weight = query_weight,
            decay        = decay,
        )

    def get(self, session_id: str) -> ContextWindow:
        """Rebuild a transient window seeded from the inner store."""
        window = ContextWindow(**self._cfg)
        try:
            vectors = list(self._inner.get(session_id))
        except Exception as exc:
            # 0.10.0: a read failure degrades to no history — all of it, even if the store yielded some — and
            # says so. Only the store's own read is caught: a fault in seeding the window is not the store's.
            vectors = []
            _log.warning("sulci.Cache: the session store failed to read conversation history; continuing without it "
                         "(%s: %s)", type(exc).__name__, exc)
        for v in vectors:
            window.add_turn("", role="user", embedding=v)
        self._wrap_add_turn(window, session_id)
        return window

    def record_user_turn(self, session_id: str, embedding) -> None:
        """0.10.0: append one user-query vector. Cache records a turn through this, without reading the history
        first — a read failure on a write path would only add a WARNING to the error that follows."""
        try:
            self._inner.append(session_id, embedding, max_turns=self._max_turns)
        except Exception as exc:
            raise SulciSessionError(
                f"the session store failed to record the conversation turn ({type(exc).__name__}: {exc})"
            ) from exc

    def _wrap_add_turn(self, window, session_id):
        original    = window.add_turn
        record      = self.record_user_turn
        def wrapped(text, role="user", embedding=None):
            result = original(text, role=role, embedding=embedding)
            # Write-through: only user-role turns with embeddings
            # round-trip to the inner store. Assistant turns and
            # text-only user turns stay window-local.
            if role == "user" and embedding is not None:
                record(session_id, embedding)        # 0.10.0: a failure raises SulciSessionError
            return result
        window.add_turn = wrapped

    def delete(self, session_id: str) -> None:
        # 0.10.0: a clear that did not happen must not look like one that did.
        try:
            self._inner.clear(session_id)
        except Exception as exc:
            raise SulciSessionError(
                f"the session store failed to clear the conversation history; it was NOT cleared "
                f"({type(exc).__name__}: {exc})"
            ) from exc

    def clear_all(self) -> None:
        # 0.9.3 (OSS-3): the protocol's clear_all() — the store removes what it holds from its own
        # index (it was a no-op, so Cache.clear() left an injected store's history in place).
        # A failure propagates: an erasure that did not happen must not look like one that did.
        # 0.10.0: as SulciSessionError, like every other failed write to an injected store.
        try:
            self._inner.clear_all()
        except Exception as exc:
            raise SulciSessionError(
                f"the session store failed to clear the conversation histories; they were NOT cleared "
                f"({type(exc).__name__}: {exc})"
            ) from exc

    def clear_scope(self, scope: str) -> int:
        # 0.10.0: Cache.delete_user erases a user's history through the protocol's clear_scope. The store's own
        # exception propagates: Cache wraps it in SulciErasureError, saying which half of the erasure happened.
        return self._inner.clear_scope(scope)

    def active_sessions(self) -> list:
        # Same enumeration limitation as clear_all().
        return []

    def summary(self) -> dict:
        try:
            inner_sum = self._inner.summary() or {}
        except Exception as exc:
            inner_sum = {}
            _log.warning("sulci.Cache: the session store failed to summarise its sessions (%s: %s)",
                         type(exc).__name__, exc)
        # Translate new-protocol shape to legacy shape
        return {
            "active_sessions": int(inner_sum.get("sessions", 0)),
            "ttl_seconds":     None,
            "sessions":        {},  # per-session breakdown not available
        }


def _is_count(value) -> bool:
    """0.10.0: a count an erasure reports — an int (not a bool), zero or more."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# ── warning stacklevel ───────────────────────────────────────────────────────

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


#: 0.10.1: the threshold a LOCAL backend applies when the caller set none. The managed backend (backend="sulci")
#: sends none instead, so the gateway applies the tenant's dashboard setting.
DEFAULT_THRESHOLD = 0.85


class _InstanceThreshold:
    """``Cache.threshold`` (0.10.1). Before 0.10.1 the constructor defaulted it to 0.85 and the managed backend sent
    that on every lookup; the gateway prefers a per-request threshold over the tenant's setting, so a threshold saved
    in the dashboard never reached a Python SDK user. Now ``None`` means "not set": a backend reads
    ``DEFAULT_THRESHOLD``, except a transport that declares ``ACCEPTS_UNSET_THRESHOLD = True`` (``SulciCloudBackend``),
    which reads ``None`` and sends nothing. A custom transport without the flag still receives a number (0.10.1's
    review). A value set at construction or by assignment (``cache.threshold = 0.9``) is the caller's and is used
    everywhere. A descriptor rather than a ``property``, so the public method set (docs/API-SURFACE.md) is
    unchanged."""

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        value = obj.__dict__.get("_threshold")
        if value is None and not obj.__dict__.get("_unset_threshold_ok", False):
            return DEFAULT_THRESHOLD
        return value

    def __set__(self, obj, value) -> None:
        obj.__dict__["_threshold"] = value


#: The gateway's limit on a request's context_window (sulci-platform shared/models.py, CacheGetRequest: 0..20).
MAX_REMOTE_CONTEXT_WINDOW = 20


class _InstanceContextWindow:
    """``Cache.context_window`` (0.10.2). Reads as an int, 0 when not set, exactly as before. What is new is that
    the instance remembers whether the CALLER set it (at construction, or ``cache.context_window = 4``), because the
    managed backend now forwards it: a window you set is sent on every managed lookup; one you did not set is not
    sent, so the context window saved in your dashboard applies. Before 0.10.2 the managed backend never sent it,
    and ``Cache(backend="sulci", context_window=4)`` blended nothing unless the dashboard said so too (measured on
    production 2026-10-19: ``context_depth`` 0 on every turn with the dashboard at 0). A descriptor, as
    ``_InstanceThreshold``, so the public method set (docs/API-SURFACE.md) is unchanged."""

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return obj.__dict__.get("_context_window", 0)

    def __set__(self, obj, value) -> None:
        obj.__dict__["_context_window"] = 0 if value is None else value
        obj.__dict__["_context_window_set"] = value is not None
        obj.__dict__["_ctx_window_remote_warned"] = False      # a new value may deserve its own warning


def _caller_stacklevel() -> int:
    """
    Frames to skip so a warning points at the CALLER's code, not at sulci's.

    A fixed ``stacklevel=2`` is right when the user calls ``Cache.get``
    directly and wrong the moment anything in this package calls it for them.
    Observed 2026-08-12: the context-threshold warning blamed
    ``sulci/core.py`` itself, because ``cached_call`` adds a frame between the
    user and ``get``. A warning that names the library's own line as the site
    of the problem is the defect it exists to report, one level in.

    Walks out of the package and stops at the first frame that is not ours.
    On a worker thread there is no user frame to find — the caller is a
    thread-pool trampoline — so this stops there and the message, which
    self-identifies as ``sulci.Cache:``, has to carry it.
    """
    import sys as _sys
    try:
        frame = _sys._getframe(1)
    except (AttributeError, ValueError):        # no frame introspection
        return 2
    level = 1
    while frame is not None:
        filename = frame.f_code.co_filename
        if not os.path.abspath(filename).startswith(_PKG_DIR):
            break
        frame = frame.f_back
        level += 1
    return max(level, 2)


class Cache:
    """
    Semantic cache for LLM applications with optional context-awareness.

    Stateless (default)
    -------------------
    Each query is looked up independently — identical to a standard
    semantic cache.  No sessions, no overhead::

        cache = Cache(backend="sqlite", threshold=0.85)
        result = cache.cached_call("What is Python?", my_llm)

    Context-aware
    -------------
    Enable by setting ``context_window > 0`` and passing a ``session_id``
    to ``cached_call`` / ``get`` / ``set``.  Sulci blends the current
    query embedding with recent conversation history, so a vague follow-up's
    lookup leans toward its conversation's earlier, self-contained entries
    (strongest one turn back; several unrelated turns dilute it). A
    follow-up's own answer is recorded, not stored, unless ``standalone=True``
    (1.1.1), so it is never served to another conversation. That is the
    guarantee. A follow-up is served from the cache only when a stored,
    self-contained question is close enough to the blended lookup; at a
    careful threshold most vague follow-ups are not, and your LLM answers
    them::

        cache = Cache(backend="sqlite", context_window=6)

    Blended lookups are compared against ``context_threshold`` when it is
    set, and against ``threshold`` when it is not.  Unset is the default and
    changes nothing; it also emits a one-time warning on the first lookup
    that actually blends, because comparing a blended vector against an
    exact-match threshold is stricter than it appears::

        cache = Cache(backend="sqlite", context_window=6,
                      context_threshold=...)   # calibrate on your own traffic

        cache.cached_call(
            "My Docker container crashes on startup",
            my_llm,
            session_id="user-42",
        )
        result = cache.cached_call(
            "How do I fix it?",          # looked up with the Docker turn; not stored
            my_llm,
            session_id="user-42",
        )
        print(result["context_depth"])   # 1 — prior turn influenced lookup
        print(result["source"])          # "cache" or "llm"

    Args:
        backend:         Vector store backend. One of:
                         "chroma" | "qdrant" | "faiss" | "redis" | "sqlite" | "milvus"
        threshold:       Cosine similarity threshold (0.0–1.0). ``None`` (default, 0.10.1): 0.85
                         (``DEFAULT_THRESHOLD``) on a local backend; on the managed backend
                         nothing is sent and the tenant's dashboard setting applies (default 0.85).
        context_threshold:
                         Cosine similarity threshold applied ONLY to lookups
                         that actually blended prior turns (context_depth > 0).
                         None (default) means "use `threshold`", which is the
                         pre-2026-08-12 behaviour. The blend is 70% query
                         + 30% history, so its raw cosine to any stored
                         entry is structurally lower than an exact-match one — a
                         value calibrated for `threshold` is tighter here than
                         it looks. **No default ships and no value is
                         recommended**: calibrate it against your own held-out
                         follow-ups. See docs/context-threshold.md.
                         That is the self-hosted behaviour. On backend="sulci"
                         an unset value sends none; the gateway uses the call's
                         threshold if sent, else the tenant's context threshold
                         (default 0.80).
        embedding_model: Local: "minilm" (default), "mpnet", "bge"
                         API:   "openai" (requires OPENAI_API_KEY)
        ttl_seconds:     Cache entry time-to-live. None (or 0) = no expiry.
                         On backend="sulci" it is sent but not honoured:
                         every entry lives 24 h.
        personalized:    Scope lookups to the user_id passed on get/set/
                         cached_call. A call without user_id is unscoped.
                         0.10.0: per-user erasure (delete_user) needs it —
                         without it user_id is ignored, entries and history
                         are filed under no user, and delete_user refuses.
        db_path:         Local storage path (Chroma, SQLite, FAISS).
        context_window:  Number of recent turns to remember per session.
                         None (default) = 0, stateless, on a local backend
                         (with a session_store=, 6 turns). 4–8 is recommended
                         for conversational apps.
                         0.10.2: on backend="sulci", a window you set is sent
                         with every lookup (the gateway accepts 0–20); left
                         out (None), none is sent and the tenant's Context
                         window setting applies (default 2).
        query_weight:    Current query's weight vs blended history (0.0–1.0).
                         0.70 = query dominates, context nudges direction.
        context_decay:   Exponential decay per turn (older → less weight).
                         0.5 = each older turn contributes half as much.
        session_ttl:     Seconds of inactivity before a session is evicted.
                         None = sessions live forever (not recommended).
                         Built-in session store only: a session_store= keeps
                         its own expiry, and on backend="sulci" sessions end
                         1 h after their last turn (last 20 turns kept).
        observe:         1.5.0 (oss-0070). True: serve NOTHING from the cache
                         and record what it would have served, so you can
                         measure it on your own traffic first. Every lookup
                         returns a miss (your LLM answers every call); a
                         would-be hit's answer is not stored again, as on a
                         live hit. Records go to one local SQLite file, read
                         with ``python -m sulci.observe``. See docs/observe.md.
                         ``TypeError`` on backend="sulci": there, switch the
                         key to Observe mode in the dashboard.
        observe_path:    The observe file (default ``./sulci_observe.db``),
                         created readable by its owner only. Only with
                         ``observe=True`` (``ValueError`` otherwise).
    """

    threshold = _InstanceThreshold()   # 0.10.1: None = not set by the caller (see _InstanceThreshold)
    _observer = None                   # 1.5.0 (oss-0070): set by __init__ when observe=True
    context_window = _InstanceContextWindow()   # 0.10.2: remembers whether the caller set it (managed backend)

    def __init__(
        self,
        backend:         Union[str, Backend]  = "chroma",
        threshold:       Optional[float]      = None,
        embedding_model: Union[str, Embedder] = "minilm",
        ttl_seconds:     Optional[int]        = 86400,
        personalized:    bool                 = False,
        db_path:         str                  = "./sulci_db",
        # context-awareness
        context_window:  Optional[int] = None,
        query_weight:    float         = 0.70,
        context_decay:   float         = 0.50,
        session_ttl:     Optional[int] = 3600,
        telemetry                      = True,
        api_key:         Optional[str] = None,
        gateway_url:     str           = "",
        # ── v0.5.0 additions (ADR 0004 + ADR 0007) ──
        session_store:   Optional[SessionStoreProtocol] = None,
        event_sink:      Optional[EventSink]            = None,
        # ── v0.7.1 — issue #88 ──────────────────────────────────────────────
        cost_per_call:   float         = 0.005,
        # ── unreleased (2026-08-12) — context-blended lookup threshold ──────
        # Appended, not inserted next to `threshold`, so positional callers are
        # unaffected — the same reason cost_per_call was appended in v0.7.1.
        context_threshold: Optional[float] = None,
        # ── 1.5.0 (oss-0070) — observe mode; appended for the same reason ────
        observe:         bool          = False,
        observe_path:    Optional[str] = None,
    ):
        self._telemetry     = telemetry
        self.backend        = backend
        self.threshold      = threshold
        # unreleased (2026-08-12) — separate threshold for context-BLENDED lookups.
        #
        # None means "use `threshold`", which is exactly today's behaviour, so
        # nothing moves for an existing caller. It is deliberately NOT given a
        # numeric default: the only sweep that exists is 125 synthetic
        # follow-ups across 5 domains, whose false-hit rate moves in 4pp quanta
        # and whose apparent optimum reverses when the held-out draw changes.
        # benchmark/README.md's own rule — "125 samples across 5 domains is not
        # enough to move a default that every context user inherits" — binds
        # this parameter more tightly than it bound query_weight.
        #
        # Validated here rather than in get(): unlike the per-call `threshold`,
        # this one is construction-time configuration, so failing at
        # construction points at the line that is actually wrong.
        if context_threshold is not None:
            context_threshold = float(context_threshold)
            if not 0.0 <= context_threshold <= 1.0:
                raise ValueError(
                    "context_threshold must be between 0.0 and 1.0, "
                    f"got {context_threshold!r}"
                )
        self.context_threshold = context_threshold
        # Once-per-instance, not once-per-call: a warning on every lookup is
        # noise a caller learns to filter, which is the same as no warning.
        self._ctx_threshold_warned        = False
        self._ctx_threshold_remote_warned = False
        self.ttl_seconds    = ttl_seconds
        self.personalized   = personalized
        # 0.10.2: None (the default) reads as 0, as the old default did; the descriptor records whether the
        # caller set a window, which only the managed backend reads (see _remote_context_window). Recorded through
        # Cache's own descriptor, and the local value computed here, so a subclass whose class attribute shadows
        # the descriptor (``class Mine(Cache): context_window = 6``) behaves as before 0.10.2: the instance
        # attribute holds the constructor's value, 0 when none was passed (0.10.2's review).
        Cache.__dict__["context_window"].__set__(self, context_window)
        context_window = 0 if context_window is None else context_window
        if not isinstance(inspect.getattr_static(type(self), "context_window", None), _InstanceContextWindow):
            self.__dict__["context_window"] = context_window
        self.embedding_model = embedding_model
        self._stats          = {"hits": 0, "misses": 0, "saved_cost": 0.0}

        # v0.7.1 (issue #88) — Cache-instance default for the per-call cost
        # used to populate _stats["saved_cost"]. Previously saved_cost only
        # incremented inside cached_call(), which left users of the raw
        # get()/set() API (notably LangChain via set_llm_cache) reporting $0
        # saved indefinitely. Now get() also contributes to saved_cost using
        # this value; opt out with cost_per_call=0.
        self._cost_per_call = cost_per_call

        self._embedder = None  # set conditionally below — see v0.6.1 note
        self._backend  = self._load_backend(backend, db_path, api_key, gateway_url)

        # ── v0.7.0 — auto-connect to the telemetry path ──────────────────────
        # ADR 0001 (sulci-oss) / ADR 0021 (sulci-platform): when an api_key is
        # resolvable from {kwarg, SULCI_API_KEY env, module-level _api_key} and
        # telemetry is left at its default (True), Cache() implicitly calls
        # sulci.connect() so the four telemetry-backed dashboard panels
        # (TrendChart, AuditEventsTable, DeploymentsTable, Active-SDKs counter)
        # populate without a second SDK call.
        #
        # Privacy invariant preserved: per Sulci_UI_Design_and_Dev_Tracker §5.2
        # trust boundaries, presence of api_key (kwarg or SULCI_API_KEY env) is
        # explicit user opt-in. This block makes the kwarg path behave
        # identically to the env path (which was already an authorized opt-in
        # signal per the spec). Pre-0.7.0 the kwarg path silently failed to
        # enable telemetry — a footgun documented in sulci-platform PR #249
        # session notes.
        #
        # Short-circuited when ANY of:
        #   - self._telemetry is False (explicit instance-level opt-out wins)
        #   - sulci._api_key is already set (any prior connect() call ran —
        #     including connect(telemetry=False); the user's explicit choice
        #     survives whether they opted in OR out)
        #   - no api_key resolvable from any of the three sources (pure
        #     self-hosted: no Sulci account, no dashboard, no telemetry)
        #
        # Rationale for the `_api_key is set` short-circuit: module-level
        # `_api_key` is None at import time and is ONLY set non-None by
        # sulci.connect(). So `_api_key is not None` is a reliable proxy for
        # "the user has explicitly invoked connect() and chose some posture."
        # That posture — whether telemetry=True (enabled) or telemetry=False
        # (deliberate opt-out) — is preserved by this check; auto-connect will
        # not second-guess it.
        #
        # Auto-connect failures NEVER crash Cache construction. The cache
        # still serves get/set normally; only the telemetry side stays off,
        # and a WARNING is logged identifying the failure mode.
        if self._telemetry:
            import os, sys
            _sulci_mod = sys.modules.get("sulci")
            if _sulci_mod is not None:
                _user_already_connected = (
                    getattr(_sulci_mod, "_telemetry_enabled", False)
                    or getattr(_sulci_mod, "_api_key", None) is not None
                )
                if not _user_already_connected:
                    resolved_key = (
                        api_key
                        or os.environ.get("SULCI_API_KEY")
                    )
                    if resolved_key:
                        try:
                            _sulci_mod.connect(
                                api_key   = resolved_key,
                                telemetry = True,
                                prompt    = False,
                            )
                        except Exception as exc:
                            import logging
                            logging.getLogger("sulci").warning(
                                "auto-connect from Cache() failed; telemetry "
                                "disabled. Call sulci.connect() explicitly to "
                                "retry. (%s: %s)",
                                type(exc).__name__, exc,
                            )

        # v0.6.0 (sulci-oss #62, umbrella #63) — cloud-transport detection.
        # When self._backend is the cloud transport (SulciCloudBackend), the
        # gateway-side library does ALL engine work (embed + search + emit);
        # the SDK is a thin transport. Cache.get/set short-circuits local
        # embedding when this flag is set.
        #
        # Capability-based detection (hasattr) rather than isinstance against
        # SulciCloudBackend avoids importing httpx at module load — the cloud
        # backend's import is lazy via _load_backend, and that property must
        # be preserved for self-hosted users who don't need httpx (sulci-oss
        # #60). Any backend that implements `remote_get` + `remote_set` is
        # treated as a transport; this future-proofs against alternative
        # transports (custom impls, internal forks).
        self._is_remote_transport = (
            hasattr(self._backend, "remote_get") and
            hasattr(self._backend, "remote_set")
        )
        # 0.10.1: only a transport that says it accepts "no threshold" is handed None (see _InstanceThreshold).
        self._unset_threshold_ok = (
            self._is_remote_transport and getattr(self._backend, "ACCEPTS_UNSET_THRESHOLD", False) is True
        )

        # v0.6.1 (sulci-oss #60) — defer the local Embedder load when the
        # backend is a remote transport. The gateway-side library does the
        # embedding via EmbedServiceEmbedder, so the SDK's local embedder
        # is never read on the cloud path (every call site is gated by
        # `if self._is_remote_transport` — see Cache.get/Cache.set/cached_call).
        # Loading it eagerly forced cloud-only users to install
        # sentence-transformers (~80MB pulled by `sulci[chroma]`, `sulci[qdrant]`,
        # etc.) even though `sulci[cloud]` correctly declares only `httpx>=0.27`.
        # Pre-v0.6.1 manifestation: `pip install "sulci[cloud]==0.6.0"` +
        # `Cache(backend="sulci", ...)` → ImportError on `sentence_transformers`
        # from `MiniLMEmbedder.__init__`. After this change, _embedder stays at
        # its placeholder None and the cloud-only install path works end-to-end.
        if not self._is_remote_transport:
            self._embedder = self._load_embedder(embedding_model)

        # ── v0.5.2 nudge counter (D15) ──
        # Tracks queries observed by THIS instance, used by .stats() to
        # decide whether to print the one-shot nudge toward sulci.connect()
        # at 100 queries. Kept separate from _stats["hits"]/["misses"]
        # because the nudge is a one-shot trigger, not a cumulative metric
        # — collapsing the two would re-fire the nudge after .clear().
        self._query_count = 0

        # ── v0.5.0 session-store wiring (ADR 0007) ──
        # Three branches, in priority order:
        #   1. session_store= injected → wrap with adapter (B1 approach)
        #   2. context_window > 0      → legacy _BuiltinSessionStore (default)
        #   3. otherwise               → no context tracking
        if session_store is not None:
            # 0.9.3 (OSS-3): clear() must reach every session the store holds.
            missing = [m for m in ("clear_scope", "clear_all") if not callable(getattr(session_store, m, None))]
            if missing:
                raise TypeError(
                    f"session_store {type(session_store).__name__} has no {' or '.join(missing)}(): "
                    "Cache.clear() could not remove its history (sulci.sessions.SessionStore, 0.9.3)"
                )
            self._sessions = _ProtocolAdaptedSessionStore(
                inner        = session_store,
                query_weight = query_weight,
                decay        = context_decay,
                max_turns    = context_window if context_window > 0 else 6,
            )
        elif context_window > 0:
            self._sessions = _BuiltinSessionStore(
                max_turns    = context_window,
                query_weight = query_weight,
                decay        = context_decay,
                ttl_seconds  = session_ttl,
            )
        else:
            self._sessions = None

        # ── v0.5.0 event sink (ADR 0004) ──
        # Default NullSink preserves zero-overhead behavior when no sink injected.
        self._event_sink: EventSink = event_sink if event_sink is not None else NullSink()

        # 1.5.0 (oss-0070): observe mode. Refused, never accepted and ignored, where it cannot work.
        if not isinstance(observe, bool):
            raise TypeError(f"observe must be True or False, got {observe!r}")
        if observe_path is not None and not observe:
            raise ValueError("observe_path= is used only with observe=True; nothing would be recorded")
        self._observer = None
        self._observe_local = _threading.local()
        if observe:
            if self._is_remote_transport:
                raise TypeError("observe=True is for self-hosted backends. On the managed backend (backend=\"sulci\") "
                                "switch the API key to Observe mode in the dashboard (Savings preview): the gateway "
                                "records there, and nothing is recorded here")
            from sulci.observe import Recorder
            self._observer = Recorder(
                observe_path or "./sulci_observe.db",
                run={"sulci_version": _sulci_version(), "backend": backend if isinstance(backend, str)
                     else type(backend).__name__, "embedding_model": embedding_model if isinstance(embedding_model, str)
                     else type(embedding_model).__name__, "serving_threshold": self.threshold,
                     "context_window": context_window, "context_threshold": context_threshold,
                     "personalized": personalized, "ttl_seconds": ttl_seconds})

    # ── private helpers ───────────────────────────────────────────

    def _load_embedder(self, name_or_instance):
        # v0.6.0 (sulci-oss #34 C1c) — accept a pre-constructed Embedder
        # instance directly. We duck-type rather than runtime-validate against
        # the Embedder protocol; the failure surface is the first .embed() /
        # .embed_batch() call, which is the same shape any wrong-typed value
        # would produce. Any non-str is treated as an instance.
        if not isinstance(name_or_instance, str):
            return name_or_instance
        name = name_or_instance
        if name == "openai":
            from sulci.embeddings.openai import OpenAIEmbedder
            return OpenAIEmbedder()
        from sulci.embeddings.minilm import MiniLMEmbedder
        return MiniLMEmbedder(name)

    def _load_backend(self, name_or_instance, db_path: str, api_key: Optional[str] = None, gateway_url: str = ""):
        # v0.6.0 (sulci-oss #34 C1d) — accept a pre-constructed Backend
        # instance directly. db_path / api_key / gateway_url are ignored when
        # an instance is supplied, since the caller has already configured the
        # backend with its own connection params. Same duck-typing rationale
        # as _load_embedder above.
        if not isinstance(name_or_instance, str):
            return name_or_instance
        name = name_or_instance
        # sulci cloud backend — special construction, needs api_key not db_path
        if name == "sulci":
            import os, sys
            _module_key = None
            _sulci_mod  = sys.modules.get("sulci")
            if _sulci_mod is not None:
                _module_key = getattr(_sulci_mod, "_api_key", None)

            resolved_key = (
                api_key
                or os.environ.get("SULCI_API_KEY")
                or _module_key
            )
            # v0.6.1 (sulci-oss #60) — catch the bare ModuleNotFoundError that
            # `import httpx` raises at the top of sulci/backends/cloud.py when
            # the cloud extra wasn't installed, and re-raise with install
            # guidance. Pre-v0.6.1 the user saw a raw "No module named 'httpx'"
            # which is accurate but unhelpful — no pointer to the fix.
            try:
                from sulci.backends.cloud import SulciCloudBackend
            except ModuleNotFoundError as exc:
                if exc.name == "httpx":
                    raise ImportError(
                        "Cloud backend (Cache(backend=\"sulci\", ...)) requires "
                        "httpx. Install with:\n"
                        "    pip install \"sulci[cloud]\"\n"
                        f"(Original error: {exc})"
                    ) from exc
                raise  # any other ModuleNotFoundError is genuinely unexpected
            return SulciCloudBackend(
                api_key     = resolved_key,
                gateway_url = gateway_url,
            )

        # all other backends — loaded dynamically via importlib
        registry = {
            "chroma": "sulci.backends.chroma.ChromaBackend",
            "qdrant": "sulci.backends.qdrant.QdrantBackend",
            "faiss":  "sulci.backends.faiss.FAISSBackend",
            "redis":  "sulci.backends.redis.RedisBackend",
            "sqlite": "sulci.backends.sqlite.SQLiteBackend",
            "milvus": "sulci.backends.milvus.MilvusBackend",
        }

        if name not in registry:
            raise ValueError(
                f"Unknown backend '{name}'. "
                f"Choose from: {list(registry.keys()) + ['sulci']}"
            )
        
        module_path, cls_name = registry[name].rsplit(".", 1)
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)(db_path=db_path)

    def _context_vec(
        self,
        query:      str,
        session_id: Optional[str],
    ) -> tuple:
        """
        Return (embedding_vector, context_depth, raw_vector).

        context_depth = number of prior turns that influenced the embedding.
        0 means stateless — no blending occurred. oss-0049: the raw vector is returned too, so a hit can record its
        turn without embedding the query a second time.
        """
        raw_vec = self._embedder.embed(query)

        if self._sessions is None or not session_id:
            return raw_vec, 0, raw_vec

        window = self._sessions.get(session_id)
        depth  = window.depth
        if depth == 0:
            return raw_vec, 0, raw_vec

        blended = window.blend(raw_vec, embedder=self._embedder)
        return blended, depth, raw_vec

    def _record_turn(
        self,
        session_id: Optional[str],
        query:      str,
        response:   str,
        query_vec:  list,
    ) -> None:
        """Append user + assistant turns to the session window.

        0.10.0: with an injected store only the user vector is kept (the adapter's window is transient), so it is
        appended directly — no read first. A failure raises ``SulciSessionError``."""
        if self._sessions is None or not session_id:
            return
        if isinstance(self._sessions, _ProtocolAdaptedSessionStore):
            self._sessions.record_user_turn(session_id, query_vec)
            return
        window = self._sessions.get(session_id)
        window.add_turn(query,    role="user",      embedding=query_vec)
        window.add_turn(response, role="assistant")   # embedded lazily on next blend

    def _observe_scope(self, tenant_id, user_id) -> str:
        """1.5.0 (oss-0070): the hash of the scope an observed lookup or set belongs to (erasure finds it by this)."""
        return _query_hash(_user_scope(tenant_id, user_id if self.personalized else None))

    def _observe_key(self, query, tenant_id, user_id, variant) -> str:
        """1.5.0 (oss-0070): what joins a set to the observed lookup it answers: the scope, the variant, the query."""
        scope = _user_scope(tenant_id, user_id if self.personalized else None)
        return _query_hash(f"{scope}\x1f{variant or ''}\x1f{query}")

    def _observe_label(self) -> Optional[str]:
        """1.5.0 (oss-0070): this thread's last observed lookup's label (sulci-proxy's x-sulci-observe header)."""
        return getattr(self._observe_local, "label", None)

    def _observe_note(self, reason: str) -> None:
        """1.5.0 (oss-0070): record a call that never reached a lookup (sulci-proxy: a stream)."""
        if self._observer is not None:
            self._observer.record_skip(reason)

    def _session_key(self, session_id, tenant_id, user_id):
        """0.9.3 (OSS-3): the id the session store is given — the caller's session_id scoped by tenant and,
        when personalized, by user (sulci.sessions.scope). Falsy stays falsy (no session)."""
        if not session_id:
            return session_id
        return _scoped_session_id(tenant_id, user_id if self.personalized else None, session_id)

    # ── public API ────────────────────────────────────────────────

    def _remote_context_window(self) -> Optional[int]:
        """0.10.2: the window to send on a managed lookup, or None to send none (the dashboard's setting applies).

        None unless the caller set ``context_window`` and the transport declares ``ACCEPTS_CONTEXT_WINDOW``. The
        gateway refuses a window outside 0..20 with a 422, which the transport turns into a miss on every lookup —
        silently — so a window above 20 is sent as 20 and anything that is not a whole number from 0 up is not
        sent; each warns once. Before 0.10.2 no window was sent at all, so neither raises: a Cache that worked
        keeps working."""
        shadowed = "context_window" in self.__dict__     # a subclass attribute shadows the descriptor (see __init__)
        if not (self.__dict__.get("_context_window_set", False)
                or (shadowed and self.__dict__["context_window"] != self.__dict__.get("_context_window", 0))):
            return None
        if getattr(self._backend, "ACCEPTS_CONTEXT_WINDOW", False) is not True:
            return None
        # A subclass that shadows the descriptor keeps its value in the instance attribute (see __init__).
        value = self.__dict__["context_window"] if "context_window" in self.__dict__ else self.__dict__["_context_window"]
        if isinstance(value, bool):
            whole = False
        elif isinstance(value, _numbers.Integral):
            whole = True                                    # any size: 10**400 is sent as 20, not refused
        else:
            try:
                whole = (isinstance(value, (_numbers.Real, _decimal.Decimal))
                         and float(value) == int(value))    # 4.0, Decimal(4)
            except (TypeError, ValueError, OverflowError):  # nan, inf
                whole = False
        if not whole or int(value) < 0:
            self._warn_ctx_window_once(
                f"sulci.Cache: context_window={value!r} is not a whole number from 0 to "
                f"{MAX_REMOTE_CONTEXT_WINDOW}; it is not sent, so the gateway applies your dashboard's setting.")
            return None
        n = int(value)
        if n > MAX_REMOTE_CONTEXT_WINDOW:
            self._warn_ctx_window_once(
                f"sulci.Cache: context_window={n} is above the managed backend's limit of "
                f"{MAX_REMOTE_CONTEXT_WINDOW}; {MAX_REMOTE_CONTEXT_WINDOW} is sent.")
            return MAX_REMOTE_CONTEXT_WINDOW
        return n

    def _warn_ctx_window_once(self, message: str) -> None:
        if self.__dict__.get("_ctx_window_remote_warned", False):
            return
        self.__dict__["_ctx_window_remote_warned"] = True
        _warnings.warn(message, UserWarning, stacklevel=_caller_stacklevel())

    def get(
        self,
        query:      str,
        *,
        threshold:  Optional[float] = None,
        tenant_id:  Optional[str]   = None,
        user_id:    Optional[str]   = None,
        session_id: Optional[str]   = None,
        plan:       Optional[str]   = None,
        context_threshold: Optional[float] = None,
        variant:    Optional[str]   = None,
        accept:     Optional[Callable[[str, float], bool]] = None,
        record_hit: bool            = True,
    ) -> tuple:
        """
        Check cache for a semantically similar query.

        When ``session_id`` is set and ``context_window > 0``, the lookup
        uses a context-blended embedding, so a vague query can find its
        conversation's earlier, self-contained entries.

        Args:
            query:      The query string to look up.
            threshold:  Optional per-call minimum cosine similarity, overriding
                        the instance-wide ``threshold`` set at construction.
                        ``None`` (default) means "use the instance value" — so
                        every existing caller is unaffected.

                        v0.8.0 (sulci-oss #34). This closes a real correctness
                        gap, not just an ergonomic one. Before it existed, a
                        caller who wanted a different threshold had only one
                        option: let the Cache return a hit at ITS threshold and
                        then discard it. That is what sulci-platform's gateway
                        did — and it meant the LIBRARY decided
                        ``CacheEvent.cache_hit`` (at the instance threshold)
                        while the CALLER decided what the customer saw (at the
                        effective threshold). Similarity in
                        ``[instance, effective)`` emitted a **hit** event while
                        returning a **miss**. Billing, usage rollups, and
                        hit-rate dashboards all counted a hit that never
                        happened.

                        The event and the answer are now decided by the same
                        number, in one place. See ADR 0022 Open-7
                        (sulci-platform), and issues #44 / #59 there.
            tenant_id:  Optional tenant identifier for multi-tenant isolation.
                        1.0.1: ``TypeError`` on the managed backend, whose only partition is the Sulci account behind the API key.
            user_id:    Optional user identifier for personalization.
            session_id: Optional session identifier for context-aware lookup.
                        When this resolves to a non-empty window, the lookup
                        blends and ``Cache.context_threshold`` (if set) replaces
                        the instance ``threshold`` for THIS call — including in
                        telemetry and the emitted CacheEvent, so the event and
                        the answer stay decided by one number. An explicit
                        ``threshold`` above still wins over the instance
                        ``context_threshold``; a per-call ``context_threshold``
                        (below, 0.10.2) wins over both for a lookup that blended.
            plan:       Optional customer plan tier (e.g. 'free', 'pro').
                        Forwarded onto emitted CacheEvent.plan so downstream
                        billing/analytics can route by plan without a join.
                        v0.5.6 (sulci-oss #36); see sinks/protocol.py.
            context_threshold: 0.10.2. Optional per-call threshold for a lookup
                        that BLENDED (context_depth > 0). When given it wins over
                        ``threshold`` and ``Cache.context_threshold`` for such a
                        lookup; a lookup that did not blend ignores it. This is
                        how one call can apply a looser threshold to a question
                        with no history and a stricter one to a follow-up — the
                        managed gateway passes both (measured 2026-10-19: 0.65
                        and 0.80; both default to 0.85 since 2026-12-07). On the managed backend it is sent to the
                        gateway, which applies it the same way.
            variant:    oss-0064. Optional. Only entries stored with ``set(..., variant=)`` equal to this string are
                        returned; without it, entries stored with any variant are never returned. For callers whose
                        answer depends on more than the query text (the hosted chat endpoint passes a fingerprint
                        of the system prompt, model and parameters). Part of the search itself, so the emitted
                        event and the answer are one decision. ``TypeError`` on a backend that does not declare
                        ``SUPPORTS_VARIANT`` (only Qdrant does), and on the managed backend.
            accept:     oss-0064. Optional ``callable(response, similarity) -> bool``, run on a candidate hit before
                        anything is recorded or emitted. ``False`` (or an exception, logged) turns the hit away: the
                        call returns ``(None, similarity, depth)``, counts a miss, records no turn, and emits a
                        ``"miss"`` event with ``metadata={"refused": True}``. For a guard the caller must apply to
                        the answer (an identifier check) without billing a hit nobody was served. ``TypeError`` on
                        the managed backend, whose gateway emits the event.
            record_hit: oss-0065. Default ``True``: a hit in a session is recorded as that conversation's newest turn
                        (since 1.1.1, oss-0049), so the next lookup blends it and the next ``set`` knows it is a
                        follow-up. ``False`` records no turn for the hit — for a caller that records turns itself
                        (sulci-platform's gateway, which keeps more history than one lookup's window: the session
                        adapter trims to this Cache's ``context_window`` when it appends) or that must not add one (a
                        read-only tool). The hit is still returned, counted and emitted. It covers the hit only: a
                        ``set(..., session_id=)`` still records (and trims), so such a caller gives ``set`` no session.
                        With the built-in session store a lookup in a session still opens or refreshes that session's
                        window, as every lookup there does; no turn is added. ``TypeError`` for anything but a bool,
                        and for ``False`` on the managed backend, whose gateway records the turn itself.

        Returns:
            (cached_response, similarity_score, context_depth)
            response is None on cache miss.
            context_depth = number of prior turns that influenced lookup.
        """
        if not isinstance(record_hit, bool):
            t = type(record_hit)
            raise TypeError(f"get(): record_hit must be a Python bool (True or False), got {record_hit!r} of type "
                            f"{t.__module__}.{t.__qualname__}")
        # oss-0065: refused rather than accepted and ignored, as accept= is: the managed backend's gateway records a
        # hit's turn itself, and this library cannot tell it not to.
        if not record_hit and self._is_remote_transport:
            raise TypeError("get(): record_hit=False is not supported on the managed backend: its gateway records "
                            "a hit's turn in the session")
        return self._get(query, threshold=threshold, tenant_id=tenant_id, user_id=user_id, session_id=session_id,
                         plan=plan, context_threshold=context_threshold, record_hit=record_hit, variant=variant,
                         accept=accept)

    def _get(self, query, *, threshold=None, tenant_id=None, user_id=None, session_id=None, plan=None,
             context_threshold=None, record_hit=True, variant=None, accept=None, own_scope=None) -> tuple:
        """``get``'s body. ``record_hit`` is ``get``'s public keyword since oss-0065 (oss-0049 added it here, for the
        MCP ``cache_lookup`` tool); call ``get``, not this. ``own_scope`` (oss-0113) is a second tenant scope, read when
        nothing in the first may answer: the answers kept for this question only (sulci/_same_question.py)."""
        # 0.9.3: "global" and "" address the shared scope; refused before anything is read or sent.
        refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
        # 1.0.1 (G33): the managed transport sends no tenant_id — refuse it, as delete_user() does, instead of
        # serving one tenant's entries to another.
        if self._is_remote_transport and tenant_id is not None:
            raise TypeError("get(): " + _MANAGED_TENANT_ID_REFUSED)
        # oss-0064: refused before anything is read, rather than accepted and ignored.
        self._check_variant("get", variant)
        if accept is not None:
            if not callable(accept):
                raise TypeError(f"get(): accept must be callable(response, similarity) -> bool, got {type(accept).__name__}")
            # An async function returns a coroutine, which is never True: every hit would be turned away in silence.
            if inspect.iscoroutinefunction(accept) or inspect.iscoroutinefunction(getattr(accept, "__call__", None)):
                raise TypeError("get(): accept must be a plain function returning bool, not an async one")
            if self._is_remote_transport:
                raise TypeError("get(): accept= is not supported on the managed backend: the gateway decides and "
                                "emits the hit, so a check run here could not change what is billed")
        _t0 = _time.time()
        self._query_count += 1
        matched_query: Optional[str] = None

        # Resolve the effective threshold ONCE, and use it EVERYWHERE below:
        # the backend search, the telemetry payload, and — critically — the
        # CacheEvent, whose `event_type` is derived from whether the backend
        # returned anything. One number, one decision point.
        #
        # `is None`, never `or`: 0.0 is a legitimate threshold (match anything)
        # and must not be silently replaced by the instance default.
        # 0.10.1: None only on a transport that accepts an unset threshold (the managed backend), when none was
        # set; the gateway then applies the tenant's. Anything else that reads None (a subclass's class attribute
        # shadowing the descriptor, say) gets the default, so the comparison below never meets None.
        eff_threshold = self.threshold if threshold is None else float(threshold)
        if eff_threshold is None and not getattr(self, "_unset_threshold_ok", False):
            eff_threshold = DEFAULT_THRESHOLD
        if eff_threshold is not None and not 0.0 <= eff_threshold <= 1.0:
            # A cosine similarity threshold outside [0, 1] is a programming
            # error, not a runtime condition — it can never be satisfied (>1) or
            # can never be missed (<0), and silently clamping would hide the bug
            # rather than surface it. Raising here is safe: the value comes from
            # the caller's own code, so it fails immediately in development,
            # never in response to bad data at runtime.
            raise ValueError(
                f"threshold must be between 0.0 and 1.0, got {eff_threshold!r}"
            )
        if context_threshold is not None:
            context_threshold = float(context_threshold)
            if not 0.0 <= context_threshold <= 1.0:
                raise ValueError(
                    f"context_threshold must be between 0.0 and 1.0, got {context_threshold!r}"
                )

        if self._is_remote_transport:
            # unreleased (2026-08-12) — context_threshold is SELF-HOSTED only. On
            # the cloud transport the gateway blends and searches server-side,
            # so there is no client-side blended lookup to apply it to. Say so
            # rather than accepting the argument and doing nothing with it: a
            # parameter that is silently inert is worse than one that is absent,
            # because the caller believes it took effect.
            # 0.10.2: a transport that declares ACCEPTS_CONTEXT_THRESHOLD (the managed backend) is handed it and the
            # gateway applies it, so there is nothing to warn about.
            ctx_accepted = getattr(self._backend, "ACCEPTS_CONTEXT_THRESHOLD", False) is True
            if ((self.context_threshold is not None or context_threshold is not None) and not ctx_accepted
                    and not self._ctx_threshold_remote_warned):
                self._ctx_threshold_remote_warned = True
                _warnings.warn(
                    "sulci.Cache: context_threshold is not applied on the "
                    "remote (gateway) transport — the gateway performs the "
                    "blended lookup and applies its own threshold. The value "
                    "passed here has no effect on this Cache.",
                    UserWarning,
                    stacklevel=_caller_stacklevel(),
                )
            # v0.6.0 (sulci-oss #62) — cloud transport short-circuit.
            # The gateway-side library does the embedding, ANN search, and
            # billing event emit. The SDK forwards the raw query string and
            # the gateway-computed context_depth comes back in the response.
            # self._embedder is NOT called; self._context_vec is NOT called.
            # 0.10.2: the caller's context_window, when they set one, goes with the lookup (the gateway prefers a
            # request's window over the tenant's). Passed only to a transport that declares it takes one, so a
            # custom transport written against 0.10.1's remote_get keeps working.
            remote_kwargs = {}
            cw = self._remote_context_window()
            if cw is not None:
                remote_kwargs["context_window"] = cw
            # 0.10.2: the blended-lookup threshold, with the local precedence (0.10.2's review): a per-call one; else
            # the instance's, but only when no per-call `threshold` was given — locally an explicit `threshold` beats
            # the instance context_threshold, so it is not sent and the gateway falls back to the request's threshold.
            if context_threshold is not None:
                ctx_thr = context_threshold
            elif threshold is None:
                ctx_thr = self.context_threshold
            else:
                ctx_thr = None
            if ctx_thr is not None and ctx_accepted:
                remote_kwargs["context_threshold"] = ctx_thr
            resp, sim, depth = self._backend.remote_get(
                query      = query,
                threshold  = eff_threshold,
                user_id    = user_id if self.personalized else None,
                session_id = session_id,
                **remote_kwargs,
            )
            # 0.10.2 (review): telemetry reports the threshold that decided the answer. A lookup that blended was
            # decided by the context threshold this call sent (the gateway's own default, if none was sent, is not
            # known here).
            if depth and "context_threshold" in remote_kwargs:
                eff_threshold = remote_kwargs["context_threshold"]
        else:
            # Self-hosted path — library is the engine in-process.
            vec, depth, raw_vec = self._context_vec(query, self._session_key(session_id, tenant_id, user_id))

            # unreleased (2026-08-12) — blended-lookup threshold, applied HERE and
            # nowhere earlier: `depth` is the only thing that says whether this
            # lookup actually blended. depth == 0 means _context_vec returned
            # the raw query embedding — no session, no window, or an empty one —
            # and that is an exact-match lookup no matter what context_window
            # says. Keying off self.context_window instead would apply the
            # blended threshold to every stateless lookup a context-enabled
            # Cache performs, which is the defect this parameter exists to fix.
            #
            # An explicit per-call `threshold=` still wins: a caller who names a
            # number gets that number.
            #
            # Reassigned onto eff_threshold rather than carried in a second
            # variable, ON PURPOSE. Everything below — the backend search, the
            # telemetry payload, and the CacheEvent whose event_type drives
            # billing — must be decided by the number that actually served the
            # answer. Two names is precisely the v0.8.0 defect described in
            # get()'s docstring: the library deciding cache_hit at one threshold
            # while the answer was decided at another.
            if depth > 0 and context_threshold is not None:
                # 0.10.2: a per-call blended threshold wins for a lookup that blended, explicit threshold or not.
                eff_threshold = context_threshold
            elif (
                threshold is None
                and depth > 0
                and self.context_threshold is not None
            ):
                eff_threshold = self.context_threshold
            elif (
                threshold is None
                and depth > 0
                and self.context_threshold is None
                and context_threshold is None
                and not self._ctx_threshold_warned
            ):
                # Fires on the first lookup that ACTUALLY blends, not on
                # construction: a Cache built with context_window=6 whose caller
                # never passes a session_id has no problem to warn about, and
                # warning it anyway teaches everyone to filter the category.
                #
                # It names no number. There is no recommended value — see
                # docs/context-threshold.md.
                self._ctx_threshold_warned = True
                _warnings.warn(
                    "sulci.Cache: this lookup blended "
                    f"{depth} prior turn(s) into the query vector, but "
                    "context_threshold is unset, so the blend is being "
                    "compared against `threshold` "
                    f"({self.threshold}) — the value calibrated for "
                    "exact-match lookups. A 70/30 blended vector has "
                    "structurally lower cosine similarity to any stored entry "
                    "than an exact-match lookup does, so this is stricter than "
                    "it looks. sulci ships no context-specific default because "
                    "no measurement supports one: calibrate context_threshold "
                    "against your own held-out follow-ups. See "
                    "docs/context-threshold.md. Pass context_threshold=<float> "
                    "to silence this, or filter it with "
                    "warnings.filterwarnings.",
                    UserWarning,
                    stacklevel=_caller_stacklevel(),
                )

            # v0.7.2 — backends that expose search_match() also report
            # WHICH stored entry was served, so the emitted CacheEvent
            # can carry matched_query_hash for per-entry hit counting
            # (see sinks/protocol.py). Feature-detected so the Backend
            # protocol and custom backends are untouched.
            # oss-0064: variant= is passed only when given (_check_variant has made sure the backend supports it).
            # Without one, QdrantBackend's own default (None) already keeps entries stored with a variant out of the
            # result. Passing variant=None always would send an unexpected keyword to every subclass that overrides
            # search_match without it (sulci-platform's ClockedQdrantBackend falls back to a slower path, losing
            # Tokens Saved, on any keyword it does not know).
            variant_kw = {"variant": variant} if variant is not None else {}
            # 1.5.0 (oss-0070): an observed lookup searches down to the sweep floor, and its candidate goes through
            # a Candidate that records it and always refuses (below). eff_threshold stays the SERVING threshold:
            # the label, the telemetry and the event are taken against it.
            search_threshold = eff_threshold
            if self._observer is not None:
                from sulci.observe import WOULD_HIT, Candidate, lookup_floor
                observed = Candidate(guard=accept)
                accept = observed.accept
                search_threshold = lookup_floor(eff_threshold)
            def search(tenant, at):
                kw = dict(embedding=vec, threshold=at, tenant_id=tenant,
                          user_id=user_id if self.personalized else None, now=time.time(), **variant_kw)
                if hasattr(self._backend, "search_match"):
                    return self._backend.search_match(**kw)
                return (*self._backend.search(**kw), None)

            resp, sim, matched_query = search(tenant_id, search_threshold)

        # oss-0064: the caller's check on a candidate hit, BEFORE the turn is recorded, the counters move or the
        # event is emitted, so a hit it turns away is a miss everywhere (billing included), never a hit in one place
        # and a miss in another. An exception is a refusal: a check that cannot say yes has not said yes.
        refused = False
        if resp is not None and accept is not None:
            try:
                ok = accept(resp, float(sim)) is True
            except Exception as exc:          # noqa: BLE001 - the caller's code; logged, and fails closed
                _log.warning("sulci.Cache.get: accept() raised %s; the hit is turned away", type(exc).__name__)
                ok = False
            if not ok:
                refused = True
                resp, matched_query = None, None
        # oss-0113: nothing in the lookup's own scope may answer. An answer kept for this very question may
        # (sulci/_same_question.py): the scope holds no other question's, so its check has been made.
        # Not for a lookup blended with a conversation (depth > 0): there the words alone are not the question.
        if own_scope is not None:
            from sulci._same_question import question_key
        if own_scope is not None and not self._is_remote_transport and depth == 0 and resp is None and (
                self._observer is None or observed.label(eff_threshold) != WOULD_HIT):
            try:
                kept, kept_sim, kept_query = search(own_scope, eff_threshold)
                if kept is not None and kept_query is not None and not own_scope.endswith(question_key(kept_query)):
                    kept = None               # a backend that names the entry it matched: not this question's
            except Exception as exc:          # noqa: BLE001 - the first search stands: a miss, counted as one
                _log.warning("sulci.Cache: the search for an answer kept for this question failed (%s)", type(exc).__name__)
                kept = None
            if kept is not None and self._observer is not None:
                observed, sim = Candidate(), kept_sim
                observed.accept(kept, kept_sim)
            elif kept is not None:
                resp, sim, matched_query, refused = kept, kept_sim, kept_query, False
        latency_ms = round((_time.time() - _t0) * 1000, 2)
        if self._observer is not None:
            # 1.5.0 (oss-0070): recorded, never acted on. The lookup is a miss everywhere below.
            self._observe_local.label = self._observer.record_lookup(
                pending_key=self._observe_key(query, tenant_id, user_id, variant), query=query,
                scope_hash=self._observe_scope(tenant_id, user_id), cand=observed,
                serving_threshold=eff_threshold, depth=depth, latency_ms=latency_ms)

        # oss-0049: a HIT in a session is a turn of that conversation, so get() records it — as the managed
        # gateway's /cache/get has since 0164 ("the library's own cached_call() has always recorded hits; the HTTP
        # lookup now does the same"). Without it, code that calls get() and then set() on a miss (the proxy, the
        # LiteLLM / LlamaIndex / MCP integrations, the README's FastAPI example) left a session whose first
        # question HIT empty, so its next set looked like a first question and stored a follow-up under its vague
        # words. cached_call() no longer records the hit itself. A failure is logged and the hit stands.
        if (record_hit and resp is not None and session_id and self._sessions is not None
                and not self._is_remote_transport):
            try:
                self._record_turn(self._session_key(session_id, tenant_id, user_id), query, resp, raw_vec)
            except SulciSessionError as exc:
                _log.warning("sulci.Cache: get() returned the cached response, but %s", exc)

        # #42 — count every .get() call so users who use the raw .get()/.set()
        # API (not just cached_call()) see non-zero stats(). Previously these
        # counters only incremented inside cached_call(), which left raw users
        # seeing {"hits": 0, "misses": 0} regardless of activity. cached_call()
        # no longer increments these itself — it goes through .get() like
        # everyone else, so there's no double-counting.
        #
        # #88 (v0.7.1) — saved_cost also now contributes here using the
        # instance default self._cost_per_call (set on Cache.__init__).
        # cached_call() still applies a delta when called with an explicit
        # per-call override; see comment block at the cached_call() hit site.
        if resp is not None:
            self._stats["hits"]       += 1
            self._stats["saved_cost"] += self._cost_per_call
        else:
            self._stats["misses"] += 1

        try:
            if self._telemetry:
                import sys
                _sulci = sys.modules.get("sulci")
                if _sulci is not None:
                    _sulci._emit("cache.get", {
                            "backend":         self.backend,
                            "embedding_model": self.embedding_model,
                            # The threshold actually applied to THIS call, not
                            # the instance default — otherwise a per-call
                            # override is invisible in telemetry and the hit
                            # rate looks inexplicable.
                            "threshold":       eff_threshold,
                            "context_window":  self.context_window,
                            "hits":       1 if resp is not None else 0,
                            "misses":     0 if resp is not None else 1,
                            "latency_ms": latency_ms,
                        })
        except Exception:
            pass

        # v0.5.0 — structured event sink (additive; defaults to NullSink)
        try:
            self._event_sink.emit(CacheEvent(
                event_type      = "hit" if resp is not None else "miss",
                tenant_id       = tenant_id,
                user_id         = user_id,
                session_id      = session_id,
                backend_id      = self.backend,
                embedding_model = self.embedding_model,
                similarity      = float(sim) if sim is not None else None,
                latency_ms      = int(latency_ms),
                context_depth   = depth,
                timestamp       = _time.time(),
                plan            = plan,
                # oss-0064: a hit turned away by accept() is a miss, marked so it can be told apart.
                # 1.5.0 (oss-0070): an observed lookup is marked as one instead, whatever its candidate was.
                metadata        = ({"observe": True} if self._observer is not None
                                   else {"refused": True} if refused else {}),
                # v0.7.2 — identity of the served entry, hits only.
                # Hash, never text (privacy posture; see protocol.py).
                matched_query_hash = (
                    _query_hash(matched_query)
                    if (resp is not None and matched_query) else None
                ),
            ))
        except Exception:
            # Sink failures must not break Cache calls
            pass

        return resp, sim, depth

    def set(
        self,
        query:      str,
        response:   str,
        *,
        tenant_id:  Optional[str]  = None,
        user_id:    Optional[str]  = None,
        session_id: Optional[str]  = None,
        metadata:   Optional[dict] = None,
        plan:       Optional[str]  = None,
        standalone: bool           = False,
        usage:      Any            = None,
        variant:    Optional[str]  = None,
    ) -> None:
        """
        Store a query-response pair in the cache.

        The raw (un-blended) query embedding is stored so entries are
        reusable across different sessions and conversation states.
        Context blending only happens at lookup time.

        oss-0049: so a follow-up is NOT stored. When ``session_id``'s window already holds a turn (a set's or a
        hit's — ``get`` records a hit's turn) and ``standalone`` is not set, the turn is recorded but no entry is
        written — on every backend, the managed gateway's rule since 0.10.2. Words like "how do I speed it up?" mean
        something only in their conversation; stored under their raw vector, the answer for one conversation
        out-scored the right answer in every other conversation that asked them (measured 2026-10-31 on
        all-MiniLM-L6-v2: 0.961 against 0.767). If an injected session store cannot be read, the set cannot tell,
        so it stores nothing and records no turn (WARNING), as the gateway does. The first question of a session, a
        set without ``session_id``, a Cache with ``context_window=0`` and ``standalone=True`` store as before.

        When ``session_id`` is provided, the turn is also recorded in
        the session window to inform future context-blended lookups.

        ``plan`` (v0.5.6, sulci-oss #36) is forwarded onto the emitted
        CacheEvent.plan; see ``Cache.get`` for the rationale.

        ``metadata`` (0.9.3) must be a mapping (``TypeError``) whose keys do not
        name the entry's own fields — ``sulci._metadata.RESERVED_METADATA_KEYS``
        (``ValueError``). Nothing is embedded, stored or sent when either fails.

        0.10.0: when an injected session store fails to record the turn, ``set`` raises
        ``sulci.sessions.SulciSessionError`` — AFTER the entry is stored and the ``set`` event emitted, so
        the entry is in the cache; only the conversation turn is missing. oss-0049: for a follow-up no entry
        was written, and the message says so (the error's ``stored`` attribute is False).

        ``standalone`` (0.10.2; every backend since oss-0049). A set whose ``session_id`` already holds a turn
        is a follow-up, and the gateway records the turn but stores NO entry (``reason: "context_dependent"``):
        words like "how do I fix it?" mean something only in their conversation, and an entry stored under them was
        served to every conversation that asked them. ``standalone=True`` tells the gateway that ``query`` stands on
        its own — a self-contained rewrite of the follow-up, or an agent prompt that carries its own state — so it is
        stored. Before 0.10.2 the SDK could not say so, and no follow-up in a session was ever stored. oss-0049:
        self-hosted backends apply the same rule, and ``standalone=True`` means the same there.

        ``usage`` (oss-0044) is the token counts of the LLM call that produced ``response`` — the provider's usage
        object or a mapping (``input_tokens``/``output_tokens``, ``prompt_tokens``/``completion_tokens``, or
        Gemini's names; see ``sulci._usage``). When omitted, the counts a ``sulci.with_usage(...)`` response carries
        are used. On the managed backend they are stored with the entry and each hit on it is credited with them
        (the dashboard's Tokens Saved); self-hosted backends store nothing for them. A ``usage`` that cannot be read
        raises ``TypeError`` or ``ValueError`` before anything is embedded, stored or sent.

        ``variant`` (oss-0064) stores the entry so that only ``get(..., variant=)`` with the same string returns it,
        and a ``get`` without one never does. ``TypeError`` on a backend without ``SUPPORTS_VARIANT`` (only Qdrant
        has it) and on the managed backend; ``TypeError``/``ValueError`` for anything but a non-empty string of at
        most 256 characters. Checked before anything is embedded, stored or sent.

        oss-0090 (1.12.0): a ``response`` made by ``sulci.with_usage(text, usage, finish=...)`` whose ending is not a
        normal one (cut off by ``max_tokens``, a content filter, an unknown ending) is not stored; with
        ``session_id`` its turn is still recorded (on the managed backend nothing is sent).
        """
        self._set(query, response, tenant_id=tenant_id, user_id=user_id, session_id=session_id, metadata=metadata,
                  plan=plan, standalone=standalone, usage=usage, variant=variant)

    def set_many(
        self,
        items:       Any,
        *,
        tenant_id:   Optional[str] = None,
        user_id:     Optional[str] = None,
        ttl_seconds: Any           = _USE_CACHE_TTL,
        plan:        Optional[str] = None,
        batch_size:  Optional[int] = None,
    ):
        """
        Warm the cache: store many question-answer pairs at once (oss-0079). Returns a ``sulci.warm.WarmResult``
        (``stored``, ``failed`` as ``(index, reason)``, ``duplicates``).

        ``items`` is an iterable of mappings ``{query, response, metadata?, variant?, usage?}``. Every item is checked
        first, with ``set``'s rules, and ONE bad item refuses the whole call (``TypeError`` / ``ValueError`` naming its
        index) before anything is embedded, stored or sent. A store that fails after that is recorded against its item
        in ``failed`` and the rest carry on.

        A warmed entry is **standalone**: there is no ``session_id``, so the follow-up rule never applies. One scope per
        call: ``tenant_id``, and ``user_id`` only on a ``Cache(personalized=True)`` -- otherwise ``ValueError``, where
        ``set`` would drop it silently and publish a user's answer to the whole tenant. **Re-warming replaces**: the
        same question (and variant) in the same scope replaces its entry on SQLite, Redis, Chroma and Qdrant; FAISS
        and Milvus add a second one. The same question twice in one call keeps the last (counted in ``duplicates``).

        ``ttl_seconds``: the entries' lifetime, default the Cache's own; ``None`` never expires. Self-hosted only.
        ``batch_size``: items per batch -- per ``embed_batch`` call and store (self-hosted, default 64), or per request
        on the managed backend (default 100, at most 100), which sends ``POST /v1/cache/warm`` and REPORTS what the
        gateway stored -- unlike ``set``, it is not fire-and-forget. A gateway without that route raises ``sulci.warm.WarmUnavailableError`` and
        nothing is stored (no fallback to ``/v1/cache/set``). ``variant`` and ``ttl_seconds`` are ``TypeError`` there.

        A backend whose class declares ``SUPPORTS_STORE_MANY = True`` (Qdrant, SQLite) gets each batch in one
        ``store_many`` call; any other gets ``store`` per item. ``store_many`` is not part of the ``Backend``
        protocol. In observe mode the entries are stored and nothing is recorded in the observe file (warming is not
        traffic). One ``set`` event is emitted per stored entry, as ``set`` emits.
        """
        from sulci.warm import (WarmResult, check_item, dedupe, managed_chunks, MANAGED_MAX_ITEMS)

        # The checks, all before anything is embedded, stored or sent.
        refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
        if user_id is not None and not self.personalized:
            raise ValueError("set_many(): user_id needs Cache(personalized=True); without it the entries would be "
                             "served to every user (set() drops user_id there; set_many refuses)")
        if self._is_remote_transport and tenant_id is not None:
            raise TypeError("set_many(): " + _MANAGED_TENANT_ID_REFUSED)
        if batch_size is None:
            batch_size = MANAGED_MAX_ITEMS if self._is_remote_transport else 64
        elif isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"set_many(): batch_size must be a positive int, got {batch_size!r}")
        if ttl_seconds is _USE_CACHE_TTL:
            ttl_seconds = self.ttl_seconds
        elif self._is_remote_transport:
            raise TypeError("set_many(): ttl_seconds is not supported on the managed backend; entries live for the "
                            "deployment's TTL (24 h on Sulci Cloud): re-warm on a schedule")
        elif ttl_seconds is not None and (isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int)
                                          or ttl_seconds < 0):
            raise ValueError(f"set_many(): ttl_seconds must be a non-negative int or None, got {ttl_seconds!r}")
        if isinstance(items, (str, bytes, Mapping)):
            raise TypeError("set_many(): items must be an iterable of mappings, not a single "
                            f"{type(items).__name__}")
        checked = [check_item(i, it) for i, it in enumerate(items)]
        for i, it in enumerate(checked):
            if it["variant"] is not None:
                try:
                    self._check_variant("set_many", it["variant"])
                except TypeError as exc:
                    raise TypeError(f"set_many(): item {i}: {exc}") from None
        kept, duplicates = dedupe(checked)
        result = WarmResult(duplicates=duplicates)
        if not kept:
            return result
        uid = user_id if self.personalized else None

        if self._is_remote_transport:
            warm = getattr(self._backend, "remote_warm", None)
            if not callable(warm):
                raise TypeError(f"set_many(): the managed transport {type(self._backend).__name__} has no remote_warm")
            for chunk in managed_chunks(kept, min(batch_size, MANAGED_MAX_ITEMS)):
                stored_idx, failures, stop = warm([it for _, it in chunk], user_id=uid)
                for pos in stored_idx:
                    result.stored += 1
                    self._emit_set_event(tenant_id, uid, plan)
                for pos, reason in failures:
                    result.failed.append((chunk[pos][0], reason))
                if stop:
                    # The gateway refused for a reason later chunks share (the warm allowance): say so for each.
                    done = {i for i, _ in chunk}
                    rest = [i for i, _ in kept if i not in done and i > chunk[-1][0]]
                    result.failed.extend((i, stop) for i in rest)
                    break
            result.failed.sort()
            return result

        expires_for = (lambda: time.time() + ttl_seconds) if ttl_seconds else (lambda: None)
        batched = self._backend_supports_store_many()
        for start in range(0, len(kept), batch_size):
            chunk = kept[start:start + batch_size]
            try:
                vecs = self._embedder.embed_batch([it["query"] for _, it in chunk])
                if len(vecs) != len(chunk):
                    raise ValueError(f"embed_batch returned {len(vecs)} vectors for {len(chunk)} texts")
            except Exception as exc:
                _log.warning("sulci.Cache.set_many: a batch of %d was not embedded (%s)", len(chunk),
                             type(exc).__name__)
                result.failed.extend((i, type(exc).__name__) for i, _ in chunk)
                continue
            expires = expires_for()
            entries = []
            for (i, it), vec in zip(chunk, vecs):
                entry = {"key": hashlib.sha256(it["query"].encode()).hexdigest()[:16], "query": it["query"],
                         "response": it["response"], "embedding": vec, "tenant_id": tenant_id, "user_id": uid,
                         "expires": expires, "metadata": it["metadata"]}
                if it["variant"] is not None:
                    entry["variant"] = it["variant"]
                entries.append((i, entry))
            written = None
            if batched:
                try:
                    self._backend.store_many([e for _, e in entries])
                    written = [i for i, _ in entries]
                except Exception as exc:
                    # Replace semantics make the per-item retry safe: an item already written is written again.
                    _log.warning("sulci.Cache.set_many: store_many failed (%s); storing the batch item by item",
                                 type(exc).__name__)
            if written is None:
                written = []
                for i, e in entries:
                    try:
                        self._backend.store(**e)
                        written.append(i)
                    except Exception as exc:
                        result.failed.append((i, type(exc).__name__))
            for _ in written:
                result.stored += 1
                self._emit_set_event(tenant_id, uid, plan)
        result.failed.sort()
        return result

    def _backend_supports_store_many(self) -> bool:
        """oss-0079: whether the backend's ``store_many`` may be used. As ``_backend_supports_variant``: the class flag
        ``SUPPORTS_STORE_MANY`` must be exactly True in the class that defines ``store`` AND in the one that defines
        ``store_many``, so a subclass that overrides ``store`` (sulci-platform's ClockedQdrantBackend does) is never
        handed a batch path that skips its override."""
        cls = type(self._backend)
        if getattr(cls, "SUPPORTS_STORE_MANY", False) is not True or not callable(getattr(self._backend,
                                                                                         "store_many", None)):
            return False
        for name in ("store", "store_many"):
            owner = next((k for k in cls.__mro__ if name in vars(k)), None)
            if owner is not None and vars(owner).get("SUPPORTS_STORE_MANY") is not True:
                return False
        return True

    def _emit_set_event(self, tenant_id, user_id, plan) -> None:
        """oss-0079: the events one stored entry emits, as ``set`` emits them (legacy telemetry and the event sink).
        Never raises."""
        try:
            if self._telemetry:
                import sys
                _sulci = sys.modules.get("sulci")
                if _sulci is not None:
                    _sulci._emit("cache.set", {
                        "backend":         self.backend,
                        "embedding_model": self.embedding_model,
                        "threshold":       self.threshold,
                        "context_window":  self.context_window,
                        "latency_ms":      0.0,
                    })
        except Exception:
            pass
        try:
            self._event_sink.emit(CacheEvent(
                event_type      = "set",
                tenant_id       = tenant_id,
                user_id         = user_id,
                session_id      = None,
                backend_id      = self.backend,
                embedding_model = self.embedding_model,
                timestamp       = time.time(),
                plan            = plan,
            ))
        except Exception:
            pass

    def _backend_supports_variant(self) -> bool:
        """oss-0064: whether the backend really honours ``variant=``. The flag must be exactly True, AND every
        method that stores or searches must come from a class that declares the flag itself. A subclass of
        QdrantBackend that overrides ``search_match`` or ``store`` inherits the flag but not the variant condition
        (sulci-platform's ClockedQdrantBackend has its own copy of the lookup): trusting the inherited flag let a
        plain lookup there return entries stored with a variant (oss-0064's review). Such a subclass must declare
        ``SUPPORTS_VARIANT = True`` in its own body once its overrides handle the variant."""
        cls = type(self._backend)
        if getattr(cls, "SUPPORTS_VARIANT", False) is not True:
            return False
        for name in ("store", "search", "search_match"):
            owner = next((k for k in cls.__mro__ if name in vars(k)), None)
            if owner is not None and vars(owner).get("SUPPORTS_VARIANT") is not True:
                return False
        return True

    def _check_variant(self, method: str, variant) -> None:
        """oss-0064: refuse a variant this Cache cannot honour, before anything is read, written or sent. Accepting
        it and ignoring it would serve entries written for a different request."""
        if variant is None:
            return
        if self._is_remote_transport:
            raise TypeError(f"{method}(): variant= is not supported on the managed backend")
        if not self._backend_supports_variant():
            raise TypeError(f"{method}(): variant= needs a backend that declares SUPPORTS_VARIANT in the class "
                            f"that defines its store/search methods (QdrantBackend does); "
                            f"{type(self._backend).__name__} does not")
        if not isinstance(variant, str):
            raise TypeError(f"{method}(): variant must be a string, got {type(variant).__name__}")
        if not variant or len(variant) > 256:
            raise ValueError(f"{method}(): variant must be 1 to 256 characters, got {len(variant)}")

    def _set(self, query, response, *, tenant_id=None, user_id=None, session_id=None, metadata=None, plan=None,
             standalone=False, usage=None, with_reason=False, variant=None, own_scope=None):
        """``set``'s body. oss-0049: returns whether an entry was written — True or False on a self-hosted backend,
        None on the managed one (the gateway decides and the transport does not report it). oss-0051:
        ``with_reason=True`` returns ``(stored, reason)``, reason ``"context_dependent"`` or
        ``"session_unavailable"`` when nothing was stored, else None — the gateway's ``reason`` field. Not public API:
        the MCP tool and sulci-proxy read it so they can answer truthfully. oss-0113: ``own_scope`` is the tenant scope the
        entry goes to instead of ``tenant_id``'s (sulci/_same_question.py); the session, the event and an observed lookup
        still go by ``tenant_id``."""
        skip_reason = None
        # 0.9.3: "global" and "" address the shared scope; refused before anything is written or sent.
        refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
        # 1.0.1 (G33): see get().
        if self._is_remote_transport and tenant_id is not None:
            raise TypeError("set(): " + _MANAGED_TENANT_ID_REFUSED)
        # 0.9.3: metadata may not use the entry's own field names (ValueError, as the gateway's 422) and
        # must be a mapping (TypeError) — checked here, on every backend, before anything is embedded or sent.
        metadata = checked_metadata(metadata)
        self._check_variant("set", variant)
        # oss-0044: the token counts — explicit, or carried by a with_usage() response — checked here too, and the
        # response stored as plain text.
        usage = checked_usage(usage) if usage is not None else usage_of(response)
        # oss-0090 (1.12.0): an answer whose with_usage(..., finish=) says the model did not finish normally (cut off
        # by max_tokens, a content filter, an unknown ending) is not stored, as Sulci Cloud's chat route does. Its
        # conversation turn is still recorded: it was the answer the user got.
        finish_block = _chat_rules.finish_blocks(_finish_of(response))
        response = plain_text(response)
        _t0 = _time.time()
        if self._is_remote_transport and finish_block is not None:
            # The cache routes cannot be told "record the turn, store nothing", so nothing is sent: on Sulci Cloud
            # this turn is not added to the session's window either.
            skip_reason = finish_block
            raw_vec = None
            _log.debug("sulci.Cache.set: not stored (%s)", finish_block)
        elif self._is_remote_transport:
            # v0.6.0 (sulci-oss #62) — cloud transport short-circuit.
            # The gateway-side library handles embedding, Qdrant upsert, and
            # the cache.set billing event. session_id is forwarded so the
            # gateway-side context window updates; local self._sessions is
            # not touched (it would track stale turn state since this Cache
            # instance has no engine-state).
            # 0.10.2: standalone is passed only when True, and only to a transport that declares it takes it.
            set_kwargs = {}
            if standalone and getattr(self._backend, "ACCEPTS_STANDALONE", False) is True:
                set_kwargs["standalone"] = True
            # oss-0044: like standalone, handed only to a transport that declares it takes it.
            if usage is not None and getattr(self._backend, "ACCEPTS_USAGE", False) is True:
                set_kwargs["usage"] = usage
            self._backend.remote_set(
                query       = query,
                response    = response,
                user_id     = user_id if self.personalized else None,
                session_id  = session_id,
                ttl_seconds = self.ttl_seconds,
                **set_kwargs,
            )
            raw_vec = None   # not computed locally; session-window record skipped below
        else:
            # Self-hosted path — library is the engine in-process.
            raw_vec = self._embedder.embed(query)
            # oss-0049: the managed gateway's rule (routes/cache.py, item 158 decision D). A set whose session
            # already holds a turn — any turn, set or hit — is a follow-up: its turn is recorded below, no entry is
            # written. If the session cannot be read the set cannot tell, so it stores nothing and records nothing
            # ("session_unavailable"): a missed entry costs one LLM call; a wrong one is another conversation's
            # answer. Read BEFORE this turn is recorded. standalone=True skips the check.
            if session_id and self._sessions is not None and not standalone:
                turns = self._session_turns(self._session_key(session_id, tenant_id, user_id))
                if turns is None:
                    skip_reason = "session_unavailable"
                elif turns > 0:
                    skip_reason = "context_dependent"
            # 1.5.0 (oss-0070): the lookup this set answers, if observed. After a would-be hit nothing is stored, as
            # after a live hit (which stores nothing), so the cache grows as it would live; the turn is recorded.
            observed_pending, observed_hit = None, False
            if self._observer is not None:
                observed_pending = self._observer.take_pending(self._observe_key(query, tenant_id, user_id, variant))
                observed_hit = bool(observed_pending and observed_pending.get("would_hit"))
            # oss-0090: after an observed would-be hit nothing is stored anyway; its set stays "paired" (the cache would
            # have answered it), not a "not stored, finish_…" in the report's Not cacheable section.
            if skip_reason is None and finish_block is not None and not observed_hit:
                skip_reason = finish_block
            if skip_reason is not None:
                stored = False
                _log.debug("sulci.Cache.set: not stored (%s); pass standalone=True if the query stands on its own",
                           skip_reason)
                if skip_reason == "session_unavailable":
                    raw_vec = None   # the turn is not recorded either, as on the gateway
            elif observed_hit:
                stored = False
            else:
                stored = True
                key     = hashlib.sha256(query.encode()).hexdigest()[:16]
                expires = time.time() + self.ttl_seconds if self.ttl_seconds else None
                self._backend.store(
                    key       = key,
                    query     = query,
                    response  = response,
                    embedding = raw_vec,
                    tenant_id = tenant_id if own_scope is None else own_scope,
                    user_id   = user_id if self.personalized else None,
                    expires   = expires,
                    metadata  = metadata,
                    # oss-0064: only when given, so a backend without the keyword is called exactly as before.
                    **({"variant": variant} if variant is not None else {}),
                )
            if self._observer is not None:
                from sulci.observe import NOT_STORED, PAIRED, STORED
                self._observer.record_set(
                    pending=observed_pending, query=query, scope_hash=self._observe_scope(tenant_id, user_id),
                    label=(NOT_STORED if skip_reason is not None else PAIRED if observed_hit else STORED),
                    reason=skip_reason, fresh=response, usage=usage)
        if self._is_remote_transport:
            stored = False if finish_block is not None else None
        session_error = None
        if session_id and self._sessions and raw_vec is not None:
            try:
                self._record_turn(self._session_key(session_id, tenant_id, user_id), query, response, raw_vec)
            except SulciSessionError as exc:
                session_error = exc       # 0.10.0: raised below, once the stored entry has been accounted for

        # Telemetry — legacy emit pipe (sulci.connect()).
        # Mirror the cache.get behaviour: only emit when this Cache
        # instance has telemetry enabled AND the user has called
        # sulci.connect(api_key=...). Latency is measured from raw_vec
        # embedding through to backend store completion.
        latency_ms = round((_time.time() - _t0) * 1000, 2)
        try:
            if self._telemetry:
                import sys
                _sulci = sys.modules.get("sulci")
                if _sulci is not None:
                    _sulci._emit("cache.set", {
                        "backend":         self.backend,
                        "embedding_model": self.embedding_model,
                        "threshold":       self.threshold,
                        "context_window":  self.context_window,
                        "latency_ms":      latency_ms,
                    })
        except Exception:
            pass

        # v0.5.0 — structured event sink (additive; defaults to NullSink)
        try:
            self._event_sink.emit(CacheEvent(
                event_type      = "set",
                tenant_id       = tenant_id,
                user_id         = user_id,
                session_id      = session_id,
                backend_id      = self.backend,
                embedding_model = self.embedding_model,
                timestamp       = time.time(),
                plan            = plan,
            ))
        except Exception:
            pass

        if session_error is not None:
            # oss-0049: say what happened to the entry — a follow-up's set stores none.
            what = ("the entry WAS stored" if stored is not False
                    else f"no entry was stored ({skip_reason})" if (skip_reason or "").startswith("finish_")
                    else "no entry was stored (a follow-up)")
            err = SulciSessionError(f"Cache.set: {what}, but {session_error}")
            err.stored = stored
            err.reason = skip_reason            # oss-0051
            raise err from session_error.__cause__
        return (stored, skip_reason) if with_reason else stored

    def _session_turns(self, session_key) -> Optional[int]:
        """oss-0049: how many turns the session holds, or None when its store cannot be read. Reads an injected
        store directly (its adapter would turn a failure into "no history"), so set() can tell "empty" from
        "unreadable"."""
        if isinstance(self._sessions, _ProtocolAdaptedSessionStore):
            try:
                return len(list(self._sessions._inner.get(session_key)))
            except Exception as exc:
                _log.warning("sulci.Cache: the session store failed to read conversation history, so this set "
                             "stores nothing and records no turn (%s: %s)", type(exc).__name__, exc)
                return None
        return self._sessions.get(session_key).depth

    def cached_call(
        self,
        query:         str,
        llm_fn:        Callable,
        *,
        threshold:     Optional[float] = None,
        tenant_id:     Optional[str]   = None,
        user_id:       Optional[str]   = None,
        session_id:    Optional[str]   = None,
        cost_per_call: Optional[float] = None,
        plan:          Optional[str]   = None,
        standalone:    bool            = False,
        context_threshold: Optional[float] = None,
        **llm_kwargs:  Any,
    ) -> dict:
        """
        Drop-in LLM wrapper: checks cache first, calls LLM on miss.

        Context-awareness is automatic when ``session_id`` is supplied
        and ``context_window > 0``.  Every call appends the query and
        response to the session window so the next call benefits from
        the updated context.

        0.10.0: when an injected session store fails to record that turn, ``cached_call`` logs a WARNING on
        the ``sulci`` logger and still returns the response — on a miss the LLM has already been paid for.
        It never raises ``SulciSessionError``; ``set``, ``clear_context`` and ``clear`` do.

        Args:
            query:         User query string.
            llm_fn:        Callable(query, **kwargs) -> str. oss-0044: it may return
                           ``sulci.with_usage(text, usage)`` to record the call's token
                           counts with the entry (managed backend: Tokens Saved).
            user_id:       For personalized per-user caching.
            session_id:    Conversation ID — enables context-aware lookup.
            cost_per_call: Estimated LLM cost per call (for savings stats).
                           If None (default), uses ``Cache.cost_per_call``
                           (set on construction, default $0.005). Pass an
                           explicit value to override for this call only —
                           the delta is reflected in ``stats()['saved_cost']``.
            plan:          Optional customer plan tier; forwarded onto
                           the underlying .get/.set calls and thence onto
                           emitted CacheEvent.plan. v0.5.6 (sulci-oss #36).
            standalone:    0.10.2: store this call's answer even when ``session_id`` already
                           holds a turn (see ``set``; oss-0049: on every backend). Since it is now a
                           parameter of ``cached_call``, a ``standalone=`` keyword is no longer
                           forwarded to ``llm_fn``.
            context_threshold: 0.10.2: the blended-lookup threshold for this call (see ``get``).
                           Like ``standalone``, no longer forwarded to ``llm_fn``.
            **llm_kwargs:  Forwarded to llm_fn on cache miss.

        Returns:
            {
                "response":      str,
                "source":        "cache" | "llm",
                "similarity":    float,
                "latency_ms":    float,
                "cache_hit":     bool,
                "context_depth": int,   # 0 if context unused
                "stored":        bool | None,   # 1.12.0, a miss only: see below
            }

        oss-0090 (1.12.0): on a miss, ``"stored"`` says whether the answer became an entry. ``False`` for a follow-up
        in a session, and for an answer the model did not finish normally — when ``llm_fn`` returns
        ``sulci.with_usage(text, usage, finish=...)`` (the ``sulci.llm`` helpers do) and the ending is not a normal
        one, the answer is returned and not stored. ``None`` when it cannot be told: the managed backend (the
        gateway decides), or a ``Cache`` subclass whose own ``set`` runs. A hit has no ``"stored"`` key.
        """
        t0              = time.perf_counter()
        # v0.8.0 (#34) — forward the per-call threshold. cached_call() is the
        # ergonomic front door; a kwarg it silently swallows is a kwarg that
        # doesn't exist to most users.
        hit, sim, depth = self.get(
            query,
            threshold  = threshold,
            tenant_id  = tenant_id,
            user_id    = user_id,
            session_id = session_id,
            plan       = plan,
            context_threshold = context_threshold,
        )
        ms              = (time.perf_counter() - t0) * 1000

        if hit is not None:
            # _stats["hits"] AND _stats["saved_cost"] are both incremented
            # inside .get() — see #42 / #88 notes there. cached_call() applies
            # only the *delta* when an explicit per-call cost_per_call override
            # was passed, so per-call accounting still works for users who
            # mix instance-default and per-call costs.
            if cost_per_call is not None and cost_per_call != self._cost_per_call:
                self._stats["saved_cost"] += (cost_per_call - self._cost_per_call)
            # The hit's turn is recorded by get() (oss-0049; it was recorded here, with a second embed, since
            # v0.6.1). Remote transport: the gateway records it.
            return {
                "response":      hit,
                "source":        "cache",
                "similarity":    round(sim, 4),
                "latency_ms":    round(ms, 2),
                "cache_hit":     True,
                "context_depth": depth,
            }

        response = llm_fn(query, **llm_kwargs)
        # oss-0044: an llm_fn may return sulci.with_usage(text, usage); set() reads the counts from it (with_usage
        # has already checked them, so set() cannot raise for them), and the caller gets the plain text back.
        # oss-0090: Cache's own set reports whether it stored (Cache._set, as sulci-proxy reads it); a subclass
        # override or an instance-wrapped set (redaction, auditing) must run, and then the outcome cannot be read.
        stored = None
        try:
            if type(self).set is Cache.set and "set" not in vars(self):
                stored = self._set(query, response, tenant_id=tenant_id, user_id=user_id, session_id=session_id,
                                   plan=plan, standalone=standalone)
            else:
                self.set(query, response, tenant_id=tenant_id, user_id=user_id, session_id=session_id, plan=plan,
                         standalone=standalone)
        except SulciSessionError as exc:
            stored = getattr(exc, "stored", None)
            _log.warning("sulci.Cache: cached_call returned the LLM response; %s", exc)
        response = plain_text(response)
        ms = (time.perf_counter() - t0) * 1000
        # _stats["misses"] is incremented inside .get() above — see #42.
        return {
            "response":      response,
            "source":        "llm",
            "similarity":    round(sim, 4),
            "latency_ms":    round(ms, 2),
            "cache_hit":     False,
            "context_depth": depth,
            "stored":        stored,
        }

    # ── context management API ────────────────────────────────────

    def get_context(self, session_id: str, *, tenant_id: Optional[str] = None,
                    user_id: Optional[str] = None) -> ContextWindow:
        """
        Return the ContextWindow for a session (creates one if new).

        Use this to manually inject prior turns, inspect history, or
        pre-seed context before the first cached_call::

            ctx = cache.get_context("user-42")
            ctx.add_turn("I am building a Python web scraper", role="user")
            ctx.add_turn("Great! Let me help with that.", role="assistant")

        Raises RuntimeError if context_window == 0.

        0.9.3: a session belongs to a tenant and, when personalized, a user —
        pass the same ``tenant_id`` / ``user_id`` as to ``get`` and ``set``.
        """
        refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
        if self._sessions is None:
            raise RuntimeError(
                "Context tracking is disabled. "
                "Initialise Cache with context_window > 0 to enable it.\n"
                "Example: Cache(backend='sqlite', context_window=6)"
            )
        return self._sessions.get(self._session_key(session_id, tenant_id, user_id))

    def clear_context(self, session_id: str, *, tenant_id: Optional[str] = None,
                      user_id: Optional[str] = None) -> None:
        """
        Clear conversation history for a session without removing cache entries.

        Call this when a user starts a new topic or when a conversation ends.
        0.9.3: pass the same ``tenant_id`` / ``user_id`` as to ``get`` and ``set``.
        0.10.0: raises ``sulci.sessions.SulciSessionError`` when an injected session store fails — the
        history was NOT cleared.
        """
        refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
        if self._sessions:
            self._sessions.delete(self._session_key(session_id, tenant_id, user_id))

    def context_summary(self, session_id: Optional[str] = None, *, tenant_id: Optional[str] = None,
                        user_id: Optional[str] = None) -> dict:
        """
        Return a human-readable summary of session context.

        If session_id is None, returns a summary of ALL active sessions.
        """
        if self._sessions is None:
            return {"context_window": 0, "message": "Context tracking disabled."}
        if not session_id and (tenant_id is not None or user_id is not None):
            # 0.9.3: tenant_id / user_id name ONE session's scope; without a session_id this is the
            # every-session view, and silently ignoring the scope would hand back other tenants' sessions.
            raise TypeError("context_summary(): tenant_id and user_id need a session_id — "
                            "without one the summary covers every session")
        if session_id:
            refuse_reserved_scope(tenant_id, user_id, personalized=self.personalized)
            win = self._sessions.get(self._session_key(session_id, tenant_id, user_id))
            return {"session_id": session_id, **win.summary()}
        return self._sessions.summary()

    # ── stats + lifecycle ─────────────────────────────────────────

    def stats(self) -> dict:
        """Return hit/miss statistics for this cache instance."""
        total = self._stats["hits"] + self._stats["misses"]
        base  = {
            **self._stats,
            "total_queries": total,
            "hit_rate": round(self._stats["hits"] / total, 4) if total else 0.0,
        }
        if self._sessions:
            base["active_sessions"] = len(self._sessions.active_sessions())
        observer = self.__dict__.get("_observer")       # 1.5.0 (oss-0070); absent on a stand-in built without __init__
        if observer is not None:
            base["observe"] = observer.stats()
        # D15 — passive nudge after 100 queries on this instance.
        # Wrapped to never affect the returned stats dict on failure.
        try:
            self._maybe_nudge()
        except Exception:
            pass
        return base

    def _maybe_nudge(self) -> None:
        """Print the one-shot connect() nudge to stderr if conditions match.

        See module docstring near ``_NUDGE_SHOWN`` for the suppression
        order. This method is called from :meth:`stats`; failures are
        swallowed by the caller.
        """
        global _NUDGE_SHOWN

        if _NUDGE_SHOWN:
            return
        if os.environ.get("SULCI_QUIET") == "1":
            return
        if self._query_count < _NUDGE_THRESHOLD:
            return

        # Already connected? Don't nudge — they've taken the action.
        try:
            import sys as _sys
            _sulci = _sys.modules.get("sulci")
            if _sulci is not None and getattr(_sulci, "_telemetry_enabled", False):
                _NUDGE_SHOWN = True   # don't re-check on every stats() call
                return
        except Exception:
            pass

        _NUDGE_SHOWN = True
        import sys as _sys
        _sys.stderr.write(
            f"[sulci] {self._query_count} cached queries — connect to sulci.io "
            "for free, persistent stats: https://sulci.io/connect "
            "(set SULCI_QUIET=1 to silence)\n"
        )

    def clear(self) -> None:
        """Remove all cached entries, reset stats, and clear all sessions — every tenant's and user's, in
        the built-in store or an injected one (0.9.3: an injected store's were left in place).

        If the backend cannot confirm the erasure — the managed backend raises
        ``sulci.errors.SulciErasureError`` (0.9.3, in ``sulci.backends.cloud`` until 0.10.0) — the exception
        propagates before anything else is reset, so stats and sessions still describe the cache that is still there.
        0.10.0: if an injected session store then fails, ``sulci.sessions.SulciSessionError`` — the
        entries WERE cleared and the ``clear`` event is emitted; the conversation histories were NOT
        cleared, and stats are left as they were.
        """
        self._backend.clear()
        if self._observer is not None:
            # 1.5.0 (oss-0070): the observe file's stored text goes with the entries; the measured numbers stay.
            try:
                self._observer.forget(everything=True)
            except Exception as exc:
                raise SulciErasureError(
                    "clear", None, type(exc).__name__,
                    detail=(f"the cache entries WERE cleared, but the observe file's review pairs and pending answers "
                            f"could not be deleted ({type(exc).__name__}); the conversation histories and stats were "
                            "not touched. Retry, or run `python -m sulci.observe forget`.")) from exc
        session_error = None
        if self._sessions:
            try:
                self._sessions.clear_all()   # 0.9.3: before the stats, so a failure leaves them as they were
            except SulciSessionError as exc:
                session_error = exc          # 0.10.0: raised below, once the cleared entries are accounted for
        if session_error is None:
            self._stats = {"hits": 0, "misses": 0, "saved_cost": 0.0}

        # v0.5.0 — structured event sink (additive; defaults to NullSink)
        try:
            self._event_sink.emit(CacheEvent(
                event_type      = "clear",
                backend_id      = self.backend,
                embedding_model = self.embedding_model,
                timestamp       = time.time(),
            ))
        except Exception:
            pass

        if session_error is not None:
            raise SulciSessionError(
                f"Cache.clear: the entries WERE cleared, but {session_error}"
            ) from session_error.__cause__

    def delete_user(self, user_id: str, *, tenant_id: Optional[str] = None) -> dict:
        """Erase one end user of one tenant: their cache entries and their conversation history.

        0.10.0. Removes every entry the backend filed under (``tenant_id``, ``user_id``) — expired ones too — and
        every session of that user in the session store (the built-in one or an injected one), and returns
        ``{"entries": N, "sessions": M}``. A user with nothing stored gives ``{"entries": 0, "sessions": 0}``, so
        the call can be repeated: a retry after a failure completes the erasure. Pass the ``user_id`` and
        ``tenant_id`` your application passed to ``get``, ``set`` and ``cached_call`` — a stable, system-assigned
        id: Sulci stores whatever string it is given, so an email address in one call and an internal id in the
        next are two users to it.

        Raises:
            ValueError: ``user_id`` is ``None``, ``""``, ``"global"``, another falsy value or not valid Unicode
                text, or ``tenant_id`` is reserved — the same rule as ``get`` and ``set``. Nothing is touched.
            ValueError: the cache is not personalized (``personalized=False``): it files no entry or session
                under a user, so there is nothing to erase per user; ``clear()`` is the erasure route. Nothing is
                touched.
            TypeError: ``tenant_id`` on the managed backend, where the API key decides the tenant. Nothing is
                sent.
            NotImplementedError: the backend has no ``delete_user`` (``Backend`` protocol, 0.10.0). Nothing is
                touched.
            sulci.errors.SulciErasureError: the backend failed (``entries`` and ``sessions`` are ``None``; the
                session store was not touched), or the session store failed after the entries WERE erased
                (``entries`` is their count, ``sessions`` is ``None``), or, on the managed backend, the gateway
                did not confirm the erasure (the counts it confirms, if any). Retry the call.

        The call is not a transaction: an entry or turn written for the same user while it runs may survive it,
        so stop serving the user first; a repeated call removes what survived. When it returns, no lookup
        through Sulci, by any user or tenant, can return an entry or blend a turn filed under this user. It does
        not guarantee the bytes are gone from disk (SQLite pages until ``VACUUM``; deleted points until a vector
        store compacts; a Redis snapshot written earlier), nor from copies Sulci does not control: event sinks,
        logs, telemetry already sent, backups, an LLM provider's logs.

        Entries stored while the cache was not personalized are not attributable to a user and are not erased.
        After a complete erasure one ``delete_user`` event is emitted, WITHOUT the user id: an event sink is a
        copy of data the erasure cannot reach.
        """
        refuse_reserved_scope(tenant_id, user_id, personalized=True)
        if user_id is None:
            raise ValueError("delete_user() needs the user_id to erase; None names no user (entries stored "
                             "without a user are in the shared scope, which only clear() removes)")
        if self._is_remote_transport and tenant_id is not None:
            raise TypeError("delete_user(): tenant_id is not accepted on the managed backend — the API key decides "
                            "the tenant, and the user is erased in that tenant across all of its keys")
        if not self.personalized:
            raise ValueError(
                "delete_user() needs a Cache built with personalized=True. Without it, get(), set() and "
                "cached_call() ignore user_id: entries and conversation history are filed under no user, so none "
                "of them can be found and erased per user. Nothing was erased. clear() erases the whole cache.")
        erase = getattr(self._backend, "delete_user", None)
        if not callable(erase):
            raise NotImplementedError(
                f"{type(self._backend).__name__} has no delete_user(): it cannot erase one user's entries "
                "(sulci.backends.Backend, 0.10.0). Nothing was erased.")

        if self._is_remote_transport:
            result = self._delete_user_remote(user_id)
        else:
            try:
                entries = erase(user_id, tenant_id=tenant_id)
            except Exception as exc:
                raise SulciErasureError(
                    "delete_user", None, type(exc).__name__,
                    detail=(f"the backend failed to erase the user's entries ({type(exc).__name__}); the "
                            "conversation history was not touched. Retry the call.")) from exc
            if not _is_count(entries):
                raise SulciErasureError(
                    "delete_user", None, "not_a_count",
                    detail=(f"the backend's delete_user() returned {type(entries).__name__}, not a count, so the "
                            "erasure is not confirmed; the conversation history was not touched"))
            sessions = 0
            if self._sessions is not None:
                try:
                    sessions = self._sessions.clear_scope(_user_scope(tenant_id, user_id))
                except Exception as exc:
                    raise SulciErasureError(
                        "delete_user", None, type(exc).__name__, entries=entries,
                        detail=(f"the user's {entries} cache entries WERE erased, but the session store failed "
                                f"to erase their conversation history ({type(exc).__name__}); it was NOT "
                                "erased. Retry the call.")) from exc
                if not _is_count(sessions):
                    raise SulciErasureError(
                        "delete_user", None, "not_a_count", entries=entries,
                        detail=(f"the user's {entries} cache entries WERE erased, but the session store's "
                                f"clear_scope() returned {type(sessions).__name__}, not a count, so the erasure "
                                "of their conversation history is not confirmed. Retry the call."))
            result = {"entries": entries, "sessions": sessions}
            if self._observer is not None:
                # 1.5.0 (oss-0070): the user's review pairs and pending answers in the observe file.
                try:
                    result["observe_pairs"] = self._observer.forget(self._observe_scope(tenant_id, user_id))
                except Exception as exc:
                    raise SulciErasureError(
                        "delete_user", None, type(exc).__name__, entries=entries, sessions=sessions,
                        detail=(f"the user's {entries} cache entries and {sessions} sessions WERE erased, but their "
                                f"review pairs in the observe file could not be deleted ({type(exc).__name__}). "
                                "Retry the call.")) from exc

        try:
            self._event_sink.emit(CacheEvent(
                event_type      = "delete_user",
                tenant_id       = tenant_id,
                user_id         = None,          # never the erased user's id: a sink is a copy erasure cannot reach
                backend_id      = self.backend,
                embedding_model = self.embedding_model,
                timestamp       = time.time(),
            ))
        except Exception:
            pass
        return result

    def _delete_user_remote(self, user_id) -> dict:
        """The managed backend: DELETE /v1/cache/user/{id}, mapped to delete_user's shape. The gateway erases the
        user's entries and sessions in the API key's Sulci account; this Cache holds neither locally."""
        try:
            body = self._backend.delete_user(user_id)
        except SulciErasureError as exc:
            # A 503 erasure_incomplete answer says which half completed (entries_status / sessions_status). As on the
            # self-hosted path, .entries / .sessions carry the count of a half that completed and None for one that
            # did not; a partial count the gateway gives for a failed half stays in .body, and the message says it.
            b = exc.body if isinstance(exc.body, dict) else {}
            done = {half: b[key] for half, key in (("entries", "deleted"), ("sessions", "sessions_deleted"))
                    if b.get(f"{half}_status") == "ok" and _is_count(b.get(key))}
            if not done:
                raise
            entries, sessions = done.get("entries"), done.get("sessions")
            said = [f"the user's {entries} cache entries WERE erased" if entries is not None
                    else "the cache entries were NOT all erased",
                    f"{sessions} sessions WERE erased" if sessions is not None
                    else "the conversation history was NOT all erased"]
            raise SulciErasureError(
                exc.operation, exc.status, exc.error, exc.body, entries, sessions,
                detail=f"HTTP {exc.status}: {_short(exc.error)} — {'; '.join(said)}. Retry the call.") from exc
        entries, sessions = body.get("deleted"), body.get("sessions_deleted")
        if not (_is_count(entries) and _is_count(sessions)):
            raise SulciErasureError(
                "delete_user", None, "unexpected_response", body,
                detail="the gateway answered ok but did not give both counts (deleted, sessions_deleted)")
        return {"entries": entries, "sessions": sessions}

    def __repr__(self) -> str:
        ctx = f", context_window={self.context_window}" if self.context_window else ""
        return (
            f"Cache(backend={self.backend!r}, "
            f"threshold={self.threshold}"
            f"{ctx}, "
            f"hits={self._stats['hits']}, "
            f"misses={self._stats['misses']})"
        )


# oss-0113: the library's own methods, to tell when they have been replaced on the class (sulci/_same_question.py).
_CACHE_GET, _CACHE_SET = Cache.get, Cache.set
