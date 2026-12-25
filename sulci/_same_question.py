# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci/_same_question.py
=======================
oss-0113 (1.18.0): an answer the identifier guard turns away only for an amount or a clock time is kept for the SAME
question, and for no other. The hosted chat route does the same (sulci-platform 0792, ``services/same_question.py``; the
rules below are that module's).

The guard (``chat_rules.answer_allowed``) turns away a bread recipe that says 450\u00b0F, "Yes" to "Can I upload a 25 MB
file?", and "It closes at 7pm" to "Is the desk open at 5pm?". Each is a good answer to the question it was given to, so it
may answer that question again. For a different question the guard may be all that stands in the way, so there it decides.

Only amounts and times: an answer that differs from the question in a code or another number of three or more digits is
not kept at all, as before.

How it is kept apart: the entry is stored under a tenant scope of its own, the lookup's scope plus the question's key
(``own_scope``). Every backend filters by tenant inside its search, so no other question's lookup, and no plain
``Cache.get``, can find it. A lookup reads its own scope first, then this one (``Cache._get(own_scope=)``).

Not used:
- with a ``user_id``: ``delete_user`` erases by tenant and user, and would not find an entry in another scope;
- on the managed backend, which takes no tenant, on a custom backend that does not declare
  ``ENFORCES_TENANT_ISOLATION = True``, and for a ``Cache`` whose ``get`` or ``set`` is replaced;
- in a lookup blended with a conversation.

Not public API: ``sulci-proxy`` and the LangChain, LiteLLM and LlamaIndex adapters use it.
"""
from __future__ import annotations

import hashlib
import inspect
import re
import unicodedata
from typing import Any, Callable, Optional

from sulci.chat_rules import CLOCK_UNITS, PRODUCT_NAMES, _tidy, _unit, answer_allowed, ids


#: An amount or a clock time that stands by itself, on one line. Much stricter than chat_rules.QUANTITY, on purpose: that one
#: reads "482913 - 10 minutes" as one phrase and "Mountain$4821River" as dollars, which is safe where more quantities mean
#: more refusals. Here a number that is taken for an amount may be stored, so a doubtful one is not (0792's review).
_N = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,3})?"
_END = r"\+?(?=[)\]\"'~,;:!?.]*(?:$|\s)|[/-]\d|/[A-Za-z]|-[A-Za-z]{3})"
_OPENS = re.compile(r"(?:^|\s)[(\[\"'~\u2248\u2264\u2265<>\u00b1=]*$|\d\u00b0?[CFcf][/-]$")     # what may stand right before one
_CODE_FIRST = re.compile(r"\b[A-Z]{1,3} $", re.ASCII)       # "Error E 24 times out": chat_rules.SPACED_CODE
_AMOUNT = re.compile(
    r"(?<![\w.,])(?:"
    r"(?:(?:US|CA|AU)?[$\u20ac\u00a3\u00a5\u20b9]|(?:USD|EUR|GBP|CAD|AUD)[ \u00a0])" + _N + r"(?:(?: ?- ?| to )[$\u20ac\u00a3\u00a5\u20b9]?" + _N + r")?(?:[kKmM]|bn)?" + _END +
    r"|\d{1,2}[:.]\d{2}(?::\d{2})?(?:[ \u00a0]?[AaPp]\.?[Mm]\b\.?)?" + _END +
    r"|\d{1,2}[ \u00a0]?[AaPp]\.?[Mm]\b\.?" + _END +
    r"|(?P<n>" + _N + r")(?:(?: ?- ?| to )(?P<to>" + _N + r"))?(?P<gap>[ \u00a0-]?)"
    r"(?P<unit>[%\u20ac]|\u00b0[ \u00a0]?[A-Za-z]?|[A-Za-z]+[\u00b2\u00b3]?(?:[ \u00a0][A-Za-z]+)?)" + _END + r")")

#: A question that asks for something to be made up, or for a secret: two people who ask it in the same words must not get
#: the same one. "How do I pick a mattress?" asks for neither.
_MAKE_ONE_UP = re.compile(
    r"\b(generate|random(ly)?|make up|invent|come up with|think of an?|password|passcode|passphrase|otp)\b"
    r"|\A(?!\W*(how|which|what|why|when|where|who|do|does|did|is|are|can|should)\b).*"
    r"\b(give|get|send|create|make|issue|assign|suggest|need|want|like|pick|choose)\b.{0,40}"
    r"\b(pin|codes?|tokens?|numbers?|keys?|ids?|tickets?|vouchers?|coupons?|prices?)\b",
    re.IGNORECASE | re.DOTALL)


def question_key(question: str) -> str:
    """The same question has the same key: spacing is ignored, and so are capitals, except where they can carry meaning: in
    a question with a digit, in a word with capitals inside or all through it ("MBps", "mW", "MW"), and in a word of one
    or two letters ("Mg")."""
    q = " ".join(unicodedata.normalize("NFC", question).split())
    if not any(c.isnumeric() for c in q):
        if q.isupper():
            q = q.lower()
        else:
            q = re.sub(r"[^\W\d_]+", lambda m: m.group().lower() if m.start() == 0 and m.group().istitle()
                       or m.group() == "I" or (len(m.group()) > 2 and m.group().istitle()) else m.group(), q)
    return hashlib.sha256(q.encode("utf-8", "surrogatepass")).hexdigest()


def _without_amounts(text: str) -> str:
    """TEXT with every amount and clock time that stands by itself taken out."""
    def out(m):
        if not _OPENS.search(m.string[max(0, m.start() - 9):m.start()]):
            return m.group()
        if m.group("n") is None:
            return " , "
        if _CODE_FIRST.search(m.string[max(0, m.start() - 5):m.start()]):
            return m.group()
        n, to, word = m.group("n"), m.group("to"), m.group("unit")
        if to is not None:                                   # a range runs upward: "350-400", not "482913 - 10"
            a, b = float(n.replace(",", "")), float(to.replace(",", ""))
            if not a < b <= 20 * a:
                return m.group()
        if word == "\u20ac":
            return " , "
        first = re.split(r"[ \u00a0]", word)[0]
        if len(first) == 1 and first.isalpha() and (
                len(to or n) > 5 or first.isupper() and m.group("gap") and (first not in "CF" or len(to or n) > 3)):
            return m.group()                                 # "4829 C" and "482913F" may be codes; "450 F" is not
        if _unit(word) and _unit(word) not in CLOCK_UNITS:
            return " , "
        if _unit(first) and _unit(first) not in CLOCK_UNITS:
            return " , " + word[len(first):]
        return m.group()

    def line(raw):                                           # Markdown's marks and table bars read as spaces
        raw = raw.replace("|", " ") if raw.lstrip().startswith("|") else raw
        return _AMOUNT.sub(out, _tidy(re.sub(r"<br */?>|(?<!\S)[*`]+|[*`]+(?=[\s.,;:!?)]|$)|\\(?=\$)", " ", raw)))

    return "\n".join(line(raw) for raw in re.split(r"[\r\n]+", PRODUCT_NAMES.sub(" ", text)))


def may_be_kept(question: str, answer: str) -> bool:
    """Whether an answer the guard turned away may be kept for its own question: beside their amounts and times, the two
    name the same identifiers, and the question does not ask for something to be made up."""
    return (not _MAKE_ONE_UP.search(question)
            and ids(_without_amounts(answer)) == ids(_without_amounts(question)))


#: Request fields that make a provider look things up: OpenAI, OpenRouter, xAI, Qwen, Perplexity.
_WEB_FIELDS = ("web_search_options", "plugins", "search_parameters", "enable_search", "web_search", "search_mode",
               "search_recency_filter", "search_domain_filter")
_WEB_MODELS = re.compile(r"search|sonar|:online|\bplugins\b", re.IGNORECASE)


def searches_the_web(model: Any = None, *params: Any) -> bool:
    """Whether the provider looks things up for this call, by the model's name or by a field in one of PARAMS (dicts). Its
    amounts and times are live, so they are not kept. A service that searches without saying so is not recognised."""
    if _WEB_MODELS.search(str(model or "")):
        return True
    for p in params:
        if isinstance(p, dict) and (any(p.get(f) not in (None, False) for f in _WEB_FIELDS)
                                    or searches_the_web(None, p.get("extra_body"))):
            return True
    return False


def own_scope(tenant_id: Optional[str], question: str) -> str:
    """The tenant scope that holds the answers kept for QUESTION beside TENANT_ID's own."""
    key = f"q{question_key(question)}"
    return f"{tenant_id}::{key}" if tenant_id else key


def _takes_accept(cache: Any) -> bool:
    """Whether CACHE is a local Cache whose ``get`` is ``Cache.get`` and takes ``accept=`` (one that a tool replaced on
    the class may not)."""
    from sulci.core import _CACHE_GET, Cache
    if (not isinstance(cache, Cache) or getattr(cache, "_is_remote_transport", False)
            or getattr(type(cache), "get", None) is not Cache.get or "get" in vars(cache)):
        return False
    if Cache.get is _CACHE_GET:
        return True
    try:
        params = inspect.signature(Cache.get).parameters
    except (TypeError, ValueError):
        return False
    return "accept" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def supported(cache: Any, user_id: Optional[str] = None) -> bool:
    """Whether CACHE can keep an answer for one question: a local Cache whose own get and set run (replaced on neither
    the object, a subclass nor the class), on a backend that declares it keeps tenants apart, and no user."""
    from sulci import core
    return (not user_id and _takes_accept(cache) and core.Cache.get is core._CACHE_GET
            and getattr(type(cache), "set", None) is core._CACHE_SET and "set" not in vars(cache)
            and getattr(getattr(cache, "_backend", None), "ENFORCES_TENANT_ISOLATION", False) is True)


def lookup(cache: Any, question: str, allowed: Callable[[Any], bool], **kw: Any) -> tuple:
    """``cache.get`` with ALLOWED (the identifier guard, on the stored response), then the answers kept for QUESTION."""
    if _takes_accept(cache):
        def accept(response, _sim):
            return allowed(response)
        # Nothing is ever kept for a question that asks for something to be made up: one search is enough.
        if supported(cache, kw.get("user_id")) and not _MAKE_ONE_UP.search(question):
            return cache._get(question, accept=accept, own_scope=own_scope(kw.get("tenant_id"), question), **kw)
        kw["accept"] = accept
    response, similarity, depth = cache.get(question, **kw)
    if response is not None and not allowed(response):
        response = None
    return response, similarity, depth


def how_to_store(cache: Any, question: str, answer: str, *, tenant_id: Optional[str] = None,
                 user_id: Optional[str] = None, live: bool = False) -> tuple:
    """``(may be stored, own scope or None)`` for ANSWER, by the identifier guard: stored for every question, stored for
    QUESTION only (in the scope returned), or not stored."""
    if answer_allowed(question, answer):
        return True, None
    if not live and supported(cache, user_id) and may_be_kept(question, answer):
        return True, own_scope(tenant_id, question)
    return False, None
