# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_warm.py — oss-0079: cache warming (``Cache.set_many``, ``AsyncCache.aset_many``, ``sulci-warm``) and
replace-on-store for Qdrant.

Decided in sulci-platform ``docs/rfcs/cache-warming-design.md``. What these tests hold the code to:

* every item is checked before anything is embedded or stored, and one bad item refuses the call;
* a warmed entry is standalone, scoped by one ``tenant_id`` (and ``user_id`` only when personalized), and REPLACED
  when the same question is warmed again -- on Qdrant too, whose stores took a random id until oss-0079;
* a store failure is reported against its item, never swallowed;
* the managed backend sends ``POST /v1/cache/warm`` in chunks of at most 100, reports what the gateway stored, and
  raises (never falls back to ``/v1/cache/set``) when the route is missing;
* the CLI exits 0 / 1 / 2 and names file lines, not item indexes.

Runs offline: embedded Qdrant, SQLite and the deterministic FakeEmbedder (plumbing, not retrieval quality).
"""
from __future__ import annotations

import asyncio
import importlib
import json
import sqlite3
import time

import httpx
import pytest

from sulci import AsyncCache, Cache
from sulci.backends.sqlite import SQLiteBackend

from _fake_embedder import FakeEmbedder   # as conftest.py explains: bare `pytest` puts tests/ on sys.path, not the repo root

try:
    import qdrant_client  # noqa: F401
    from sulci.backends.qdrant import QdrantBackend
    HAVE_QDRANT = True
except ImportError:                       # pragma: no cover
    HAVE_QDRANT = False

def _warm():
    """``sulci.warm`` as it is NOW in sys.modules. Three telemetry suites drop every ``sulci`` module and re-import it
    (to start from fresh settings), and in one process (publish.yml's ``pytest tests/ sulci/tests/``) that happens
    after this file was imported: a ``WarmResult`` or ``main`` imported at the top of this file is then a stale copy,
    while the code under test uses the re-imported module. Measured: PR #223's first CI run. So these tests look the
    module up when they run."""
    return importlib.import_module("sulci.warm")


def warm_main(argv):
    return _warm().main(argv)


needs_qdrant = pytest.mark.skipif(not HAVE_QDRANT, reason="qdrant-client not installed")

FAQ = [
    {"query": "how do I reset my password", "response": "Settings, Security, Reset password."},
    {"query": "what are your opening hours", "response": "9 to 5, Monday to Friday."},
    {"query": "do you ship to canada", "response": "Yes, in 5 to 7 days."},
]

_OPEN: list = []


@pytest.fixture(autouse=True)
def _close_backends():
    # Each embedded Qdrant holds files open; the whole suite on macOS's 256 ran out once (oss-0064 kit v2).
    yield
    while _OPEN:
        try:
            _OPEN.pop()._client.close()
        except Exception:
            pass


def _qdrant(tmp_path, name="q", cls=None):
    b = (cls or QdrantBackend)(db_path=str(tmp_path / name), dimension=FakeEmbedder().dimension)
    _OPEN.append(b)
    return b


def _cache(backend, **kw):
    kw.setdefault("threshold", 0.9)
    return Cache(backend=backend, embedding_model=FakeEmbedder(), telemetry=False, **kw)


def _points(backend) -> int:
    return backend._client.count(collection_name=backend.COLLECTION, exact=True).count


def _rows(backend) -> int:
    return backend._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]


class ListSink:
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


# ── the basics, on both batch backends ──────────────────────────────────────────────────────────────────────────

@pytest.fixture(params=["sqlite", "qdrant"])
def backend(request, tmp_path):
    if request.param == "qdrant":
        if not HAVE_QDRANT:
            pytest.skip("qdrant-client not installed")
        return _qdrant(tmp_path)
    return SQLiteBackend(db_path=str(tmp_path / "s"))


def _count(backend) -> int:
    return _points(backend) if HAVE_QDRANT and isinstance(backend, QdrantBackend) else _rows(backend)


def test_set_many_stores_and_serves(backend):
    cache = _cache(backend)
    result = cache.set_many(FAQ)
    assert isinstance(result, _warm().WarmResult)
    assert (result.stored, result.failed, result.duplicates, result.ok) == (3, [], 0, True)
    for item in FAQ:
        assert cache.get(item["query"])[0] == item["response"]
    assert _count(backend) == 3


def test_rewarm_replaces_the_entry(backend):
    cache = _cache(backend)
    cache.set_many(FAQ)
    result = cache.set_many([{"query": FAQ[0]["query"], "response": "Edited: use the Forgot password link."}])
    assert result.stored == 1
    assert cache.get(FAQ[0]["query"])[0] == "Edited: use the Forgot password link."
    assert _count(backend) == 3, "a re-warm must replace, not add a second entry beside the old one"


def test_the_same_question_twice_in_one_call_keeps_the_last(backend):
    cache = _cache(backend)
    result = cache.set_many([FAQ[0], FAQ[1], {"query": FAQ[0]["query"], "response": "second"}])
    assert (result.stored, result.duplicates) == (2, 1)
    assert cache.get(FAQ[0]["query"])[0] == "second"
    assert _count(backend) == 2


def test_one_bad_item_refuses_the_call_before_anything_is_stored(backend):
    cache = _cache(backend)
    with pytest.raises(ValueError, match=r"item 2: 'response' must be a non-empty string"):
        cache.set_many(FAQ[:2] + [{"query": "q", "response": ""}])
    assert _count(backend) == 0
    with pytest.raises(ValueError, match=r"item 0: unknown key\(s\) \['answer'\]"):
        cache.set_many([{"query": "q", "response": "r", "answer": "typo"}])
    with pytest.raises(ValueError, match=r"item 1: .*reserved"):
        cache.set_many([FAQ[0], {"query": "q", "response": "r", "metadata": {"tenant_id": "other"}}])
    with pytest.raises(TypeError, match=r"item 0: must be a mapping"):
        cache.set_many([("q", "r")])
    with pytest.raises(TypeError, match="not a single str"):
        cache.set_many("how do I reset my password")
    with pytest.raises(TypeError, match="not a single dict"):
        cache.set_many(FAQ[0])
    assert _count(backend) == 0


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "64"])
def test_batch_size_is_checked(backend, bad):
    with pytest.raises(ValueError, match="batch_size"):
        _cache(backend).set_many(FAQ, batch_size=bad)


def test_empty_items_store_nothing(backend):
    assert _cache(backend).set_many([]).stored == 0


# ── scope ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_user_id_needs_personalized(backend):
    with pytest.raises(ValueError, match="personalized=True"):
        _cache(backend).set_many(FAQ, user_id="u1")
    assert _count(backend) == 0


def test_user_scope_when_personalized(backend):
    cache = _cache(backend, personalized=True)
    assert cache.set_many(FAQ[:1], user_id="u1").stored == 1
    assert cache.get(FAQ[0]["query"], user_id="u1")[0] == FAQ[0]["response"]
    assert cache.get(FAQ[0]["query"], user_id="u2")[0] is None
    assert cache.get(FAQ[0]["query"])[0] is None


def test_tenants_are_kept_apart_and_each_replaces_its_own(backend):
    cache = _cache(backend)
    cache.set_many([{"query": FAQ[0]["query"], "response": "for acme"}], tenant_id="acme")
    cache.set_many([{"query": FAQ[0]["query"], "response": "for globex"}], tenant_id="globex")
    assert cache.get(FAQ[0]["query"], tenant_id="acme")[0] == "for acme"
    assert cache.get(FAQ[0]["query"], tenant_id="globex")[0] == "for globex"
    assert cache.get(FAQ[0]["query"])[0] is None
    assert _count(backend) == 2


@pytest.mark.parametrize("bad", ["global", ""])
def test_reserved_scope_ids_are_refused(backend, bad):
    with pytest.raises(ValueError):
        _cache(backend).set_many(FAQ, tenant_id=bad)


# ── lifetime ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_ttl_defaults_to_the_caches_own(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    before = time.time()
    _cache(b, ttl_seconds=3600).set_many(FAQ[:1])
    expires = b._conn.execute("SELECT expires FROM cache").fetchone()[0]
    assert before + 3600 <= expires <= time.time() + 3600


def test_ttl_override_and_none(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    cache = _cache(b, ttl_seconds=3600)
    cache.set_many(FAQ[:1], ttl_seconds=60)
    cache.set_many(FAQ[1:2], ttl_seconds=None)
    rows = dict(b._conn.execute("SELECT query, expires FROM cache").fetchall())
    assert 0 < rows[FAQ[0]["query"]] - time.time() <= 60
    assert rows[FAQ[1]["query"]] == 0.0


@pytest.mark.parametrize("bad", [-1, 1.5, True, "60"])
def test_ttl_is_checked(tmp_path, bad):
    with pytest.raises(ValueError, match="ttl_seconds"):
        _cache(SQLiteBackend(db_path=str(tmp_path / "s"))).set_many(FAQ, ttl_seconds=bad)


# ── metadata, usage, variant ────────────────────────────────────────────────────────────────────────────────────

def test_sqlite_restore_replaces_metadata_too(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    cache = _cache(b)
    cache.set_many([{**FAQ[0], "metadata": {"source": "faq-v1"}}])
    cache.set_many([{**FAQ[0], "metadata": {"source": "faq-v2"}}])
    assert json.loads(b._conn.execute("SELECT metadata FROM cache").fetchone()[0]) == {"source": "faq-v2"}


def test_bad_usage_is_refused_with_its_index(backend):
    with pytest.raises((TypeError, ValueError), match="item 1"):
        _cache(backend).set_many([FAQ[0], {**FAQ[1], "usage": {"input_tokens": -1, "output_tokens": 3}}])


def test_variant_needs_a_variant_backend(tmp_path):
    with pytest.raises(TypeError, match="item 0: .*SUPPORTS_VARIANT"):
        _cache(SQLiteBackend(db_path=str(tmp_path / "s"))).set_many([{**FAQ[0], "variant": "v"}])


@needs_qdrant
def test_variant_entries_are_their_own(tmp_path):
    b = _qdrant(tmp_path)
    cache = _cache(b)
    cache.set_many([FAQ[0], {**FAQ[0], "response": "for the chat endpoint", "variant": "fp1"}])
    assert _points(b) == 2
    assert cache.get(FAQ[0]["query"])[0] == FAQ[0]["response"]
    assert cache.get(FAQ[0]["query"], variant="fp1")[0] == "for the chat endpoint"


# ── Qdrant: replace on every store ──────────────────────────────────────────────────────────────────────────────

@needs_qdrant
def test_qdrant_set_twice_keeps_one_entry(tmp_path):
    b = _qdrant(tmp_path)
    cache = _cache(b)
    cache.set(FAQ[0]["query"], "first")
    cache.set(FAQ[0]["query"], "second")
    assert _points(b) == 1
    assert cache.get(FAQ[0]["query"])[0] == "second"


@needs_qdrant
def test_qdrant_point_id_is_stable_and_scoped():
    pid = QdrantBackend.point_id
    # Golden value: the namespace and the encoding are fixed forever. If this changes, every stored entry becomes a
    # stranger to its own question and the next store adds a second entry again.
    assert pid("abc") == pid("abc", tenant_id=None, user_id=None, variant=None)
    assert pid("abc") == "341bf319-39db-5c66-b5e2-219ab754d231"
    ids = {pid("k"), pid("k", tenant_id="t"), pid("k", user_id="u"), pid("k", variant="v"),
           pid("k", tenant_id="t", user_id="u"), pid("k2")}
    assert len(ids) == 6
    assert pid("k", tenant_id="global") == pid("k"), "None and 'global' are one scope, as the payload says"


@needs_qdrant
def test_qdrant_store_many_last_of_one_id_wins(tmp_path):
    b = _qdrant(tmp_path)
    vec = FakeEmbedder().embed("x")
    b.store_many([{"key": "k", "query": "x", "response": "1", "embedding": vec},
                  {"key": "k", "query": "x", "response": "2", "embedding": vec}])
    assert _points(b) == 1
    assert b.search(vec, 0.5)[0] == "2"


# ── which store path is used, and failures ──────────────────────────────────────────────────────────────────────

class CountingSQLite(SQLiteBackend):
    SUPPORTS_STORE_MANY = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.batches, self.singles = 0, 0

    def store_many(self, entries):
        self.batches += 1
        return super().store_many(entries)

    def store(self, *a, **kw):
        self.singles += 1
        return super().store(*a, **kw)


class OverridesStoreOnly(SQLiteBackend):
    """Overrides store (say, to add a deadline) and does not re-declare the flag: store_many must not be used."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.singles = 0

    def store(self, *a, **kw):
        self.singles += 1
        return super().store(*a, **kw)


def test_store_many_is_used_in_batches(tmp_path):
    b = CountingSQLite(db_path=str(tmp_path / "s"))
    items = [{"query": f"question number {i}", "response": f"answer {i}"} for i in range(10)]
    assert _cache(b).set_many(items, batch_size=4).stored == 10
    assert (b.batches, b.singles) == (3, 0)


def test_an_overriding_subclass_gets_store_per_item(tmp_path):
    b = OverridesStoreOnly(db_path=str(tmp_path / "s"))
    assert _cache(b).set_many(FAQ).stored == 3
    assert b.singles == 3


class FailingBatch(CountingSQLite):
    """store_many fails; store fails for one question only."""

    def store_many(self, entries):
        self.batches += 1
        raise RuntimeError("batch refused")

    def store(self, *a, **kw):
        self.singles += 1
        if kw.get("query") == FAQ[1]["query"]:
            raise ConnectionError("this one")
        return SQLiteBackend.store(self, *a, **kw)


def test_a_failed_batch_is_retried_per_item_and_failures_reported(tmp_path, caplog):
    b = FailingBatch(db_path=str(tmp_path / "s"))
    result = _cache(b).set_many(FAQ)
    assert (result.stored, result.failed, result.ok) == (2, [(1, "ConnectionError")], False)
    assert _rows(b) == 2
    assert FAQ[1]["query"] not in caplog.text, "the items' text is never logged"


class FlakyEmbedder(FakeEmbedder):
    def __init__(self):
        self.calls = 0

    def embed_batch(self, texts):
        self.calls += 1
        if self.calls == 2:
            raise TimeoutError("embedder down")
        return super().embed_batch(texts)


def test_a_batch_that_cannot_be_embedded_fails_alone(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    cache = Cache(backend=b, embedding_model=FlakyEmbedder(), telemetry=False, threshold=0.9)
    items = [{"query": f"question number {i}", "response": f"answer {i}"} for i in range(6)]
    result = cache.set_many(items, batch_size=2)
    assert result.stored == 4
    assert result.failed == [(2, "TimeoutError"), (3, "TimeoutError")]


class ShortEmbedder(FakeEmbedder):
    def embed_batch(self, texts):
        return super().embed_batch(texts)[:-1]


def test_a_short_embed_batch_is_a_failure_not_a_misfiled_entry(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    result = Cache(backend=b, embedding_model=ShortEmbedder(), telemetry=False).set_many(FAQ)
    assert result.stored == 0 and len(result.failed) == 3
    assert _rows(b) == 0


# ── events, sessions, observe mode ──────────────────────────────────────────────────────────────────────────────

def test_one_set_event_per_stored_entry_and_no_session(tmp_path):
    sink = ListSink()
    cache = _cache(SQLiteBackend(db_path=str(tmp_path / "s")), event_sink=sink)
    cache.set_many(FAQ, tenant_id="acme", plan="pro")
    assert [e.event_type for e in sink.events] == ["set"] * 3
    assert {(e.tenant_id, e.session_id, e.plan) for e in sink.events} == {("acme", None, "pro")}


def test_observe_mode_stores_and_records_nothing(tmp_path):
    path = tmp_path / "observe.db"
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    cache = _cache(b, observe=True, observe_path=str(path))
    assert cache.set_many(FAQ).stored == 3
    assert _rows(b) == 3
    con = sqlite3.connect(str(path))
    try:
        assert con.execute("SELECT COUNT(*) FROM observe_events").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM observe_pairs").fetchone()[0] == 0
    finally:
        con.close()


# ── AsyncCache ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_aset_many_consumes_a_generator_and_stores(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "s"))
    acache = AsyncCache(backend=b, embedding_model=FakeEmbedder(), telemetry=False, threshold=0.9)
    result = asyncio.run(acache.aset_many(item for item in FAQ))
    assert result.stored == 3
    assert acache.set_many(FAQ[:1]).stored == 1
    assert _rows(b) == 3


# ── the managed backend: POST /v1/cache/warm ────────────────────────────────────────────────────────────────────

TEST_KEY = "sk-sulci-testkey1234567890"


class Gateway:
    """A fake gateway for /v1/cache/warm: records requests and answers with ``answer(request_body) -> Response``."""

    def __init__(self, answer):
        self.answer, self.bodies, self.paths = answer, [], []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        body = json.loads(request.content)
        self.bodies.append(body)
        return self.answer(body)


def _stores_all(body):
    return httpx.Response(200, json={"stored": len(body["items"]), "failed": 0,
                                     "results": [{"index": i, "stored": True} for i in range(len(body["items"]))]})


def _managed(gateway, **kw):
    cache = Cache(backend="sulci", api_key=TEST_KEY, telemetry=False, **kw)
    cache._backend._client = httpx.Client(base_url="https://gw.test", transport=httpx.MockTransport(gateway))
    return cache


def test_managed_sends_chunks_of_at_most_100_and_reports():
    gw = Gateway(_stores_all)
    items = [{"query": f"question number {i}", "response": f"answer {i}"} for i in range(250)]
    result = _managed(gw).set_many(items, batch_size=500)
    assert result.stored == 250 and result.ok
    assert gw.paths == ["/v1/cache/warm"] * 3
    assert [len(b["items"]) for b in gw.bodies] == [100, 100, 50]
    assert gw.bodies[0]["items"][0] == {"query": "question number 0", "response": "answer 0"}
    assert "user_id" not in gw.bodies[0]


def test_managed_chunks_by_bytes_too():
    gw = Gateway(_stores_all)
    big = "x" * 600_000
    items = [{"query": f"question number {i}", "response": big} for i in range(5)]
    assert _managed(gw).set_many(items).stored == 5
    assert all(len(json.dumps(b).encode()) <= 2 * 1024 * 1024 for b in gw.bodies)
    assert len(gw.bodies) >= 2


def test_managed_sends_metadata_usage_and_user_id():
    gw = Gateway(_stores_all)
    cache = _managed(gw, personalized=True)
    cache.set_many([{**FAQ[0], "metadata": {"source": "faq"}, "usage": {"input_tokens": 12, "output_tokens": 34}}],
                   user_id="u1")
    assert gw.bodies[0] == {"items": [{**FAQ[0], "metadata": {"source": "faq"},
                                       "usage": {"input_tokens": 12, "output_tokens": 34}}], "user_id": "u1"}


def test_managed_per_item_results_are_mapped_back_to_the_callers_indexes():
    def some_fail(body):
        return httpx.Response(200, json={"stored": 2, "failed": 1, "results": [
            {"index": 0, "stored": True}, {"index": 1, "stored": False, "error": "store_failed"},
            {"index": 2, "stored": True}]})
    gw = Gateway(some_fail)
    result = _managed(gw).set_many([FAQ[0], FAQ[0], FAQ[1], FAQ[2]])    # FAQ[0] twice: index 0 is dropped
    assert result.duplicates == 1
    assert result.stored == 2
    assert result.failed == [(2, "store_failed")]


def test_managed_missing_route_raises_and_does_not_fall_back():
    gw = Gateway(lambda body: httpx.Response(404, json={"detail": "Not Found"}))
    with pytest.raises(_warm().WarmUnavailableError, match="predates cache warming"):
        _managed(gw).set_many(FAQ)
    assert gw.paths == ["/v1/cache/warm"], "no /v1/cache/set fallback"


def test_managed_warm_limit_stops_and_fails_the_rest():
    calls = {"n": 0}

    def limit_on_second(body):
        calls["n"] += 1
        if calls["n"] == 1:
            return _stores_all(body)
        return httpx.Response(429, json={"status": 429, "error": "warm_limit_reached", "message": "..."})
    gw = Gateway(limit_on_second)
    items = [{"query": f"question number {i}", "response": f"answer {i}"} for i in range(300)]
    result = _managed(gw).set_many(items)
    assert result.stored == 100
    assert len(result.failed) == 200 and {r for _, r in result.failed} == {"warm_limit_reached"}
    assert len(gw.bodies) == 2, "a refusal every later chunk shares stops the warm"


def test_managed_rate_limit_is_retried(monkeypatch):
    import sulci.backends.cloud as cloud
    slept = []
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    calls = {"n": 0}

    def limited_once(body):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"},
                                  json={"status": 429, "error": "rate_limit_exceeded"})
        return _stores_all(body)
    result = _managed(Gateway(limited_once)).set_many(FAQ)
    assert result.stored == 3 and slept == [2.0]
    assert cloud.SulciCloudBackend.WARM_RATE_LIMIT_RETRIES == 3


def test_managed_server_error_fails_the_chunk_and_carries_on():
    calls = {"n": 0}

    def first_fails(body):
        calls["n"] += 1
        return httpx.Response(503, json={"error": "unavailable"}) if calls["n"] == 1 else _stores_all(body)
    items = [{"query": f"question number {i}", "response": f"answer {i}"} for i in range(150)]
    result = _managed(Gateway(first_fails)).set_many(items)
    assert result.stored == 50 and len(result.failed) == 100
    assert result.failed[0] == (0, "unavailable")


def test_managed_422_raises():
    gw = Gateway(lambda body: httpx.Response(422, json={"error": "validation_error"}))
    with pytest.raises(ValueError, match="422 validation_error"):
        _managed(gw).set_many(FAQ)


def test_managed_transport_error_fails_the_chunk():
    def boom(request):
        raise httpx.ConnectError("down")
    cache = Cache(backend="sulci", api_key=TEST_KEY, telemetry=False)
    cache._backend._client = httpx.Client(base_url="https://gw.test", transport=httpx.MockTransport(boom))
    result = cache.set_many(FAQ)
    assert result.stored == 0 and {r for _, r in result.failed} == {"ConnectError"}


def test_managed_malformed_answer_is_not_counted_as_stored():
    gw = Gateway(lambda body: httpx.Response(200, json={"stored": 3}))
    result = _managed(gw).set_many(FAQ)
    assert result.stored == 0 and {r for _, r in result.failed} == {"unexpected_response"}


def test_managed_refusals_before_anything_is_sent():
    gw = Gateway(_stores_all)
    cache = _managed(gw)
    with pytest.raises(TypeError, match="tenant_id is not accepted"):
        cache.set_many(FAQ, tenant_id="acme")
    with pytest.raises(TypeError, match="ttl_seconds is not supported on the managed backend"):
        cache.set_many(FAQ, ttl_seconds=60)
    with pytest.raises(TypeError, match="variant= is not supported on the managed backend"):
        cache.set_many([{**FAQ[0], "variant": "v"}])
    assert gw.bodies == []


# ── the CLI ──────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_cache(monkeypatch, tmp_path):
    """sulci-warm builds Cache(...) from its flags; here the embedder is the fake one and the backend SQLite."""
    warm = _warm()
    made = {}

    def factory(**kw):
        made.update(kw)
        backend = SQLiteBackend(db_path=str(tmp_path / "cli")) if kw.get("backend") == "sqlite" else kw["backend"]
        return Cache(backend=backend, embedding_model=FakeEmbedder(), telemetry=False,
                     personalized=kw.get("personalized", False))
    monkeypatch.setattr(warm, "_make_cache", factory)
    return made


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_cli_jsonl_stores_and_exits_0(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.jsonl", "\n".join(json.dumps(i) for i in FAQ) + "\n\n")
    assert warm_main([path, "--backend", "sqlite"]) == 0
    out = capsys.readouterr().out
    assert "3 item(s) read" in out and "stored 3, failed 0" in out
    assert fake_cache["backend"] == "sqlite"


def test_cli_csv(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.csv", 'response,query\n"Yes, in 5 to 7 days.",do you ship to canada\n')
    assert warm_main([path, "--backend", "sqlite"]) == 0
    assert "stored 1, failed 0" in capsys.readouterr().out


def test_cli_csv_needs_exactly_two_columns(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.csv", "query,response,metadata\nq,r,{}\n")
    assert warm_main([path, "--backend", "sqlite"]) == 2
    assert "header must be exactly 'query,response'" in capsys.readouterr().err


def test_cli_bad_item_is_refused_by_line(tmp_path, fake_cache, capsys):
    text = json.dumps(FAQ[0]) + "\n\n" + json.dumps({"query": "q", "response": ""}) + "\n"
    path = _write(tmp_path, "faq.jsonl", text)
    assert warm_main([path, "--backend", "sqlite"]) == 2
    err = capsys.readouterr().err
    assert "line 3:" in err and "Nothing was stored" in err
    assert "backend" not in fake_cache, "refused before a Cache was built"


def test_cli_bad_json_is_refused_by_line(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.jsonl", json.dumps(FAQ[0]) + "\n{not json\n")
    assert warm_main([path]) == 2
    assert "line 2: not JSON" in capsys.readouterr().err


def test_cli_dry_run_builds_nothing(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.jsonl", "\n".join(json.dumps(i) for i in FAQ + FAQ[:1]))
    assert warm_main([path, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "1 repeat an earlier question" in out
    assert fake_cache == {}


def test_cli_partial_failure_exits_1_with_lines(tmp_path, monkeypatch, capsys):
    b = FailingBatch(db_path=str(tmp_path / "s"))
    monkeypatch.setattr(_warm(), "_make_cache", lambda **kw: Cache(backend=b, embedding_model=FakeEmbedder(),
                                                                       telemetry=False))
    path = _write(tmp_path, "faq.jsonl", "\n".join(json.dumps(i) for i in FAQ))
    assert warm_main([path, "--backend", "sqlite"]) == 1
    out = capsys.readouterr().out
    assert "stored 2, failed 1" in out and "line 2: not stored (ConnectionError)" in out


def test_cli_user_id_without_personalized_is_refused(tmp_path, fake_cache, capsys):
    path = _write(tmp_path, "faq.jsonl", json.dumps(FAQ[0]))
    assert warm_main([path, "--backend", "sqlite", "--user-id", "u1"]) == 2
    assert "personalized" in capsys.readouterr().err


def test_cli_managed_needs_a_key(tmp_path, fake_cache, monkeypatch, capsys):
    monkeypatch.delenv("SULCI_API_KEY", raising=False)
    path = _write(tmp_path, "faq.jsonl", json.dumps(FAQ[0]))
    assert warm_main([path, "--backend", "sulci"]) == 2
    assert "SULCI_API_KEY" in capsys.readouterr().err


def test_cli_missing_file(tmp_path, capsys):
    assert warm_main([str(tmp_path / "nope.jsonl")]) == 2
    assert "cannot read" in capsys.readouterr().err
