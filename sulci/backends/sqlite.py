# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.

"""
sulci/backends/sqlite.py
SQLite backend — zero infrastructure, embedded database.

Install  : pip install "sulci[sqlite]"
Free tier: fully embedded, no server, no cost ever
Latency  : 5–50 ms (slower than FAISS/Chroma but needs nothing)
Best for : prototyping, low-traffic apps, edge deployments, CI/CD
"""
from __future__ import annotations
import os, sqlite3, json, struct, threading, time, math, warnings
from typing import Optional

from sulci._metadata import checked_metadata


# PRAGMA user_version of the current schema.
#   0 — through 0.9.1: `key` alone was UNIQUE, and no tenant_id column.
#   1 — 0.9.2: a row is unique on (key, tenant_id, user_id).
SCHEMA_VERSION = 1

_CREATE_TABLE = """
    CREATE TABLE {name} (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        key       TEXT NOT NULL,
        query     TEXT NOT NULL,
        response  TEXT NOT NULL,
        embedding BLOB NOT NULL,
        tenant_id TEXT NOT NULL DEFAULT 'global',
        user_id   TEXT NOT NULL DEFAULT 'global',
        expires   REAL NOT NULL DEFAULT 0,
        created   REAL NOT NULL,
        metadata  TEXT NOT NULL DEFAULT '{{}}',
        UNIQUE (key, tenant_id, user_id)
    )
"""
# store / store_many. oss-0079: a replaced entry takes its new metadata too (it kept the old one before, so a re-warm
# with edited metadata left the entry half replaced).
_UPSERT = """
    INSERT INTO cache
        (key, query, response, embedding, tenant_id, user_id,
         expires, created, metadata)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(key, tenant_id, user_id) DO UPDATE SET
        response  = excluded.response,
        embedding = excluded.embedding,
        expires   = excluded.expires,
        metadata  = excluded.metadata
"""
_CREATE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_user    ON cache(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires)",
    "CREATE INDEX IF NOT EXISTS idx_scope   ON cache(tenant_id, user_id)",
)


class SQLiteBackend:
    #: True if this backend enforces tenant_id partition isolation.
    #: When True, search() must not return entries with mismatched tenant_id.
    #: tenant_id is part of a row's identity here, so two tenants never
    #: overwrite each other's entry, and search() filters on it (0.9.3).
    ENFORCES_TENANT_ISOLATION: bool = True     # 0.9.3: search() filters on tenant AND user

    def __init__(self, db_path: str = "./sulci_db"):
        os.makedirs(db_path, exist_ok=True)
        db_file     = os.path.join(db_path, "sulci.db")
        self._db_file = db_file
        self._conn  = sqlite3.connect(db_file, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # 0.10.0: one connection, shared by every thread that uses this backend (AsyncCache runs each call in a
        # worker thread). Statements and commits from two threads interleaved on it: measured with one writer
        # thread beside another, about one call in five raised (InterfaceError, "cannot commit - no transaction is
        # active", SystemError), and delete_user could return 0 with the user's rows still there. Every use of
        # the connection after construction holds this lock.
        self._lock  = threading.RLock()
        self._setup()

    def _setup(self):
        # A current file needs no write lock (and may be read-only).
        conn = self._conn
        if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        # Explicit transaction: BEGIN IMMEDIATE takes the write lock before
        # the version is re-read, so two processes opening the same 0.9.1
        # file cannot both migrate it.
        discarded = 0
        prev_isolation, conn.isolation_level = conn.isolation_level, None
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                exists  = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache'"
                ).fetchone()
                if not exists:
                    conn.execute(_CREATE_TABLE.format(name="cache"))
                elif version < SCHEMA_VERSION:
                    discarded = self._migrate_v0(conn)
                for stmt in _CREATE_INDEXES:
                    conn.execute(stmt)
                if version < SCHEMA_VERSION:
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.isolation_level = prev_isolation
        if discarded:
            warnings.warn(
                f"sulci: upgraded the SQLite cache schema at {self._db_file}; "
                f"discarded {discarded} entr{'y' if discarded == 1 else 'ies'} "
                "written before 0.9.2, whose scope could not be reliably "
                "determined. The cache starts cold and re-populates on misses.",
                RuntimeWarning,
                stacklevel=3,
            )

    @staticmethod
    def _migrate_v0(conn: sqlite3.Connection) -> int:
        """
        Replace a pre-0.9.2 table with an empty one keyed on
        (key, tenant_id, user_id). Returns the number of rows discarded.

        Every old row is discarded, not only those carrying a user_id: under
        the old key no row's scope can be reliably determined, and a row
        stored without a user_id may hold a response written for one. It is
        a cache, so a cold start is the safe cost.
        """
        discarded = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        conn.execute("DROP TABLE cache")
        conn.execute(_CREATE_TABLE.format(name="cache"))
        return discarded

    def _pack(self, vec: list[float]) -> bytes:
        return struct.pack(f"{len(vec)}f", *vec)

    def _unpack(self, blob: bytes) -> list[float]:
        n = len(blob) // 4
        return list(struct.unpack(f"{n}f", blob))

    def _cosine(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na  = math.sqrt(sum(x * x for x in a)) or 1.0
        nb  = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def store(
        self,
        key: str, query: str, response: str, embedding: list[float],
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, expires: Optional[float] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        # The key is derived from the query text alone (Cache.set), so the
        # scope must be part of the conflict target: the same query stored
        # for two users or two tenants is two rows, never one overwritten.
        row = self._row(key, query, response, embedding, tenant_id=tenant_id, user_id=user_id,
                        expires=expires, metadata=metadata)
        with self._lock:
            self._conn.execute(_UPSERT, row)
            self._conn.commit()

    #: oss-0079: Cache.set_many may hand a whole batch to store_many (one transaction). Declared in the class that
    #: defines store and store_many; a subclass that overrides either must declare it again.
    SUPPORTS_STORE_MANY = True

    def store_many(self, entries: list) -> None:
        """oss-0079: store many entries in one transaction. Each entry is a mapping of ``store``'s arguments (``key``,
        ``query``, ``response``, ``embedding``, and optionally ``tenant_id``, ``user_id``, ``expires``,
        ``metadata``). Every entry is checked before anything is written. Not part of the ``Backend`` protocol."""
        rows = [self._row(e["key"], e["query"], e["response"], e["embedding"], tenant_id=e.get("tenant_id"),
                          user_id=e.get("user_id"), expires=e.get("expires"), metadata=e.get("metadata"))
                for e in entries]
        if not rows:
            return
        with self._lock:
            try:
                self._conn.executemany(_UPSERT, rows)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _row(self, key, query, response, embedding, *, tenant_id=None, user_id=None, expires=None, metadata=None):
        return (
            key, query, response,
            self._pack(embedding),
            tenant_id or "global",
            user_id or "global",
            expires or 0.0,
            time.time(),
            json.dumps(checked_metadata(metadata)),   # 0.9.3: the same rule as Cache.set
        )

    def search(
        self,
        embedding: list[float], threshold: float,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, now: Optional[float] = None,
    ) -> tuple[Optional[str], float]:
        now       = now or time.time()
        # 0.9.3: a lookup reads its own scope only — tenant AND user, None meaning the shared scope "global".
        with self._lock:
            rows  = self._conn.execute(
                "SELECT response, embedding, expires FROM cache WHERE tenant_id = ? AND user_id = ?",
                (tenant_id or "global", user_id or "global"),
            ).fetchall()
        best_sim  = 0.0
        best_resp = None
        for row in rows:
            if row["expires"] and now > row["expires"]:
                continue
            sim = self._cosine(embedding, self._unpack(row["embedding"]))
            if sim > best_sim:
                best_sim  = sim
                best_resp = row["response"]
        if best_sim >= threshold:
            return best_resp, best_sim
        return None, best_sim

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cache")
            self._conn.commit()

    def delete_user(self, user_id: str, *, tenant_id: Optional[str] = None) -> int:
        """0.10.0: remove every entry filed under (``tenant_id or "global"``, ``user_id or "global"``) — expired
        ones too — and return how many (the ``Backend`` protocol's contract). One statement, served by
        ``idx_scope``. The rows' pages are freed in the file only when it is vacuumed; until then the bytes may
        remain on disk, unreachable through Sulci."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM cache WHERE tenant_id = ? AND user_id = ?",
                (tenant_id or "global", user_id or "global"),
            )
            self._conn.commit()
            return cur.rowcount
