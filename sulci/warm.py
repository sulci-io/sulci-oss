# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci/warm.py
=============
Cache warming (oss-0079): fill the cache from a FAQ before anyone asks.

    sulci-warm faq.jsonl --backend qdrant --db-path ./sulci_qdrant
    python -m sulci.warm faq.csv --backend sulci          # Sulci Cloud; SULCI_API_KEY

Library: ``Cache.set_many(items)`` / ``AsyncCache.aset_many(items)``, which return a :class:`WarmResult`.

Decided in sulci-platform ``docs/rfcs/cache-warming-design.md`` (2026-12-04). What a warmed entry is:

* **standalone** -- no session. A FAQ answer stands on its own, so the follow-up rule (oss-0049) never applies.
* **one scope per call** -- ``tenant_id``, and ``user_id`` only on a ``Cache(personalized=True)``. ``set`` drops a
  ``user_id`` silently otherwise; ``set_many`` refuses it, because a bulk import of per-user answers would publish
  them to everyone.
* **replaced on re-warm** -- the same question in the same scope replaces its entry (SQLite, Redis, Chroma, and
  Qdrant since oss-0079). FAISS and Milvus still add a second entry.
* **no token counts by default** -- an item may carry the real ``usage`` of the call that wrote its answer; nothing is
  estimated.
* **the Cache's lifetime** -- ``ttl_seconds`` (default the Cache's own, 86400). On Sulci Cloud entries live for the
  deployment's TTL (24 h): re-warm on a schedule.

⚠️ Entries warmed with a different embedder or backend than your application's are never found. The CLI cannot tell on
a self-hosted backend: pass the same ``--backend``, ``--db-path`` and ``--embedding-model`` your application uses.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, List, Mapping, Optional, Tuple

#: The keys an item may carry. Anything else is refused, so a typo ("answer") is not silently dropped.
ITEM_KEYS = frozenset({"query", "response", "metadata", "variant", "usage"})

#: Sulci Cloud's POST /v1/cache/warm limits (the gateway enforces them; the library chunks below them).
MANAGED_MAX_ITEMS = 100
MANAGED_MAX_BODY_BYTES = 2 * 1024 * 1024
#: The budget a chunk is packed to: under the cap, leaving room for the envelope and JSON escaping differences.
MANAGED_CHUNK_BYTES = 1_800_000


class WarmUnavailableError(RuntimeError):
    """The gateway has no ``POST /v1/cache/warm`` (it predates warming). Nothing was stored. ``set_many`` does not fall
    back to one ``/v1/cache/set`` per item: those are billed, limited to 100 per 10 s, and lost without a word when
    refused."""


@dataclass
class WarmResult:
    """What ``set_many`` did.

    ``stored``      entries written (or replaced).
    ``failed``      ``(index, reason)`` for each item that was not stored; ``index`` is the item's position in what was
                    passed, ``reason`` an exception type name or the gateway's error code. Never the item's text.
    ``duplicates``  items that repeated an earlier item's question (and variant) in the same call: only the last one
                    is stored, as a re-warm would replace it.
    """
    stored: int = 0
    failed: List[Tuple[int, str]] = field(default_factory=list)
    duplicates: int = 0

    @property
    def ok(self) -> bool:
        """True when no item failed."""
        return not self.failed

    def __repr__(self) -> str:
        return f"WarmResult(stored={self.stored}, failed={len(self.failed)}, duplicates={self.duplicates})"


# ── validation (Cache.set_many and the CLI's --dry-run) ─────────────────────────────────────────────────────────────

def check_item(index: int, item: Any) -> dict:
    """One item, shape-checked and normalised: ``{query, response, metadata, variant, usage}``. Raises ``TypeError`` or
    ``ValueError`` naming the index. The checks that depend on the Cache (variant support, the managed backend) are
    ``Cache.set_many``'s."""
    from sulci._metadata import checked_metadata
    from sulci._usage import checked_usage, plain_text, usage_of

    where = f"set_many(): item {index}"
    if not isinstance(item, Mapping):
        raise TypeError(f"{where}: must be a mapping with 'query' and 'response', got {type(item).__name__}")
    unknown = sorted(set(item) - ITEM_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; an item takes {sorted(ITEM_KEYS)}")
    query, response = item.get("query"), item.get("response")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"{where}: 'query' must be a non-empty string")
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"{where}: 'response' must be a non-empty string")
    try:
        metadata = checked_metadata(item.get("metadata"))
        usage = item.get("usage")
        usage = checked_usage(usage) if usage is not None else usage_of(response)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{where}: {exc}") from None
    variant = item.get("variant")
    if variant is not None and (not isinstance(variant, str) or not variant or len(variant) > 256):
        raise ValueError(f"{where}: 'variant' must be a string of 1 to 256 characters")
    return {"query": query, "response": plain_text(response), "metadata": metadata or None,
            "variant": variant, "usage": usage}


def dedupe(items: List[dict]) -> Tuple[List[Tuple[int, dict]], int]:
    """``[(index, item)]`` keeping the LAST item for each (query, variant), in first-seen order, and how many were
    dropped. The same question twice in one file is a re-warm within the call: the later answer wins."""
    last = {}
    for i, it in enumerate(items):
        last[(it["query"], it["variant"])] = i
    kept = [(i, it) for i, it in enumerate(items) if last[(it["query"], it["variant"])] == i]
    return kept, len(items) - len(kept)


def managed_chunks(kept: List[Tuple[int, dict]], max_items: int) -> Iterator[List[Tuple[int, dict]]]:
    """Chunks for POST /v1/cache/warm: at most ``max_items`` (≤ 100) items and about 1.8 MB of JSON each."""
    chunk, size = [], 0
    for i, it in kept:
        n = len(json.dumps(wire_item(it)).encode("utf-8")) + 2
        if chunk and (len(chunk) >= max_items or size + n > MANAGED_CHUNK_BYTES):
            yield chunk
            chunk, size = [], 0
        chunk.append((i, it))
        size += n
    if chunk:
        yield chunk


def wire_item(it: dict) -> dict:
    """One item as POST /v1/cache/warm takes it."""
    out = {"query": it["query"], "response": it["response"]}
    if it["metadata"]:
        out["metadata"] = it["metadata"]
    if it["usage"] is not None:
        out["usage"] = {"input_tokens": it["usage"]["input_tokens"], "output_tokens": it["usage"]["output_tokens"]}
    return out


# ── files ─────────────────────────────────────────────────────────────────────────────────────────────────────────

class InputError(ValueError):
    """A file that cannot be read as warming input. ``line`` is 1-based."""

    def __init__(self, line: Optional[int], message: str):
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line


def read_items(path: str, fmt: Optional[str] = None) -> Tuple[List[dict], List[int]]:
    """Read a JSONL or CSV file: ``(items, line_numbers)``. JSONL: one object per line, blank lines skipped. CSV: a
    header with exactly the columns ``query`` and ``response`` (any order); metadata is JSONL-only."""
    fmt = fmt or ("csv" if path.lower().endswith(".csv") else "jsonl")
    if fmt not in ("jsonl", "csv"):
        raise InputError(None, f"unknown format {fmt!r}; use jsonl or csv")
    items, lines = [], []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        if fmt == "jsonl":
            for n, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise InputError(n, f"not JSON ({exc.msg})") from None
                if not isinstance(obj, dict):
                    raise InputError(n, "each line must be a JSON object")
                items.append(obj)
                lines.append(n)
        else:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                raise InputError(1, "empty file")
            cols = [h.strip() for h in header]
            if sorted(cols) != ["query", "response"]:
                raise InputError(1, f"the header must be exactly 'query,response' (got {','.join(cols)}); "
                                    f"metadata, variant and usage need JSONL")
            for row in reader:
                n = reader.line_num
                if not any(c.strip() for c in row):
                    continue
                if len(row) != 2:
                    raise InputError(n, f"expected 2 columns, got {len(row)}")
                items.append(dict(zip(cols, row)))
                lines.append(n)
    return items, lines


# ── the CLI ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sulci-warm",
        description="Fill a Sulci cache from a file of questions and answers before anyone asks. "
                    "Use the same --backend, --db-path and --embedding-model as your application: "
                    "entries warmed with another embedder or backend are never found.",
    )
    p.add_argument("file", help="JSONL ({query, response, metadata?, variant?, usage?} per line) or CSV "
                                "(header: query,response)")
    p.add_argument("--format", choices=["jsonl", "csv"], help="default: from the file's extension")
    p.add_argument("--backend", default="chroma", help="as Cache(backend=); 'sulci' for Sulci Cloud (default chroma)")
    p.add_argument("--db-path", help="as Cache(db_path=)")
    p.add_argument("--embedding-model", default="minilm", help="as Cache(embedding_model=) (default minilm)")
    p.add_argument("--tenant-id", help="the scope to warm (self-hosted)")
    p.add_argument("--user-id", help="warm one user's entries; needs --personalized")
    p.add_argument("--personalized", action="store_true", help="as Cache(personalized=True)")
    p.add_argument("--ttl-seconds", type=int, help="entry lifetime (self-hosted; default the Cache's, 86400; "
                                                  "0 = never expires)")
    p.add_argument("--api-key", help="Sulci Cloud key (default: SULCI_API_KEY)")
    p.add_argument("--batch-size", type=int, help="items per batch (default 64 self-hosted, 100 on Sulci Cloud)")
    p.add_argument("--dry-run", action="store_true", help="read and check the file; embed and store nothing")
    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    """``sulci-warm``. Exit 0: every item stored. 1: some failed (listed by line). 2: refused (nothing stored)."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    out = sys.stdout

    def refuse(msg: str) -> int:
        print(f"sulci-warm: refused: {msg}. Nothing was stored.", file=sys.stderr)
        return 2

    try:
        raw, lines = read_items(args.file, args.format)
    except OSError as exc:
        return refuse(f"cannot read {args.file} ({type(exc).__name__})")
    except InputError as exc:
        return refuse(str(exc))
    if not raw:
        return refuse(f"{args.file} holds no items")
    try:
        checked = [check_item(i, it) for i, it in enumerate(raw)]
    except (TypeError, ValueError) as exc:
        return refuse(_with_line(str(exc), lines))
    kept, dups = dedupe(checked)
    print(f"sulci-warm: {len(raw)} item(s) read from {args.file}"
          + (f"; {dups} repeat an earlier question and only the last of each is kept" if dups else ""), file=out)
    if args.dry_run:
        print(f"sulci-warm: dry run: the file is well-formed; {len(kept)} entr(y/ies) would be warmed. "
              f"Nothing was embedded or stored.", file=out)
        return 0

    kwargs: dict = {"backend": args.backend, "embedding_model": args.embedding_model,
                    "personalized": args.personalized}
    if args.db_path:
        kwargs["db_path"] = args.db_path
    if args.backend == "sulci":
        key = args.api_key or os.environ.get("SULCI_API_KEY", "").strip()
        if not key:
            return refuse("--backend sulci needs --api-key or SULCI_API_KEY")
        kwargs["api_key"] = key
    warm_kwargs: dict = {"tenant_id": args.tenant_id, "user_id": args.user_id, "batch_size": args.batch_size}

    if args.ttl_seconds is not None:
        warm_kwargs["ttl_seconds"] = args.ttl_seconds or None

    try:
        cache = _make_cache(**kwargs)
        result = cache.set_many(raw, **warm_kwargs)
    except WarmUnavailableError as exc:
        return refuse(str(exc))
    except (TypeError, ValueError) as exc:
        return refuse(_with_line(str(exc), lines))

    print(f"sulci-warm: stored {result.stored}, failed {len(result.failed)}", file=out)
    if result.failed:
        for index, reason in result.failed:
            print(f"  line {lines[index]}: not stored ({reason})", file=out)
        return 1
    return 0


def _make_cache(**kwargs):
    """The CLI's Cache (a seam the tests replace)."""
    from sulci.core import Cache
    return Cache(**kwargs)


def _with_line(message: str, lines: List[int]) -> str:
    """Turn 'set_many(): item 3: ...' into 'line 7: ...' for the CLI."""
    prefix = "set_many(): item "
    if message.startswith(prefix):
        head, _, rest = message[len(prefix):].partition(":")
        if head.isdigit() and int(head) < len(lines):
            return f"line {lines[int(head)]}:{rest}"
    return message


if __name__ == "__main__":
    sys.exit(main())
