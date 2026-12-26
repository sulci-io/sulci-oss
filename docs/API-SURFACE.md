# Sulci — the measured public API surface

**Measured:** 2026-12-26 against `sulci` **1.18.1** — `check_api_surface.py --show`, its output diffed against the
same command at `v1.18.0`: only the version banner differs, 93 lines. 1.18.1 stops `sulci-proxy` and the adapters caching
a call that searches the web, and adds `searches_the_web`, `WEB_FIELDS`, `WEB_MODELS` and `WEB_TOOLS` to
`sulci.chat_rules`, which the checker does not enumerate; no measured name, signature or default changes. A fix, hence a
patch release. The 1.18.0 measurement follows.

**Measured:** 2026-12-25 against `sulci` **1.18.0** — `check_api_surface.py --show`, its output diffed against the
same command at `v1.17.3`: only the version banner differs, 93 lines. 1.18.0 changes which answers `sulci-proxy` and the
chat adapters store (one that fails the identifier guard only on an amount or a clock time is kept for its own question),
through a private module, `sulci/_same_question.py`; no measured name, signature or default changes. Stored answers
change, hence a minor release. The 1.17.3 measurement follows.

**Measured:** 2026-12-25 against `sulci` **1.17.3** — `check_api_surface.py --show`, its output diffed against the
same command at `v1.17.2`: only the version banner differs, 93 lines. 1.17.3 fixes what the identifier guard lets through
(clock times and business days are quantities) and adds `CLOCK` and `CLOCK_UNITS` to `sulci.chat_rules`, which the checker
does not enumerate; no measured name, signature or default changes. A fix, hence a patch release. The 1.17.2 measurement
follows.

**Measured:** 2026-12-25 against `sulci` **1.17.2** — `check_api_surface.py --show`, its output diffed against the
same command at `v1.17.1`: only the version banner differs, 93 lines. 1.17.2 fixes what the identifier guard lets through
(`sulci.chat_rules.answer_allowed` also compares quantities) and adds `quantities`, `QUANTITY`, `UNITS` and `SMALL_NUMBERS`
to that module, which the checker does not enumerate; no measured name, signature or default changes. A fix, hence a patch
release. The 1.17.1 measurement follows.

**Measured:** 2026-12-24 against `sulci` **1.17.1** — `check_api_surface.py --show`, its output diffed against the
same command at `v1.17.0`: only the version banner differs, 93 lines. 1.17.1 fixes when `sulci-proxy` stores a streamed
answer; no measured name, signature or default changes. A fix, hence a patch release. The 1.17.0 measurement follows.

**Measured:** 2026-12-24 against `sulci` **1.17.0** — `check_api_surface.py --show`, its output diffed against the
same command at oss-0107's tree `0edad7e8` (1.16.0 with oss-0107; each tree read by AST from its own source): only the
version banner differs, 93 lines. 1.17.0 changes what `sulci-proxy` does with a streamed request the cache can answer
(answered as a stream; it went to the model before) and adds `openai_stream`, `anthropic_stream` and `pieces` to
`sulci.proxy.streams`, which the checker does not enumerate; no measured name, signature or default changes. A new
feature, hence a minor release. The 1.16.0 measurement follows.

**Measured:** 2026-12-19 against `sulci` **1.16.0** — `check_api_surface.py --show`, its output diffed against the
same command at oss main `799a487` (1.15.0 with oss-0104 and oss-0105; each tree read by AST from its own source):
only the version banner differs, 93 lines. 1.16.0 changes what `sulci-proxy` does with a streamed request (looked up,
forwarded as it arrives, and stored when it ends cleanly; new module `sulci.proxy.streams`) and the reasons it gives;
no measured name, signature or default changes. A change in which answers are stored, hence a minor release. The
1.15.0 measurement follows.

**Measured:** 2026-12-17 against `sulci` **1.15.0** — `check_api_surface.py --show`, its output diffed against the
same command at oss-0102's tree `bcddb173` (1.14.0 with oss-0099 to oss-0102; each tree read by AST from its own
source): only the version banner differs, 93 lines. 1.15.0 changes what the identifier guard reads (`2FA` is a term,
`sulci.chat_rules.PRODUCT_NAMES`) and the text of one ImportError; no name, signature or default changes. A change in
which answers are stored, hence a minor release, as for 1.12.0. The 1.14.0 measurement follows.

**Measured:** 2026-12-15 against `sulci` **1.14.0** — `check_api_surface.py --show`, its output diffed against the
same command at oss main `a4453a7` (1.13.0 with oss-0095 and oss-0096; each tree read by AST from its own source):
only the version banner differs, 93 lines. 1.14.0 adds `sulci-proxy --openai-base-url` (env `SULCI_OPENAI_BASE_URL`),
the `openai_base_url` keyword of `sulci.proxy.build_app`, and `--log-polls` (env `SULCI_PROXY_LOG_POLLS`) with the
access-log filter in `sulci.proxy.access_log`, none of which the checker enumerates. A new feature in a public surface,
hence a minor release. The 1.13.0 measurement follows.

**Measured:** 2026-12-15 against `sulci` **1.13.0** — `check_api_surface.py --show`, its output diffed against the
same command at oss main `1504836` (1.12.0 with oss-0091, oss-0093 and oss-0094; each tree read by AST from its own
source): only the version banner differs, 93 lines. 1.13.0 (oss-0092) adds `GET /calls` to `sulci-proxy`, the
`calls=200` keyword of `sulci.proxy.build_app`, the `--calls` flag and `"calls"` in the proxy's `/stats`, none of which
the checker enumerates. A new feature in a public surface, hence a minor release. The 1.12.0 measurement follows.

**Measured:** 2026-12-13 against `sulci` **1.12.0** — `check_api_surface.py --show`, its output diffed against the
same command at `ddfcd06` (1.11.0 with oss-0089; each tree read by AST from its own source): only the version banner
differs, 93 lines. 1.12.0 (oss-0090) stores only answers the model finished normally, in `sulci-proxy`, `Cache.set` /
`cached_call` (when the response says how it ended), the `sulci.llm` helpers and the LiteLLM, LangChain and LlamaIndex
adapters. It adds `sulci.with_usage(text, usage, *, finish=None)` (a module-level function, outside what the checker
reads), the `"stored"` key in `cached_call`'s miss result, and `finish_of` / `finish_blocks` / `normal_finish` in
`sulci.chat_rules`, none of which this surface enumerates. A behaviour change in a public surface, hence a minor
release. The 1.11.0 measurement follows.

**Measured:** 2026-12-13 against `sulci` **1.11.0** — `check_api_surface.py --show`, its output diffed against the
same command at `338c9f3` (1.10.0; each tree importing its own source): only the version banner differs. 1.11.0
(oss-0088) changes what the LiteLLM adapter and the LangChain adapter (chat models) cache and adds the LiteLLM metadata
keys `sulci_user_id` and `sulci_model`, none of which this surface enumerates. A behaviour change in a public surface,
hence a minor release. The 1.10.0 measurement follows.

**Measured:** 2026-12-13 against `sulci` **1.10.0** — `check_api_surface.py --show`, its output diffed against the
same command at `0bf927d` (1.9.0 with oss-0085; each tree importing its own source): only the version banner differs,
93 lines. 1.10.0 (oss-0086) changes what `sulci-proxy` and the LlamaIndex adapter's `chat` cache, adds the module
`sulci.chat_rules` and the proxy's `x-sulci-user-id` header, none of which this surface enumerates. A behaviour change
in a public surface, hence a minor release. The 1.9.0 measurement follows.

**Measured:** 2026-12-10 against `sulci` **1.9.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.8.0` (`0bf7a96`; each tree importing its own source): only the version banner differs,
93 lines. 1.9.0's addition is the `SULCI_MACHINE_ID` environment variable (oss-0084), which this surface does not
enumerate; additive, hence a minor release. The 1.8.0 measurement follows.

**Measured:** 2026-12-04 against `sulci` **1.8.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.8.0rc1` (each tree importing its own source): only the version banner differs, 93 lines.
The 1.8.0rc1 measurement follows.

**Measured:** 2026-12-04 against `sulci` **1.8.0rc1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.7.0` (`baea28e`; each tree importing its own source): besides the version banner, the
differing lines are the new `set_many` on `Cache` and `aset_many` and the `set_many` passthrough on `AsyncCache`
(oss-0079, cache warming: the 📌 rows below), 93 lines against 90. New module `sulci.warm` and console script
`sulci-warm`, which this surface does not enumerate. Additive, hence a minor release; `QdrantBackend.store` now
replaces an entry stored again under the same question and scope (`docs/protocols.md`). The 1.7.0 measurement follows.

**Measured:** 2026-12-03 against `sulci` **1.7.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.6.0` (`7d85e6d`; each tree importing its own source): only the version banner differs,
90 lines. 1.7.0's addition is the `SULCI_TELEMETRY` environment variable (oss-0077), which this surface does not
enumerate; additive, hence a minor release. The 1.6.0 measurement follows.

**Measured:** 2026-11-22 against `sulci` **1.6.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.6.0rc1` (`63d39a1`; each tree importing its own source): only the version banner differs,
90 lines. The 1.6.0rc1 measurement follows.

**Measured:** 2026-11-22 against `sulci` **1.6.0rc1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.5.0` (`4723d47`; each tree importing its own source): only the version banner differs, 90
lines. 1.6.0's additions are module-level names in `sulci.observe` (`EXACT_REPEAT`, `REPEAT_CAP`, `is_exact_repeat()`;
oss-0073), which this surface does not enumerate; additive, hence a minor release. The 1.5.0 measurement follows.

**Measured:** 2026-11-17 against `sulci` **1.5.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.5.0rc1` (`19383a4`; each tree importing its own source): only the version banner differs,
90 lines. The 1.5.0rc1 measurement follows.

**Measured:** 2026-11-17 against `sulci` **1.5.0rc1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.4.0` (`b8d2648`; each tree importing its own source): besides the version banner, the
only differing lines are `Cache.__init__`'s two new defaults, `observe` (`False`) and `observe_path` (`None`); 90
lines against 88. No public method was added (oss-0070). The 1.4.0 measurement follows.

**Measured:** 2026-11-09 against `sulci` **1.4.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.4.0rc1` (`95fa2de`; each tree importing its own source): only the version banner differs,
88 lines. The 1.4.0rc1 measurement follows.

**Measured:** 2026-11-08 against `sulci` **1.4.0rc1** — `check_api_surface.py --show`, its output diffed against the
same command at 1.3.2 (`3b32b48`, tagged `v1.3.2`; each tree importing its own source): besides the version banner,
the differing lines are `variant`, `accept` and `record_hit` on `Cache.get`, `AsyncCache.aget` and the
`AsyncCache.get` passthrough, and `variant` on `Cache.set`, `AsyncCache.aset` and the `AsyncCache.set` passthrough
(oss-0064, oss-0065: the 📌 rows below). 88 lines. The 1.3.2 measurement follows.

**Measured:** 2026-11-06 against `sulci` **1.3.2** — `check_api_surface.py --show`, its output diffed against the
same command at 1.3.1 (`51163df`, tagged `v1.3.1`; each tree importing its own source): identical, 88 lines. 1.3.2
changes message text and documentation only (oss-0060, oss-0061). The 1.3.1 measurement follows.

**Measured:** 2026-11-04 against `sulci` **1.3.1** — `check_api_surface.py --show`, its output diffed against the
same command at 1.3.0 (`9af171f`, tagged `v1.3.0`; each tree importing its own source): identical. 1.3.1 changes
documentation only (oss-0057). The 1.3.0 measurement follows.

**Measured:** 2026-11-03 against `sulci` **1.3.0** — `check_api_surface.py --show`, its output diffed against the
same command at 1.2.0 (`ef8a139`, tagged `v1.2.0`; each tree importing its own source): identical, 88 lines. 1.3.0's
additions are module functions (`sulci.llm`, `sulci._usage.accepts_usage`) and integration behaviour (the proxy's and
LiteLLM's token counts; oss-0053), which this surface does not enumerate. The 1.2.0 measurement follows.

**Measured:** 2026-11-01 against `sulci` **1.2.0** — `check_api_surface.py --show`, its output diffed against the
same command at 1.1.1 (`5e17a75`, the oss-0050 commit tagged `v1.1.1`; each tree importing its own source): identical,
88 lines. 1.2.0's additions are options of the integrations (`x-sulci-standalone` on `sulci-proxy`, LiteLLM's
`sulci_standalone` metadata, LlamaIndex `standalone=`, MCP `cache_store(standalone=)`; oss-0051), which this surface
does not enumerate. The 1.1.1 measurement follows.

**Measured:** 2026-10-31 against `sulci` **1.1.1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.1.0` (each tree importing its own source): identical, 88 lines. 1.1.1 changes behaviour on
self-hosted backends (oss-0049: a follow-up is recorded, not stored; `get` records a hit's turn), not a signature. The
1.1.0 measurement follows.

**Measured:** 2026-10-30 against `sulci` **1.1.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.0.1`: besides the version banner, the differing lines are `usage` on `Cache.set`,
`AsyncCache.aset` and the `AsyncCache.set` passthrough (oss-0044, the 📌 oss-0044 block and rows below). Additive
only, hence a minor release. `sulci.with_usage` is a module-level function, outside what the checker reads. The
1.0.1 measurement follows.

**Measured:** 2026-10-21 against `sulci` **1.0.1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.0.0`: only the version banner differs (1.0.1 changes behaviour on the managed backend,
not a signature). The 1.0.0 measurement follows.

📌 2026-10-26 (oss-0044, unreleased): `usage` on `Cache.set`, `AsyncCache.aset` and the `AsyncCache.set` passthrough
— the token counts of the LLM call that produced the response — and `sulci.with_usage(text, usage)`, a module-level
function (`cached_call`'s `llm_fn` may return it; this document's checker reads classes only) — the 📌 oss-0044
rows below — measured with `check_api_surface.py --show` on the oss-0044 tree. `pyproject.toml` reads 1.0.1 until
the release that carries it, so the version above stays.

**Measured:** 2026-10-20 against `sulci` **1.0.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v1.0.0rc1`: only the version banner differs. This is the surface Semantic Versioning
protects through 1.x. The 1.0.0rc1 measurement follows.

**Measured:** 2026-10-20 against `sulci` **1.0.0rc1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v0.10.2`: only the version banner differs. From 1.0.0 this surface is the one Semantic
Versioning protects. The 0.10.2 measurement follows.

**Measured:** 2026-10-19 against `sulci` **0.10.2** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v0.10.2rc1`: only the version banner differs. The 0.10.2rc1 measurement follows.

**Measured:** 2026-10-19 against `sulci` **0.10.2rc1** — `check_api_surface.py --show`, its output diffed against
the same command at the tag `v0.10.1`: besides the version banner, the differing lines are `Cache.__init__`'s
`context_window` default, `0` → `None`; `standalone` on `Cache.set`, `Cache.cached_call`, `AsyncCache.aset`,
`AsyncCache.acached_call` and the `AsyncCache.set` / `cached_call` passthroughs; and `context_threshold` on
`Cache.get`, `Cache.cached_call`, `AsyncCache.aget`, `AsyncCache.acached_call` and the `AsyncCache.get` /
`cached_call` passthroughs (oss-0037, the 📌 0.10.2 block and rows below). The 0.10.1 measurement follows.

📌 2026-10-19 (oss-0037, unreleased 0.10.2): `Cache.__init__`'s `context_window` default, `0` → `None`;
`standalone` on `Cache.set`, `Cache.cached_call`, `AsyncCache.aset`, `AsyncCache.acached_call` and the
`AsyncCache.set` / `cached_call` passthroughs; and a per-call `context_threshold` on `Cache.get`, `Cache.cached_call`,
`AsyncCache.aget`, `AsyncCache.acached_call` and the `get` / `cached_call` passthroughs — the 📌 0.10.2 block and
rows below — measured with
`check_api_surface.py --show` on the oss-0037 tree. `pyproject.toml` reads 0.10.1 until the 0.10.2 version bump,
so the version above stays.

**Measured:** 2026-10-17 against `sulci` **0.10.1** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v0.10.1rc1`: only the version banner differs. The 0.10.1rc1 measurement follows.

**Measured:** 2026-10-17 against `sulci` **0.10.1rc1** — `check_api_surface.py --show`, its output diffed against
the same command at the tag `v0.10.0`: besides the version banner, the only differing line is `Cache.__init__`'s
`threshold` default, `0.85` → `None` (oss-0032, the 📌 above the constructor block). The 0.10.0 measurement follows.

**Measured:** 2026-10-16 against `sulci` **0.10.0** — `check_api_surface.py --show`, its output diffed against the
same command at the tag `v0.10.0rc1`: only the version banner differs. The 0.10.0rc1 measurement follows.

**Measured:** 2026-10-16 against `sulci` **0.10.0rc1** — `check_api_surface.py --show`, its output diffed against
the same command at the tag `v0.9.3`: besides the version banner, the only differing lines are `Cache.delete_user`,
`AsyncCache.adelete_user` and `AsyncCache.delete_user` (each `*, tenant_id`), the 📌 0.10.0 rows below that oss-0016
recorded. The 0.9.3 measurement follows.

**Measured:** 2026-10-10 against `sulci` **0.9.3** — `check_api_surface.py --show`; the 0.9.3 additions are the
📌 rows and notes below (context methods' `tenant_id` / `user_id`). The 0.9.2 measurement follows.

📌 2026-10-14 (oss-0016, unreleased 0.10.0): `Cache.delete_user`, `AsyncCache.adelete_user` and the
`AsyncCache.delete_user` passthrough — the 📌 0.10.0 rows below — measured with `check_api_surface.py --show` on the
oss-0016 tree. `pyproject.toml` reads 0.9.3 until the 0.10.0 version bump, so the version above stays.

**Measured:** 2026-10-01 against `sulci` **0.9.2**

📌 **Re-verified, not re-measured.** The surface was measured 2026-07-24 at
version 0.9.0. On 2026-08-30 `check_api_surface.py --show` was run against both
0.9.0 and 0.9.1, and on 2026-10-01 against 0.9.1 (a clean `HEAD` worktree) and
0.9.2, and the outputs diffed: **each time the only differing line is the
version banner itself.** No method set, keyword-only parameter or
`Cache.__init__` default changed. Re-dating this header without that diff would have been a
restatement, which is the habit this file exists to end.
**Method:** AST parse of `sulci/core.py`, `sulci/async_cache.py`,
`sulci/integrations/langchain.py` and `sulci/integrations/llamaindex.py`. Not
memory, not the README.

*Adapter sections (`SulciCache`, `SulciCacheLLM`) added and measured
2026-08-10. Until that date `SOURCES` was `core.py` and `async_cache.py` only,
so the two classes an integration user actually imports had no drift guard —
and neither did the method **sets**, which this file's own checker had claimed
to verify since it was written.*

---

## Why this file exists

Six documents in three repos have carried a wrong description of this API at
some point, and the wrongness survived for months each time. The specific
failures were: four constructor defaults stated wrongly (two of them
behavioural), a `metadata` kwarg attributed to a method that has never had it,
and a method attributed to `Cache` that has never been on `Cache` — that last one
reached a published privacy policy and a GDPR claim.

The defect is always the same shape: **a document restating a fact it does not
own, correct when written, with no mechanism to notice when the code moved.**

The cheap structural defence is to record the command that measures the claim, so
a reader can re-run it in ten seconds instead of trusting a sentence. That is
what this file is. **When you restate anything here in another document, link
here instead — or if you must restate it, paste the command alongside.**

---

## Check this file

    python3 scripts/check_api_surface.py          # exit 1 on drift
    python3 scripts/check_api_surface.py --show   # the measured surface

Runs in CI on every PR, inside the `changes` job -- so it runs on docs-only PRs
too, where the test matrix is skipped and nothing else would read this file.

It checks the public method set, every keyword-only parameter, every
`Cache.__init__` default, and the version in the header above. It does not
check prose: a checker that fires on wording gets deleted within a week.

If the check disagrees with anything below, **the output wins** -- update this
file and date it, then grep the estate for whatever else restated the old value.

---

## `Cache.__init__` — the real defaults

Parameter order below is the real declaration order.

📌 **1.5.0 (oss-0070): `observe` and `observe_path`, appended.** `observe=True` serves nothing from
the cache and records what it would have served in a local SQLite file (`observe_path`, default
`./sulci_observe.db`), read with `python -m sulci.observe`; `TypeError` on `backend="sulci"`, `ValueError` for an
`observe_path` without `observe=True`. `stats()` then carries an `"observe"` block. No method is added; see
`docs/observe.md`. The block directly below is the current declaration.

📌 **0.10.2 (oss-0037): `context_window` defaults to `None`**, which reads as `0` — a local backend is
unchanged. On the managed backend a window you set is sent with every lookup; `None` sends none, so the tenant's
dashboard setting applies. The block directly below is now the current declaration; the two after it are 0.10.1's
and 0.10.0's, kept as written.

```python
from sulci import Cache

cache = Cache(
    backend         = "chroma",    # chroma|sqlite|faiss|qdrant|redis|milvus|sulci
    threshold       = None,        # 0.10.1: 0.85 locally; on "sulci", the tenant's setting (else 0.85)
    embedding_model = "minilm",    # minilm|mpnet|bge|openai
    ttl_seconds     = 86400,       # 24h — entries DO expire by default; on "sulci" sent, not honoured (24 h)
    personalized    = False,
    db_path         = "./sulci_db",
    context_window  = None,        # 0.10.2: reads as 0; on "sulci", the tenant's setting (else 2)
    query_weight    = 0.7,
    context_decay   = 0.5,
    session_ttl     = 3600,        # built-in session store only; on "sulci" sessions end 1 h after the last turn
    telemetry       = True,
    api_key         = None,        # also SULCI_API_KEY
    gateway_url     = "",          # empty; resolved downstream, not defaulted here
    session_store   = None,
    event_sink      = None,
    cost_per_call   = 0.005,
    context_threshold = None,   # blended lookups only; None = use `threshold` locally; on "sulci": the call's threshold, else tenant setting, else 0.80
    observe         = False,       # 1.5.0: serve nothing, record what would be served (self-hosted only)
    observe_path    = None,        # the observe file; None = ./sulci_observe.db; only with observe=True
)
```

📌 **0.10.1 (oss-0032): `threshold` defaults to `None`.** A local backend then applies `DEFAULT_THRESHOLD` (0.85);
the managed backend sends no threshold, so the tenant's dashboard setting applies. The first block below is the
current declaration; the second is 0.10.0's, kept as it was written.

```python
from sulci import Cache

cache = Cache(
    backend         = "chroma",    # chroma|sqlite|faiss|qdrant|redis|milvus|sulci
    threshold       = None,        # 0.10.1: 0.85 locally; on "sulci", the tenant's setting
    embedding_model = "minilm",    # minilm|mpnet|bge|openai
    ttl_seconds     = 86400,       # 24h — entries DO expire by default
    personalized    = False,
    db_path         = "./sulci_db",
    context_window  = 0,           # 0 = stateless
    query_weight    = 0.7,
    context_decay   = 0.5,
    session_ttl     = 3600,
    telemetry       = True,
    api_key         = None,        # also SULCI_API_KEY
    gateway_url     = "",          # empty; resolved downstream, not defaulted here
    session_store   = None,
    event_sink      = None,
    cost_per_call   = 0.005,
    context_threshold = None,   # blended lookups only; None = use `threshold`
)
```

0.10.0's declaration:

```python
from sulci import Cache

cache = Cache(
    backend         = "chroma",    # chroma|sqlite|faiss|qdrant|redis|milvus|sulci
    threshold       = 0.85,
    embedding_model = "minilm",    # minilm|mpnet|bge|openai
    ttl_seconds     = 86400,       # 24h — entries DO expire by default
    personalized    = False,
    db_path         = "./sulci_db",
    context_window  = 0,           # 0 = stateless
    query_weight    = 0.7,
    context_decay   = 0.5,
    session_ttl     = 3600,
    telemetry       = True,
    api_key         = None,        # also SULCI_API_KEY
    gateway_url     = "",          # empty; resolved downstream, not defaulted here
    session_store   = None,
    event_sink      = None,
    cost_per_call   = 0.005,
    context_threshold = None,   # blended lookups only; None = use `threshold`
)
```

`backend` and `embedding_model` accept either a string **or** a pre-constructed
instance (the v0.4.0 protocols).

### The four that were documented wrongly, and are easy to get wrong again

| Kwarg | Commonly stated as | Actually | Why it matters |
|---|---|---|---|
| `backend` | `"sqlite"` | **`"chroma"`** | A reader following the docs installs the wrong extra |
| `ttl_seconds` | `None` | **`86400`** | **Behavioural.** Entries expire after 24h by default; "never expires" is wrong |
| `db_path` | `"./sulci"` | **`"./sulci_db"`** | Points at a directory that will not exist |
| `gateway_url` | `"https://api.sulci.io"` | **`""`** | The URL is resolved downstream (see below), not defaulted here |

`sulci-web`'s `src/pages/two/docs/Configuration2.jsx:8-27` has carried the correct
values — with the measurement and a "do not fix `ttl_seconds` back to `None`"
warning — since months before the README was corrected in PR #114. That file is
the model to copy.

### Gateway URL resolution (v0.7.4)

Three tiers, first match wins:

1. explicit `gateway_url=` kwarg
2. `SULCI_GATEWAY` environment variable
3. `https://api.sulci.io`

The env var is read **at instance construction**, not at import. Empty or
whitespace values fall through to the next tier.

---

## `Cache` — exactly eight public methods

There are eight. Not nine.
📌 0.10.0: nine — `delete_user` (the last row) is the ninth.
📌 oss-0079 (unreleased): ten — `set_many`, cache warming (below).

| Method | Keyword-only kwargs | Returns |
|---|---|---|
| `get(query, *, …)` | `threshold`, `tenant_id`, `user_id`, `session_id`, `plan` | `(response \| None, similarity, context_depth)` |
| `set(query, response, *, …)` | `tenant_id`, `user_id`, `session_id`, `metadata`, `plan` | `None` |
| `cached_call(query, llm_fn, *, …)` | `threshold`, `tenant_id`, `user_id`, `session_id`, `cost_per_call`, `plan` | `{response, source, similarity, latency_ms, cache_hit, context_depth}` |
| `get_context(session_id)` | — | `ContextWindow` |
| `clear_context(session_id)` | — | `None` |
| `context_summary(session_id=None)` | — | `dict` |
| `get_context(session_id, *, …)` — 📌 0.9.3 | `tenant_id`, `user_id` | `ContextWindow` |
| `clear_context(session_id, *, …)` — 📌 0.9.3 | `tenant_id`, `user_id` | `None` |
| `context_summary(session_id=None, *, …)` — 📌 0.9.3 | `tenant_id`, `user_id` | `dict` |
| `stats()` | — | `dict` |
| `clear()` | — | `None` |
| `delete_user(user_id, *, …)` — 📌 0.10.0 | `tenant_id` | `{"entries": N, "sessions": M}` |
| `get(query, *, …)` — 📌 0.10.2 | `threshold`, `tenant_id`, `user_id`, `session_id`, `plan`, `context_threshold` | `(response \| None, similarity, context_depth)` |
| `set(query, response, *, …)` — 📌 0.10.2 | `tenant_id`, `user_id`, `session_id`, `metadata`, `plan`, `standalone` | `None` |
| `cached_call(query, llm_fn, *, …)` — 📌 0.10.2 | `threshold`, `tenant_id`, `user_id`, `session_id`, `cost_per_call`, `plan`, `standalone`, `context_threshold` | `{response, source, similarity, latency_ms, cache_hit, context_depth}` |
| `set(query, response, *, …)` — 📌 oss-0044 | `tenant_id`, `user_id`, `session_id`, `metadata`, `plan`, `standalone`, `usage` | `None` |
| `get(query, *, …)` — 📌 oss-0064 (unreleased) | `threshold`, `tenant_id`, `user_id`, `session_id`, `plan`, `context_threshold`, `variant`, `accept` | `(response \| None, similarity, context_depth)` |
| `set(query, response, *, …)` — 📌 oss-0064 (unreleased) | `tenant_id`, `user_id`, `session_id`, `metadata`, `plan`, `standalone`, `usage`, `variant` | `None` |
| `get(query, *, …)` — 📌 oss-0065 (unreleased) | `threshold`, `tenant_id`, `user_id`, `session_id`, `plan`, `context_threshold`, `variant`, `accept`, `record_hit` | `(response \| None, similarity, context_depth)` |
| `set_many(items, *, …)` — 📌 oss-0079 (unreleased) | `tenant_id`, `user_id`, `ttl_seconds`, `plan`, `batch_size` | `sulci.warm.WarmResult` |

Everything after `query` on `get` / `set` / `cached_call` is **keyword-only**.
`SyncCache` is an alias for `Cache`. `tenant_id` is a hard partition boundary
(v0.4.0).

📌 0.9.3: every backend enforces it — and `user_id` when `personalized=True` — on every lookup; `None` is the
shared scope and nothing else (before, only Qdrant and the managed backend filtered on `tenant_id`).

❌ **Corrected in 1.0.1:** the managed backend never filtered on `tenant_id` — it never sent one; the Sulci account behind the API key is its
partition (every key on one account shares one cache). Since 1.0.1 `get`, `set` and `cached_call` raise `TypeError` for a `tenant_id` there (as `delete_user`
did since 0.10.0), instead of sharing one cache across tenants. `docs/multi_tenancy_and_isolation.md` has the
integrations' behaviour.

📌 0.9.3: the same holds for conversation history: a `session_id` is scoped by `tenant_id` and, when
`personalized=True`, `user_id`. `get_context`, `clear_context` and `context_summary` gained keyword-only
`tenant_id` and `user_id` (the table above shows them without), and `clear()` removes every session from any
session store. `context_summary()` with a `tenant_id` or `user_id` but no `session_id` raises `TypeError`.

📌 0.10.0: with an injected `session_store`, a failed write raises `sulci.sessions.SulciSessionError` — from
`set` (the entry **was** stored; only the conversation turn is missing) and from `clear_context` (the history
was **not** cleared). A failed read logs a WARNING on the `sulci` logger and continues without history (`get`,
`get_context`, `context_summary`). `cached_call` never raises it: it logs a WARNING and returns the response.
`clear()` raises it too when the store fails after the entries are cleared (0.9.3 let the store's own exception
through). `AsyncCache` behaves the same. Only a user turn with an embedding reaches an injected store; assistant
and text-only turns stay in the window. Through 0.9.3 every one of these failures except `clear()`'s was silent.

📌 0.9.3: `get` and `set` raise `ValueError` for a `tenant_id`, or a `user_id` when `personalized=True`,
that is `"global"` or falsy but not `None` (`""`, `0`, ...) — all of them named the shared scope. Pass
`None` for no tenant or user.

### `metadata` is on `set` only

`metadata` exists on `set` and `aset`. **It is not on `cached_call`** and never
has been, despite having been documented there. It is also not on `get`.

📌 0.9.3: `metadata` may not use the names of the entry's own fields — `key`, `query`, `response`,
`tenant_id`, `user_id`, `expires`, `created` (`sulci._metadata.RESERVED_METADATA_KEYS`). They are dropped,
with one WARNING naming them, and the entry keeps its own values; every other key is stored as before.
📌 Superseded before release: such a `metadata` raises `ValueError` naming the keys (the gateway answers
`422`), and one that is not a mapping raises `TypeError` — on every backend, before anything is stored.

### `usage` — the token counts behind a cached answer (📌 oss-0044)

`usage` is on `set` and `aset` (and the `set` passthrough). It is **not on `cached_call`**: the counts exist only
after the LLM call, so `cached_call` reads them from what `llm_fn` returns — `sulci.with_usage(text, usage)`, a `str`
that carries them. An `llm_fn` that returns a plain `str` records nothing, as before. `usage` is the provider's usage
object or a mapping — Anthropic (`input_tokens`, plus `cache_creation_input_tokens` and `cache_read_input_tokens`,
which Anthropic reports apart from it), OpenAI (`prompt_tokens`, `completion_tokens`) or Gemini
(`prompt_token_count`, `candidates_token_count` plus `thoughts_token_count`); counts are non-negative ints up to 10,000,000 (`sulci._usage`).
On `set`, one that cannot be read raises `TypeError` / `ValueError` before anything is sent; `with_usage` warns
instead (it runs after the call has been paid for). Only the managed backend records the counts — sulci-platform
0325's Tokens Saved; self-hosted backends accept them and store nothing for them.

```python
import anthropic, sulci

client = anthropic.Anthropic()
cache = sulci.Cache(backend="sulci", api_key="sk-sulci-...")

def ask(q):
    msg = client.messages.create(model="claude-sonnet-4-6", max_tokens=350,
                                 messages=[{"role": "user", "content": q}])
    return sulci.with_usage(msg.content[0].text, msg.usage)

cache.cached_call("How do I reset my password?", ask)
```

### `variant` and `accept` (📌 oss-0064, unreleased)

- **`variant`** (`get`, `set`): an entry stored with `variant="…"` is returned only to a lookup with the same
  variant, and a lookup without one never returns it. It is a condition in the backend's own search (Qdrant:
  `sulci_variant` must match, or must be empty), so the hit/miss event and the answer are one decision. It is for a
  caller whose answer depends on more than the query text: the managed gateway's hosted chat endpoint passes a
  fingerprint of the system prompt, model and parameters. `TypeError` on a backend that does not declare
  `SUPPORTS_VARIANT` (only `QdrantBackend` does) and on the managed backend. It is a non-empty string of at most 256
  characters. `sulci_variant` is now a reserved metadata key.
- **`accept`** (`get`): `callable(response, similarity) -> bool`, run on a candidate hit before the turn is
  recorded, the counters move or the event is emitted. Anything but `True` (an exception included, logged by type
  only) turns the hit away: `get` returns `(None, similarity, depth)`, counts a miss, and emits a `"miss"` event
  with `metadata={"refused": True}`. It must return exactly `True` (a `numpy.bool_` is a refusal), and an async
  callable is refused (`TypeError`). `TypeError` on the managed backend, whose gateway emits the event.
- A `QdrantBackend` **subclass** that overrides `store`, `search` or `search_match` must declare
  `SUPPORTS_VARIANT = True` in its own body before `variant=` is accepted: an inherited flag is not trusted,
  because an overriding copy of the lookup does not carry the variant condition.

### `record_hit` (📌 oss-0065, unreleased)

- **`record_hit`** (`get`; `AsyncCache.aget` and `get`): default `True` — a hit in a session is recorded as that
  conversation's newest turn (since 1.1.1, oss-0049). `False` records no turn for the hit; the hit is still returned,
  counted and emitted. For a caller that records turns itself — the managed gateway keeps more history than one
  lookup's window, and the session adapter trims to the looking-up `Cache`'s `context_window` when it appends — or
  that must not add one (the MCP `cache_lookup` tool). The hit only: `set(..., session_id=)` still records, so such a
  caller gives `set` no session. With the built-in session store a lookup in a session still opens or refreshes its
  window. A bool only (`TypeError` otherwise); `False` is a `TypeError` on the managed backend, whose gateway records
  the turn itself.

### `set_many` — cache warming (📌 oss-0079, unreleased)

`set_many(items, *, tenant_id=None, user_id=None, ttl_seconds=<the Cache's>, plan=None, batch_size=None)` stores many
question-answer pairs at once and returns a `sulci.warm.WarmResult` (`stored`, `failed` as `(index, reason)`,
`duplicates`, `ok`). `items` is an iterable of mappings `{query, response, metadata?, variant?, usage?}`.

- **All checks first.** Every item is checked with `set`'s rules, and one bad item raises `TypeError` / `ValueError`
  naming its index before anything is embedded, stored or sent. A store that fails afterwards is reported in `failed`.
- **Standalone, one scope.** No `session_id`. `user_id` only with `personalized=True` — otherwise `ValueError` (`set`
  drops it silently there). `tenant_id` is `TypeError` on the managed backend, as on `set`.
- **Re-warming replaces.** The same question (and variant) in the same scope replaces its entry on SQLite, Redis,
  Chroma and, since oss-0079, Qdrant (deterministic point ids: every `store` replaces). FAISS and Milvus add a second
  entry.
  The same question twice in one call keeps the last (`duplicates`).
- **`ttl_seconds`**: default the Cache's own; `None` never expires; self-hosted only (`TypeError` on the managed
  backend, where entries live for the deployment's TTL).
- **`batch_size`**: items per batch — `embed_batch` call and store (self-hosted, default 64), or request (managed,
  default and at most 100).
- **Backends** whose class declares `SUPPORTS_STORE_MANY = True` (Qdrant, SQLite) get one `store_many` call per batch;
  `store_many` is optional and not in the `Backend` protocol (`docs/protocols.md`).
- **Managed backend:** `POST /v1/cache/warm`, reporting per item; a gateway without the route raises
  `sulci.warm.WarmUnavailableError` and nothing is stored. Unlike `set`, not fire-and-forget.
- `AsyncCache.aset_many` / `set_many` (passthrough) take the same keywords. CLI: `sulci-warm FILE` /
  `python -m sulci.warm` (JSONL or CSV).

### `delete_user` — a `Cache` method since 0.10.0

```python
from sulci import Cache

cache = Cache(backend="sqlite", db_path="./sulci_erasure_demo", personalized=True)
cache.set("What is my plan?", "You are on Pro.", tenant_id="t1", user_id="u-42")
print(cache.delete_user("u-42", tenant_id="t1"))   # {'entries': 1, 'sessions': 0}
```

What it does, and what it refuses, is listed under *Decided 2026-10-14* at the end of this section. Through 0.9.3
it was not a `Cache` method; the record of that, kept because it caused real damage, follows.

#### The record: before 0.10.0 `delete_user` was not a `Cache` method

At 0.9.3, `cache.delete_user(user_id)` raised `AttributeError`; so did `cache.backend.delete_user(user_id)`
(`.backend` is the *string*); only `cache._backend.delete_user(user_id)` worked, on the cloud backend alone, through
a private attribute.

- `delete_user` is defined in exactly one place: `sulci/backends/cloud.py:233`.
  📌 0.9.3: `delete_user(user_id, *, raise_on_error=False)` and `clear(*, raise_on_error=False)` (the line
  number above has moved). The id is percent-encoded, `/` and `.` included. Both return the gateway's answer
  on success; on failure they log a WARNING and return `None`, or raise `SulciErasureError` with
  `raise_on_error=True`.
  📌 Superseded before release: `delete_user(user_id) -> dict` and `clear() -> dict`, no flag. Any
  erasure the gateway does not confirm raises `SulciErasureError` (nothing is logged), and so does
  `Cache.clear()` on the managed backend, before it resets stats or sessions.
- `class Cache:` (`core.py:140`) has no base class and inherits nothing.
- There is no `__getattr__` or delegation anywhere in `core.py`.
- It is not re-exported from `sulci/__init__.py`.
- `self.backend` (`core.py:218`) is the **string**; the instance is
  `self._backend` (`core.py:235`), private.

**It is also a capability gap, not just a naming one.** `delete_user` exists on
one of seven backends and is **not in the `Backend` protocol** — `protocol.py`
declares `clear`, not `delete_user`. So even a naive `Cache.delete_user()` proxy
would `AttributeError` on the six local backends, while `personalized=True` is
documented as partitioning per `user_id`. Any fix needs either a `hasattr` guard
or a protocol addition, and that is a design decision, not a one-line patch.

**Why it survived so long:** `cache.clear()` *does* work — `core.py:960` proxies
to `self._backend.clear()` — and the two are documented as a pair. Testing the
pair by checking `clear()` shows green. `delete_user` never got the proxy.

**Recorded for the irony:** CHANGELOG `[0.6.2]` is titled *"GDPR-adjacent fix:
`cache.clear()` and `cache.delete_user()` now actually delete"* and calls the old
behaviour *"a success-shaped no-op for a GDPR-relevant operation."* That fix made
the backend method really delete. Nobody noticed the documented call site was
never reachable. The no-op became an exception.

**Correct as written at 0.9.3:** the README then attributed the method to
`SulciCloudBackend`; both CHANGELOGs describe it as a backend method in
past-tense release notes, and those stay as written. The README describes
`Cache.delete_user` since oss-0035.

**Open decision.** Whether to add a guarded `Cache.delete_user()` proxy, add
`delete_user` to the `Backend` protocol, or keep per-user deletion an
HTTP-and-cloud-backend-only capability and say so everywhere. Until that is
decided, **documentation must describe the capability that exists**, which is:
`cache.clear()` on any backend, `DELETE /v1/cache/user/{id}` on the hosted tier.

📌 **Decided 2026-10-14, for 0.10.0 (oss-0016): `delete_user` is a `Cache` method and a `Backend` protocol
method.** The section above describes 0.9.3 and is kept as the record.

- `Cache.delete_user(user_id, *, tenant_id=None) -> {"entries": N, "sessions": M}` erases one end user of one
  tenant: the backend's entries filed under (tenant, user), expired ones included, through `Backend.delete_user`,
  then the user's conversation sessions through the session store's `clear_scope(user_scope(tenant, user))` — the
  built-in store or an injected one. Every shipped backend implements `Backend.delete_user` (SQLite, Redis, Chroma,
  Qdrant, Milvus and FAISS, all in 0.10.0). `AsyncCache.adelete_user` and the sync passthrough `delete_user` mirror it.
- It refuses before touching anything: `ValueError` for a `user_id` that is `None`, `""`, `"global"`, falsy or not
  valid Unicode text, or a reserved `tenant_id`; `ValueError` when the cache is not `personalized=True` (nothing is
  filed per user there; `clear()` is the route); `TypeError` for `tenant_id` on the managed backend (the API key
  decides the tenant); `NotImplementedError` when the backend has no `delete_user`.
- A failure raises `SulciErasureError` — now in `sulci.errors` (`sulci.backends.cloud` imports it from there) —
  with `.entries` and `.sessions`: the count of each half that completed, `None` for a half that did not (on the
  managed backend a partial count for a failed half stays in `.body`). The call is idempotent; a retry completes it.
- On the managed backend it sends `DELETE /v1/cache/user/{id}` and maps the gateway's `deleted` and
  `sessions_deleted` onto the same two keys.
- After a complete erasure it emits one `delete_user` event, without the user id.
- `Backend.delete_user(user_id, *, tenant_id=None) -> int` (ADR 0005 Amendment 2) removes exactly that scope's
  entries, returns a true count, is idempotent, does not validate, and raises on failure. SQLite has it from
  oss-0016; Redis, Chroma, Qdrant, Milvus and FAISS follow, one patch each, before 0.10.0 is tagged.
  📌 oss-0017: Redis has it too (a SCAN of the instance's own entry keys: O(keys under the prefix)).
  📌 oss-0018: Chroma has it too (the user's ids, read a page at a time, deleted by id).
  📌 oss-0020: Qdrant has it too (an exact count with the scope's filter, then one delete by it, waited for).
  📌 oss-0021: Milvus has it too (one delete by the scope key; the count is Milvus's answer).
  📌 oss-0024: FAISS has it too (the index rebuilt without the user's entries; a stop part way is settled before the
  files are next used) — every self-hosted backend now has it.
- `cache._backend.delete_user(...)` remains the managed backend's own method; call `Cache.delete_user` instead.
  The specification is `docs/architecture/specs/delete-user-erasure.md` in sulci-platform.

---

## `sulci.llm` — provider helpers, module functions (📌 oss-0053, 1.3.0)

Module-level functions, outside what `check_api_surface.py` reads (as `with_usage`). Each returns a callable
`fn(query, **params) -> str` (a `with_usage` `UsageText`) for `cached_call` / `acached_call`:

| Function | Calls | Text | Counts |
|---|---|---|---|
| `llm.anthropic(client, model, *, max_tokens=1024, system=None, **params)` | `client.messages.create` | text blocks joined | `response.usage` |
| `llm.openai(client, model, *, system=None, **params)` | `client.chat.completions.create` | first choice's content | `response.usage` |
| `llm.gemini(client, model, *, system=None, config=None, **params)` | `client.models.generate_content` | `response.text` | `response.usage_metadata` |

**Parameters and refusals:**
- Helper `params` and call-time `**params` are merged into the provider call, and call-time values win.
- `TypeError` for:
  - `stream=True`;
  - `tools` / `tool_choice` / `functions` / `function_call` / Anthropic `mcp_servers` / Gemini `config.tools`,
    `config.tool_config`, `config.automatic_function_calling`;
  - OpenAI `n` ≠ 1, Gemini `candidate_count` ≠ 1;
  - an async client (its coroutine is closed);
  - an empty `model`;
  - `system` with an object (non-dict) Gemini config.
- `sulci.llm.NoTextError(ValueError)` when the reply has no text or carries a tool / server-tool block, so nothing
  is cached.

**Usage:** a missing usage object returns the text without counts; an unreadable one warns (as `with_usage`).

---

## `AsyncCache` — a complete mirror of *which* kwargs, not of *how*

As of 0.8.2 the forwardable-kwarg surface is a complete mirror:

| Method | Keyword-only |
|---|---|
| `aget` | `tenant_id`, `plan` |
| `aset` | `tenant_id`, `plan`, `metadata` |
| `acached_call` | `tenant_id`, `plan` |
| `get` (sync passthrough) | `threshold`, `tenant_id`, `plan` |
| `set` (sync passthrough) | `tenant_id`, `plan`, `metadata` |
| `cached_call` (sync passthrough) | `threshold`, `tenant_id`, `plan` |
| `aget_context` — 📌 0.9.3 | `tenant_id`, `user_id` |
| `aclear_context` — 📌 0.9.3 | `tenant_id`, `user_id` |
| `acontext_summary` — 📌 0.9.3 | `tenant_id`, `user_id` |
| `get_context` (sync passthrough) — 📌 0.9.3 | `tenant_id`, `user_id` |
| `clear_context` (sync passthrough) — 📌 0.9.3 | `tenant_id`, `user_id` |
| `context_summary` (sync passthrough) — 📌 0.9.3 | `tenant_id`, `user_id` |
| `adelete_user` — 📌 0.10.0 | `tenant_id` |
| `delete_user` (sync passthrough) — 📌 0.10.0 | `tenant_id` |
| `aget` — 📌 0.10.2 | `tenant_id`, `plan`, `context_threshold` |
| `aset` — 📌 0.10.2 | `tenant_id`, `plan`, `metadata`, `standalone` |
| `acached_call` — 📌 0.10.2 | `tenant_id`, `plan`, `standalone`, `context_threshold` |
| `get` (sync passthrough) — 📌 0.10.2 | `threshold`, `tenant_id`, `plan`, `context_threshold` |
| `set` (sync passthrough) — 📌 0.10.2 | `tenant_id`, `plan`, `metadata`, `standalone` |
| `cached_call` (sync passthrough) — 📌 0.10.2 | `threshold`, `tenant_id`, `plan`, `standalone`, `context_threshold` |
| `aset` — 📌 oss-0044 | `tenant_id`, `plan`, `metadata`, `standalone`, `usage` |
| `set` (sync passthrough) — 📌 oss-0044 | `tenant_id`, `plan`, `metadata`, `standalone`, `usage` |
| `aget` — 📌 oss-0064 (unreleased) | `tenant_id`, `plan`, `context_threshold`, `variant`, `accept` |
| `aset` — 📌 oss-0064 (unreleased) | `tenant_id`, `plan`, `metadata`, `standalone`, `usage`, `variant` |
| `get` (sync passthrough) — 📌 oss-0064 (unreleased) | `threshold`, `tenant_id`, `plan`, `context_threshold`, `variant`, `accept` |
| `set` (sync passthrough) — 📌 oss-0064 (unreleased) | `tenant_id`, `plan`, `metadata`, `standalone`, `usage`, `variant` |
| `aget` — 📌 oss-0065 (unreleased) | `tenant_id`, `plan`, `context_threshold`, `variant`, `accept`, `record_hit` |
| `get` (sync passthrough) — 📌 oss-0065 (unreleased) | `threshold`, `tenant_id`, `plan`, `context_threshold`, `variant`, `accept`, `record_hit` |
| `aset_many` — 📌 oss-0079 (unreleased) | `tenant_id`, `user_id`, `ttl_seconds`, `plan`, `batch_size` |
| `set_many` (sync passthrough) — 📌 oss-0079 (unreleased) | `tenant_id`, `user_id`, `ttl_seconds`, `plan`, `batch_size` |

**The mirror is of which kwargs are forwarded, not of how they are passed.** On
`aget` and `acached_call`, `threshold` — along with `user_id`, `session_id`,
`cost_per_call` — is **positional-or-keyword**, whereas `Cache.get` makes
everything after `query` keyword-only. So this is legal:

```python
await cache.aget(q, uid, sid, 0.9)      # positional threshold — fine
cache.get(q, uid, sid, 0.9)             # TypeError — Cache.get is keyword-only
```

Not a bug. But the changelog's "100% mirror" language is about *forwarding*, and
a reader taking it as full signature parity would be wrong. Measured:

```
aget(pos=['self','query','user_id','session_id','threshold'], kwonly=['tenant_id','plan'])
get (pos=['self','query'],  kwonly=['threshold','tenant_id','user_id','session_id','plan'])
```

`set` deliberately did **not** grow a `threshold` in 0.8.2, because `Cache.set`
has none. The mirror is faithful, not a superset.

### Three axes, and the third one was wrong until 2026-07-24

"Mirror" can mean three different things and this file previously described two:

| Axis | Status |
|---|---|
| **Which** kwargs are forwarded | Mirrored. Guarded by `TestAsyncSyncParity` since v0.8.1 |
| **How** they are passed | **Not** mirrored, deliberately — positional-or-keyword on the async twins, keyword-only on `Cache`. Documented above, not fixed |
| **What they default to** | Mirrored *as of this entry*. Was wrong, was unguarded |

`acached_call` and the `cached_call` passthrough declared
`cost_per_call: float = 0.005` while `Cache.cached_call` declares
`Optional[float] = None` — where `None` is the sentinel for *"use the instance
value"*. The wrapper therefore overrode `AsyncCache(cost_per_call=…)` on every
single call, and the arithmetic hid it: `Cache.get()` credits the instance
value, then `core.py:828` applies a delta because the forwarded 0.005 differs
from the instance's value, and the two cancel to exactly 0.005. A wrong number
that looks like a default is harder to spot than one that looks like noise.

Measure the third axis the same way as the first:

```bash
cd ~/code/sulci-oss
python3 - <<'PY'
import inspect
from sulci import AsyncCache
from sulci.core import Cache
for a, s in (("aget","get"), ("aset","set"), ("acached_call","cached_call")):
    sp = inspect.signature(getattr(Cache, s)).parameters
    for surface in (a, s):
        ap = inspect.signature(getattr(AsyncCache, surface)).parameters
        for kw in ("threshold","tenant_id","plan","metadata","cost_per_call"):
            if kw in sp and kw in ap and ap[kw].default != sp[kw].default:
                print(f"DRIFT AsyncCache.{surface}.{kw} = {ap[kw].default!r} "
                      f"vs Cache.{s}.{kw} = {sp[kw].default!r}")
print("done")
PY
```

A forwarded kwarg whose default differs from its source is an unconditional
override of whatever the constructor was given. There is no case where that is
what you meant.

---

## `SulciCache` — the LangChain adapter

`sulci/integrations/langchain.py`. Subclasses `BaseCache`; installed with
`set_llm_cache(SulciCache(...))`. Seven public methods.

| Method | Keyword-only | Returns |
|---|---|---|
| `__init__(*, …, **kwargs)` | `namespace_by_llm` | — |
| `lookup(prompt, llm_string)` | — | `list[Generation] \| None` |
| `update(prompt, llm_string, return_val)` | — | `None` |
| `clear(**kwargs)` | — | `None` |
| `alookup(prompt, llm_string)` | — | `list[Generation] \| None` |
| `aupdate(prompt, llm_string, return_val)` | — | `None` |
| `aclear(**kwargs)` | — | `None` |
| `stats()` | — | `dict` |

**`namespace_by_llm` defaults to `True`.** Each distinct `llm_string` gets its
own `Cache` on a `db_path` suffixed with an 8-char MD5 of that string, so two
models never share cached responses. The partitions are created lazily on first
lookup, which means the on-disk footprint is a function of how many LLM configs
the process has seen, not of configuration.

**Everything else in `**kwargs` goes straight to `Cache(**kwargs)`** — backend,
threshold, `context_window`, `ttl_seconds`, all of it. The defaults are
therefore `Cache.__init__`'s defaults, above; this section does not restate
them, and neither should anything else.

⚠️ **`namespace_by_llm=True` is silently downgraded to `False` when
`backend="sulci"`**, with a `logger.warning`. Sulci Cloud isolates server-side,
and per-LLM `db_path` partitions would otherwise spin up phantom cloud backend
instances all pointing at one namespace. A reader who sets both and does not
watch the log gets behaviour the constructor argument denies.

⚠️ **`lookup` and `update` swallow every exception** — by design, so a cache
fault cannot crash the caller's app. The consequence is that a misconfigured or
unreachable backend does not raise: it presents as a cache that never hits.
`stats()` and the warning log are the only evidence. **A hit rate of zero and a
cache that is not running are the same observation from the outside.**

`clear()` evicts the default cache *and* every namespace partition created so
far. Partitions belonging to `llm_string`s this process has not seen are
untouched, because they have not been instantiated.

`stats()` reports the **default partition only**. With `namespace_by_llm=True`
— the default — that is not the aggregate, and on a multi-model app it can be
an empty cache while the real traffic is in the partitions.

---

## `SulciCacheLLM` — the LlamaIndex adapter

`sulci/integrations/llamaindex.py`. Wraps any LlamaIndex `LLM`
(`SulciCacheLLM(llm=inner)`) and delegates. Ten public methods.

| Method | Cached? | Returns |
|---|---|---|
| `metadata` | — (property) | `LLMMetadata`, the wrapped LLM's, unchanged |
| `complete(prompt, formatted=False, **kw)` | **yes** | `CompletionResponse` |
| `chat(messages, **kw)` | **yes** | `ChatResponse` |
| `acomplete(prompt, formatted=False, **kw)` | **yes** | `CompletionResponse` |
| `achat(messages, **kw)` | **yes** | `ChatResponse` |
| `stream_complete(prompt, formatted=False, **kw)` | **no** | `CompletionResponseGen` |
| `stream_chat(messages, **kw)` | **no** | `ChatResponseGen` |
| `astream_complete(prompt, formatted=False, **kw)` | **no** | `CompletionResponseAsyncGen` |
| `astream_chat(messages, **kw)` | **no** | `ChatResponseAsyncGen` |
| `stats()` | — | `dict` |

⛔ **Four of the ten methods are uncached pass-through.** All four streaming
paths hand straight to the wrapped LLM: a generator cannot be reliably stored
mid-stream, so there is no attempt. **An application that streams gets no
caching at all** — not a lower hit rate, none — and `stats()` will show it
truthfully as a cache that is barely used. This is a capability boundary, not a
tuning problem, and it should not be flattened into "works with LlamaIndex" on
any surface that a buyer reads.

**The chat cache key is the last user message**, not the message list. The list
grows every turn with system prompt and history, which would make the key
change on every call and never hit. Since 1.10.0 (oss-0086) `chat` applies
`sulci.chat_rules` first: without `session_id`, only a conversation's first
question is looked up or stored; follow-up words, questions about one record or
right now, and personal details are never cached; the system prompt is part of
the scope (a `tenant_id` derived from it on a local backend; on the managed
backend a chat with a system prompt is not cached); refusals and answers
naming other identifiers are not stored. A chat the rules turn away goes to the
wrapped LLM untouched.

`session_id` is popped out of `**kwargs` before the call reaches the wrapped
LLM and passed to `Cache.set` — so context-aware behaviour is available through
the adapter, but only by passing `session_id=` on each call.

`acomplete` / `achat` are the sync methods run in an executor, so they are
cached by the same path; they do not block the event loop.

---

## `SulciLiteLLMCache` — the LiteLLM adapter

Added 2026-08-11. `sulci.integrations.litellm`. Subclasses
`litellm.caching.base_cache.BaseCache`. Extra: `sulci[litellm]`.

| Method | Keyword-only | Notes |
|---|---|---|
| `__init__(cache=None, *, …, **kwargs)` | `namespace_by_model`, `session_key` | — |
| `get_cache(key, **kwargs)` | — | Prompt comes from `kwargs["messages"]` / `["input"]`, **not** from `key` |
| `set_cache(key, value, **kwargs)` | — | Value JSON-serialised with `default=str` |
| `async_get_cache(key, **kwargs)` | — | `run_in_executor` over the sync path |
| `async_set_cache(key, value, **kwargs)` | — | idem |
| `async_set_cache_pipeline(cache_list, **kwargs)` | — | iterates; no batching |
| `disconnect()` | — | no-op, parity with `BaseCache` |
| `stats()` | — | passthrough to `Cache.stats()` |

Seven public methods. Keyword-only constructor args: `namespace_by_model`
(default `True`), `session_key` (default `"sulci_session_id"`).

**Token counts (📌 oss-0053, 1.3.0).** On `backend="sulci"`, `set_cache` reads `usage` from LiteLLM's value
(`{"timestamp", "response": <model_dump_json>}`, or a response given directly) and passes it to `Cache.set` when that
`set` accepts `usage=`. Local backends are sent none. Unreadable counts are stored without them, warned once per adapter.

**`key` is not usable for semantic lookup.** LiteLLM computes it as a hash of
the whole request, so it changes with every prompt. The prompt itself arrives
in `kwargs` — the same contract `RedisSemanticCache._get_prompt_from_kwargs`
reads.

**LiteLLM has no `custom` cache type.** `LiteLLMCacheType` is exactly {local,
redis, redis-semantic, valkey-semantic, s3, disk, qdrant-semantic, azure-blob,
gcs}, measured 2026-08-11 at litellm 1.96.0. The injection point is
`litellm.cache.cache = <BaseCache>`, which is what `install()` does.

---

## `sulci-mcp` and `sulci-proxy` — function surfaces, not classes

Both expose a factory rather than a public class, so neither is in
`CLASSES` in `check_api_surface.py`. **If either grows a public class, add it
there** — that tuple is the only thing standing between an adapter and the
undocumented-drift state these two sections exist to prevent.

| Entry point | Signature |
|---|---|
| `sulci.integrations.mcp_server.build_server` | `(cache=None, *, name, read_only, default_tenant_id, instructions, **cache_kwargs) -> MCPServer` |
| `sulci.integrations.mcp_server.main` | `(argv=None) -> None` — console script `sulci-mcp` |
| `sulci.proxy.build_app` | `(cache=None, *, openai_upstream, anthropic_upstream, openai_base_url, share_across_models, timeout, client, calls=200, **cache_kwargs) -> FastAPI` — `openai_base_url` (`--openai-base-url`, `SULCI_OPENAI_BASE_URL`) is oss-0095, unreleased |
| `sulci.proxy.__main__.main` | `(argv=None) -> None` — console script `sulci-proxy` |

📌 oss-0053 (1.3.0): on `--backend sulci` the proxy passes each stored reply's upstream `usage` to `Cache.set`.
That covers non-streaming, non-tool replies only, and only when `set` accepts `usage=`. Helpers:
`sulci.proxy.app.usage_from_payload(payload) -> dict | None` never raises; `sulci._usage.accepts_usage(fn) -> bool`.

MCP tools: `cache_lookup`, `cache_stats` (`readOnlyHint=True`), `cache_store`.
Proxy routes: `POST /v1/chat/completions`, `POST /v1/messages`, `GET /healthz`,
`GET /stats`, `GET /calls` (1.13.0, oss-0092: the last `calls` calls' labels, no text, no ids; 404 with `calls=0`).
`/stats` gains `"calls"` (totals by label and by reason) when the feed is on.

**Requires `mcp>=2.0.0`.** `mcp.server.fastmcp.FastMCP` was removed in 2.0;
the entry point is `mcp.server.MCPServer`. A `>=1.0.0` pin resolves and then
fails at import, which is why the extra pins 2.

---

## Backends

| Backend | ID | Native vectors | Tenant isolation |
|---|---|---|---|
| Chroma | `chroma` | ✓ | label only |
| Qdrant | `qdrant` | ✓ | **enforced** — payload `Filter`, `ENFORCES_TENANT_ISOLATION = True` |
| Redis + RedisVL | `redis` | manual | label only |
| FAISS | `faiss` | ✓ | label only |
| SQLite | `sqlite` | manual | label only |
| Milvus Lite | `milvus` | ✓ | label only |
| Sulci Cloud | `sulci` | ✓ | **enforced server-side** |

Six free backends plus the managed one. `httpx>=0.27` has been a mandatory
dependency since v0.6.3, so the `sulci[cloud]` extra is a back-compat no-op.

Only `qdrant` and `sulci` enforce tenant isolation. The other five accept
`tenant_id` and use it as a label — which is a real difference and should not be
flattened into "all backends support multi-tenancy" in any marketing surface.

✅ 0.9.3: superseded — every backend enforces tenant (and, when `personalized=True`, user) isolation on
lookup; the "label only" column above describes 0.9.2.

---

## Embedding models

| ID | Model | Dims |
|---|---|---|
| `minilm` | all-MiniLM-L6-v2 | 384 |
| `mpnet` | all-mpnet-base-v2 | 768 |
| `bge` | BAAI/bge-base-en-v1.5 | 768 |
| `openai` | text-embedding-3-small | 1536 |

Four, not two. `embedding_model` was documented as `minilm | openai` until
PR #114.

---

*First measured 2026-07-24 at version 0.9.0; the `SulciLiteLLMCache`,
`sulci-mcp` and `sulci-proxy` sections measured 2026-08-11; re-verified
unchanged on 2026-08-30. Re-run the command at the top before trusting any line
of this.*

⚠️ **`sulci/backends/` is not in `check_api_surface.py`'s `SOURCES`, so backend
constructors are unguarded.** v0.9.1 added two public keyword arguments to
`QdrantBackend.__init__` (`on_disk`, `quantization`) and neither this file nor
its checker observed it — correctly, since backends were never in scope, but the
gap is worth stating rather than leaving implied. Same shape as the 2026-08-10
note at the top: the adapter classes an integration user actually imports had no
drift guard until someone noticed, and a backend a self-hosting user constructs
by hand is in that category too. Widening `SOURCES` is its own change, not a
line in a feature PR.

⚠️ **Two checkers read the version out of this file with different patterns.**
`check_api_surface.py` anchors on `**Measured:**` and the first **bolded**
version on that line; `check_release_ready.py` matches every `` `sulci` ``
followed by a version, anywhere in the file, and requires all of them to agree.
A header that satisfies one can be invisible to the other — and
`check_api_surface.py` **skips its version check entirely when its pattern finds
nothing**, so that invisibility reads as a pass. Measured on 2026-08-30: a
re-worded header made it report green while the doc still said 0.9.0. **If you
edit the header, run both, and confirm the first still reports a version rather
than `None`.**

📌 **0.10.0 (oss-0027): the two checkers now read the version the same way**, through
`check_api_surface.measured_version`, so the ⚠️ note above describes the scripts
before 0.10.0. The newest measurement is the first `**Measured:**` in this file
that a reader sees, wherever it stands on its line (not in an HTML comment, a fenced
block or a code span); its version is the one bolded
after `` `sulci` ``, `X.Y.Z` or a pre-release (`0.10.0rc1`). Older measurement lines
are history and are not compared. A newest measurement with no version they can read,
or one that text no reader sees contradicts, fails both — `check_api_surface.py` no longer skips its version check. Before this,
`check_release_ready.py` compared every line, so the 0.9.2 measurement kept
`make release-check` red. `tests/test_release_check.py` covers both scripts.
