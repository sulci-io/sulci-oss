# Changelog

All notable changes to Sulci are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Documentation (oss-0118)
- **`examples/how-to/proxy/`: the demo from "Sulci Cache with Sulci Proxy: no code change".** `app.py` is an OpenAI SDK
  app that never imports Sulci Cache; run through `sulci-proxy` with `OPENAI_BASE_URL`, its reworded question is
  answered from the cache and a follow-up goes to the model. `calls.py` prints the proxy's `GET /calls` feed (labels
  only), and gains `--once` and a `SULCI_PROXY` setting. `tests/test_howto_proxy.py` runs both, unchanged, through a
  real `sulci-proxy` with the real embedder and a stand-in model, in CI's *Caching proxy* step.

### Documentation (oss-0117)
- **`examples/how-to/`: the code behind the how-to videos, one folder each.** First: `langchain-langgraph/`, the demo
  from "Sulci Cache with LangChain and LangGraph" (`lc_demo.py` and a README), runnable without a key on a stand-in
  model. `tests/test_howto_examples.py` runs it as a user would and checks the label it prints for each model call,
  so the code linked from the video keeps doing what the video shows. CI installs `langgraph` on 3.10+ for it.
- **Retired `examples/agent_example_langgraph.py`.** Its docstring promised hit rates, "5× cheaper" and a "1000×+
  speedup" it did not produce: on the mock model every run was 0 hits of 6 (each mock answer carries a code, which the
  identifier guard rightly refuses to serve to another prompt), while it printed a "5.0×" hot-run speedup with no hits.
  The LangGraph pattern is in `examples/how-to/langchain-langgraph/`.
- **`examples/agent_example_crewai.py`** keeps its `BaseLLM` pattern and drops the hit-rate ranges, dollar figures and
  the printed speedup and cost lines; it prints the Crew's hits and misses.
- `sulci.integrations.langchain`: the module and class docstrings say "stateless", as the adapter is, and a broken
  sentence is mended. No code change.

## [1.18.1] — 2026-12-26 — an answer from a web search is never cached

A fix for `sulci-proxy` and the LangChain, LlamaIndex and LiteLLM adapters. When the model searches the web for a call, its
answer is about that moment: a share price, a score, today's opening hours. Such an answer was stored if it passed the
usual checks, and served to later questions until it expired. Upgrade if your app uses a model or a setting that searches
the web. Your code doesn't change, and neither does the library's API. oss-0114.

### Fixed (oss-0114)
- **A call that searches the web is never looked up and never stored.** The proxy labels it `x-sulci-cache: bypass` with
  `x-sulci-reason: web_search`, streamed or not. 1.18.0 held back only an amount or a time that failed the identifier
  check, so "$23.50" could be served again.
- **How such a call is recognised:** by its model (OpenAI's search and deep-research models, Perplexity's Sonar, OpenRouter's
  `:online`, Groq's Compound), by a request field (`web_search_options`, `search_parameters`, `enable_search`, OpenRouter's
  `web` plugin and the like), or by a web-search tool. In the LlamaIndex and LiteLLM adapters that covers `complete()` and
  Responses calls too.
- **What is not recognised:** a search the request doesn't mention, such as a model behind an alias or a deployment name, or
  a search switched on in the provider's own settings. Keep those calls out of the cache yourself.
- **LiteLLM, sync calls:** LiteLLM gives a sync lookup only the messages and the metadata. A call that searches the web is
  never stored, but it can be served what another call stored for the same question. Pass `cache={"no-cache": True}`, or
  use the async call.

### Upgrading
- With the proxy's default scopes, answers already stored from web searches are not served any more. If your models
  share a cache (`--share-across-models`, `--backend sulci`, `namespace_by_llm=False`, LiteLLM without `sulci_model`, or
  LlamaIndex), and one of them searches the web, clear the cache once.

## [1.18.0] — 2026-12-25 — an answer with an amount in it is kept for the question it answered

For `sulci-proxy` and the LangChain, LlamaIndex and LiteLLM chat adapters. A bread recipe that says 450°F was never cached,
and since 1.17.2 neither was "Yes" to "Can I upload a 25 MB file?". Nothing to change in your code. The library's API is
unchanged. oss-0113.

### Added (oss-0113)
- **An answer the identifier guard turns away only for an amount or a clock time is stored for the same question.** It is
  served when that question is asked again, spacing aside, and capitals aside unless they can carry meaning ("mW to MW" is
  not "MW to mW"). It is stored in a scope of its own, so no other question's lookup and no plain `Cache.get` finds it,
  and it hides no other answer. The proxy labels such a call `miss`, not `miss-uncacheable`.
- **Still never stored:** an answer with a code, or another number of three or more digits, that the question does not have.
  Nor is an answer kept this way when the question asks for a password or for something to be made up, or when the call
  says that it searches the web (`web_search_options` and the like, or a model such as `gpt-4o-search-preview` or `sonar`).
- **Not used:** with a user id (`delete_user` would not find the entry), on the managed backend, in a lookup blended with a
  conversation, on a custom backend that does not declare `ENFORCES_TENANT_ISOLATION = True`, and for a `Cache` whose `get`
  or `set` you replaced. There the guard decides alone, as before.
- **What it costs:** a lookup that finds nothing searches a second, small scope. The question is embedded once. On Redis,
  which reads every entry in any search, such a lookup takes twice as long.

### Changed (oss-0113)
- **In the adapters, a hit the identifier guard turns away counts as a miss** in `stats()`, telemetry and events, as it
  already did in the proxy (with a local backend, and a `Cache` whose `get` you did not replace). It was counted as a hit.
- The rule is Sulci Cloud's (sulci-platform 0792).

## [1.17.3] — 2026-12-25 — a cached answer about 9 am never answers a question about 11 am

A fix for `sulci-proxy` and the LangChain, LlamaIndex and LiteLLM chat adapters. 1.17.2 compares numbers with a unit; it
skipped clock times, and read "5 business days" as 5 days. Upgrade if you use any of them. Entries already stored are
covered as soon as you do. The library's API is unchanged. oss-0112.

### Fixed (oss-0112)
- **Clock times are compared:** `9 am`, `9:30 p.m.`, `9 o'clock`, and a time with neither (`9:30`, `17:00`). `9 am`, `9am`,
  `9.00 am` and `9:00 a.m.` are one time, and `9-11 am` is 9 am and 11 am. `5 pm` and `17:00` are not matched to each
  other: they only miss.
- **Business or working days, hours, weeks, months and minutes are units of their own:** an answer about 5 days never
  answers a question about 5 business days, nor the other way round.
- **What it costs:** an answer that leaves out the question's time, or names only another ("Is the desk open at 5pm?" answered
  "It closes at 7pm"), is not stored.
- **Not compared:** `noon`, `midnight`, "9 in the morning", time zones, the order of two times and which pair up, weekdays,
  a time inside a timestamp, and numbers with no unit (Windows 10 and 11).
- The rule is Sulci Cloud's (sulci-platform 0783); the parity fixture is regenerated from it. `Cache.get` and `cached_call`
  have no identifier guard; pass `accept=` to `Cache.get` to add one.

## [1.17.2] — 2026-12-25 — a cached answer about one quantity never answers a question about another

A fix for `sulci-proxy` and the LangChain, LlamaIndex and LiteLLM chat adapters. Through 1.17.1 they could serve an answer
about 1,000 mg to a question about 2,000 mg. Upgrade if you use any of them. Entries already stored are covered as soon as
you do. The library's API is unchanged. oss-0110; the release is
oss-0111.

### Fixed (oss-0110)
- **A cached answer about one quantity no longer answers a question about another.** The identifier guard skipped numbers
  under three digits and broke numbers at commas and points, so an answer about 1,000 mg could be served to a question
  about 2,000 mg (similarity 0.986 with MiniLM), and likewise 25 and 50 mg, 30 and 90 days, 5 and 50 GB, $1,200 and $5,200.
  `sulci.chat_rules.answer_allowed` now also compares quantities, numbers with a unit or a currency sign: for each unit the
  question uses, the answer must give exactly the question's numbers. It only adds refusals (`identifier_guard`), and it
  runs on every hit, so entries already stored are covered. An answer that leaves the question's quantity out is no longer
  stored. The rule is Sulci Cloud's (sulci-platform 0782); the parity fixture is regenerated from it.
  - **Where:** `sulci-proxy`, and the LangChain, LlamaIndex and LiteLLM chat adapters. `Cache.get` and `cached_call` have
    no identifier guard, before or after this; pass `accept=` to `Cache.get` to add one.
  - **Not compared:** numbers with no unit (Windows 10 and 11) and clock times.

## [1.17.1] — 2026-12-24 — sulci-proxy stores answers streamed to the OpenAI SDK

A fix for `sulci-proxy`. With 1.16.0 and 1.17.0, answers streamed to the OpenAI SDK from a real provider were usually not
stored, so repeats of them went to the model. If your app streams, upgrade. oss-0109.

### Fixed (oss-0109)
- **An answer streamed to a caller that hangs up on the end marker is stored.** The OpenAI SDK closes the connection as
  soon as it reads `[DONE]`; a provider closes its side a moment later. The proxy waited for the provider's close, saw
  the caller leave first, and recorded `stream_incomplete`. The provider's end marker (`[DONE]`, `message_stop`) now
  decides that an answer is whole, and it is stored as soon as the marker has been passed on, before the caller's next
  request. A stream without its marker is still never stored. Callers always got the right answer; none was served
  wrongly. Found in a walk against OpenAI: every stand-in provider in the tests ended its response at once, so
  `tests/test_proxy_streams.py` gains one that ends it later, read by both SDKs.

## [1.17.0] — 2026-12-24 — sulci-proxy answers streamed calls from the cache

A minor release, for `sulci-proxy` only. A streaming app's repeated question is now a hit, answered as a stream in
OpenAI's or Anthropic's own format, with the headers of any hit and zero usage. 1.16.0 looked streams up and learned
from them; this completes it. Misses, skipped calls and observe mode are unchanged, and so is the library's API.
oss-0107; the release is oss-0108.

### Added (oss-0107)
- **sulci-proxy answers streamed calls from the cache (oss-0107, M3 step B).** A hit on a request with
  `"stream": true` went to the model (`bypass`, `stream`), so a streaming app paid for every repeat. It is now answered
  as a stream in the route's own format: `chat.completion.chunk` events ending in `[DONE]` on `/v1/chat/completions`,
  `message_start` to `message_stop` on `/v1/messages`. The text comes in pieces of up to 40 characters cut before a
  space, with no pause between them. The headers are those of any hit (`x-sulci-cache: hit`, `x-sulci-similarity`,
  `x-sulci-context-depth`), and `/calls` records a `hit` when the stream ends. Usage is zero, as on a non-streamed hit;
  OpenAI's usage chunk is sent only when the request sets `stream_options.include_usage`. Misses, skipped calls and
  observe mode are unchanged. The proxy no longer sends `x-sulci-reason: stream`. Checked field by field against the
  recorded provider streams (`tests/fixtures/streams/`), and read back by the `openai` and `anthropic` SDKs where they
  are installed.

## [1.16.0] — 2026-12-19 — sulci-proxy learns from streamed answers

A minor release, for `sulci-proxy` only. A streamed request is looked up like any other and forwarded as it arrives,
unchanged; when the stream ends cleanly, the assembled answer is stored under the rules a non-streamed answer gets, so
the same question asked without streaming is then a hit. A stream is not answered from the cache yet (that is the next
step). Every bypass of a stream now carries its reason, and a stream is forwarded decoded. The library's API is
unchanged. oss-0104 and oss-0105; the release is oss-0106.

### Changed (oss-0105)
- **sulci-proxy learns from streamed answers (oss-0105, M3 step A).** A request with `"stream": true` was forwarded
  without a lookup and never stored, so a chat UI that streams (most do) got nothing from the proxy. Now it is read by
  the rules as the same request unstreamed and looked up in the same scope; it is forwarded as it arrives, unchanged
  and unbuffered, and `sulci.proxy.streams.StreamReader` reads the same bytes beside it. When the stream ends with the
  provider's end marker, the assembled answer is stored with the checks a non-streamed answer gets (finish, refusal,
  identifiers, personal details, follow-ups), so the same question asked without streaming is then a hit. A stream
  cut off, broken off before its end, unreadable, or over 64 KB of text is not stored (`stream_incomplete`,
  `stream_too_long`, `stream_unreadable`). A stream is still never answered from the cache: one the cache could answer
  goes to the model (`bypass`, `stream`); serving hits as streams is step B. A stream the cache may not answer (tools,
  a follow-up, …) goes through unchanged with that request's label and reason. Observe mode gives streams a verdict
  (`would-hit` / `would-miss`) instead of counting them as skipped. `/calls` records a stream when it ends: its `ms` is
  the time to the last byte and its label is the store's outcome. Tested against real streams recorded from OpenAI,
  Anthropic and Gemini (`tests/fixtures/streams/`). A tool-call reply's `miss-uncacheable` now carries
  `x-sulci-reason: finish_tool_calls`.

### Fixed (oss-0104, oss-0105)
- **sulci-proxy forwards a stream readable (oss-0105).** The proxy strips `Content-Encoding` from the response it
  forwards, but forwarded the stream's raw bytes: had the upstream compressed it, the caller would have received
  compressed bytes it could not read. Streams are now forwarded decoded.
- **sulci-proxy: a streamed call says why it skipped the cache (oss-0104).** A request with `"stream": true`, or one
  whose body isn't a JSON object, was answered `x-sulci-cache: bypass` with no `x-sulci-reason`, although the README
  says every bypass carries one (1.10.0). It now carries `x-sulci-reason: stream` or `unreadable`, and the `/calls`
  record has the same reason instead of `null`. The Sulci Cache extension already words both. Streams are still
  forwarded unchanged; from this release they are also learned from (oss-0105, above).

## [1.15.0] — 2026-12-17 — `2FA` is not an identifier

A minor release. The identifier guard reads `2FA` as a term, not a code, as Sulci Cloud's hosted route does since
sulci-platform 0748: an answer that mentions 2FA for a question that doesn't is stored again. When
sentence-transformers is missing, the install hint names `sulci[sqlite]`. The editors guide leads with the Sulci Cache
extension, and the whole test suite runs in one process on macOS. oss-0099 to oss-0102; the release is oss-0103.

### Fixed (oss-0102)
- **The install hint when sentence-transformers is missing** (`MiniLMEmbedder`) said `pip install "sulci[chroma]"`,
  which installs ChromaDB too. It now names `sulci[sqlite]`, the extra of the local default backend (`Cache`'s
  examples, `sulci-proxy --backend`), or your backend's extra. `tests/test_minilm_install_hint.py`.

### Fixed (oss-0101)
- **`2FA` is not an identifier.** The pattern that removes "Microsoft 365" before identifiers are read
  (`sulci.chat_rules.PRODUCT_NAMES`) now also removes `2FA` and `2FAs`, in any case, on both sides, as Sulci Cloud's
  gateway does since sulci-platform 0748 (`9a89268b`). In the 12-16 walk of the Sulci Cache extension, an answer that
  said "(2FA)" for a question that did not was labelled `identifier_guard` and never stored. Everything else is
  unchanged: `E42`, `404`, `U2F` and codes beside 2FA still count, and so do terms whose digit is the meaning
  (`3D`/`2D`, `4G`/`5G`, `IPv4`/`IPv6`, `720p`/`1080p`).
- `tests/fixtures/chat_rules_parity.json` regenerated from the gateway at `9a89268b`: 6,528 strings and 6,533 pairs (was
  6,494 and 6,498; the same method at `744cbb43` gives the previous fixture byte for byte). A test checks 2FA both ways.
- `examples/editors/README.md`: What gets skipped says 2FA is a term from the next release.

### Docs (oss-0100)
- **`examples/editors/README.md` leads with the Sulci Cache extension** (`sulci-labs.sulci-cache` 0.1.0, from
  sulci-devtools), walked end to end on 2026-12-16 in VS Code, Grok Build and Devin Desktop with sulci 1.14.0:
  - how to install it in each editor (the Marketplace by `@id:`, or the release's `.vsix` with its checksum while it
    isn't on Open VSX);
  - the prompt each editor showed (trust the publisher, nothing, trust the folder);
  - the steps from Set up to Stop;
  - which Python it runs (`sulciCache.pythonPath` comes first);
  - what the Calls view and Summary count.

  The tasks, launch configurations, PyCharm recipe and MCP server stay as the way to do it without the extension.
  **What gets skipped** now names `identifier_guard`: an answer whose codes differ from the question's is not
  stored, and an abbreviation with a digit counts as a code (`2FA` no longer does: see oss-0101 above). The main README's "Try it from your
  editor" names the extension.

### Tests (oss-0099)
- **The whole suite runs in one pytest process on macOS**: `pytest tests/ sulci/tests/`, publish.yml's own command.
  Until now it died on a Mac with "Abort trap: 6" or a segfault, so it had to run a file or a CI step at a time (`make
  test-per-file`). Measured 2026-12-15 on an M-series Mac, three problems were stacked: faiss, torch, scikit-learn and
  milvus-lite each load their own OpenMP runtime, and the runtimes crash each other's worker threads even with
  `KMP_DUPLICATE_LIB_OK=TRUE`; gRPC's fork handler (pymilvus's grpcio) aborted the process when a test started another
  process; and macOS's default limit of 256 open files stopped the run at 45%. `tests/conftest.py` now sets
  `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1` and `GRPC_ENABLE_FORK_SUPPORT=0` (unless already set) and raises
  the soft open-file limit to 10,240 (warning if a low hard limit keeps it under 4,096), on macOS only and before any
  test imports those libraries. With them the suite passed in one process: 1,979 passed, 93 skipped, 0 failed, in 78
  s. Linux and Windows are unchanged.
- The settings live in `tests/_macos_process.py`, not a repository-root `conftest.py`, which would put the checkout on
  `sys.path` and test it instead of the installed package. `tests/test_macos_one_process.py` (14) holds their
  behaviour on every OS; `tests.yml` runs it.

## [1.14.0] — 2026-12-15 — the proxy takes any OpenAI-compatible base URL, and leaves polls out of its log

A minor release, for `sulci-proxy` only. It gains `--openai-base-url`, so a miss can go to any OpenAI-compatible
provider by its documented base URL (Gemini's included), and it stops writing an access-log line for each successful
poll of `/calls`, `/stats` and `/healthz`, which an editor panel makes every second. Nothing outside the proxy changes.
oss-0095 and oss-0096; the release is oss-0097.

### Added
- **`sulci-proxy --openai-base-url URL`** (env `SULCI_OPENAI_BASE_URL`, `build_app(openai_base_url=…)`): forward a miss
  to `URL/chat/completions`, exactly as an OpenAI SDK's `base_url` does. Paste any OpenAI-compatible provider's
  documented base URL unchanged. Gemini's `https://generativelanguage.googleapis.com/v1beta/openai/` could not be used
  before: `--openai-upstream` always appends `/v1/chat/completions`. The cache's rules don't change with the provider.
- `--openai-upstream` keeps its meaning (a host). Giving both, by flag or environment, is refused with a message saying
  which is which, and the check runs before the embedding model loads. A base URL without `http://` or `https://` is
  refused.
- `tests/test_proxy_base_url.py` (15, against a stub upstream that records each URL); `tests.yml` runs it with the
  other proxy tests.

### Changed
- **`sulci-proxy` no longer logs successful polls.** A `GET` (or `HEAD`) of `/calls`, `/stats` or `/healthz` that is
  answered below 400 writes no access-log line. An editor panel reads `/calls` and `/stats` every second, and those lines
  buried the proxy's real traffic and errors. Every other request is logged as before, and so is a poll that fails (for
  example `/calls` with the feed off, a 404). `--log-polls` (env `SULCI_PROXY_LOG_POLLS=1`) logs every line again.
- `sulci/proxy/access_log.py` holds the filter; `build_app` is unchanged, so an app served some other way logs as its
  server is configured. `tests/test_proxy_access_log.py` (22, one against a real uvicorn server); `tests.yml` runs it.

## [1.13.0] — 2026-12-15 — the proxy lists what each call did

A minor release. `sulci-proxy` gains a read-only feed of its recent calls, so an editor, a script or a person can see
what the cache did with each call without reading response headers. Nothing else changes. oss-0092.

### Added
- **`GET /calls` on `sulci-proxy`.** The last 200 calls, oldest first. Each record holds `seq`, `at` (UTC), `route`,
  `model`, `cache` (the `x-sulci-cache` the caller got), `reason` (`x-sulci-reason`), `observe` (`x-sulci-observe`),
  `similarity` (a hit's, or an observe would-hit's or would-refuse's), `status`, `ms` (for a stream, to the response
  headers) and `scoped` (whether the session, user and tenant headers were sent). `?since=<seq>` returns only newer
  calls; `?limit=` caps them. The page also gives `next`, `dropped` (calls pushed out of the buffer), `capacity` and
  `observing`.
- **No text and no ids.** A record never holds the question, the system prompt, the answer, or a tenant, user or
  session id. A test sends a marker string in every one of those and checks it reaches neither `/calls` nor `/stats`.
- **Memory only.** A restart empties the feed and `seq` starts again at 1. No authentication, like `/stats`: the
  proxy is meant to listen on your machine (`--host 127.0.0.1`, the default).
- **`--calls N`** (env `SULCI_PROXY_CALLS`, default 200, at most 10,000; `0` turns the feed off and `/calls` answers
  404), and `build_app(..., calls=200)`.
- **`/stats` gains `"calls"`**: totals by `x-sulci-cache` label and by reason since the proxy started.
- `tests/test_proxy_calls.py` (19 tests); `tests.yml` runs it with the other proxy tests.

### Fixed (docs, oss-0094; no library change, no release)
- **Three release dates.** The headings of 1.0.1, 1.1.0 and 1.12.0 gave the day each entry was written, the day before
  the release reached PyPI. They now give the PyPI date (US Eastern): 1.0.1 2026-10-22, 1.1.0 2026-10-31, 1.12.0
  2026-12-14, as the books on sulci.io and the site's release list already did. Every other 1.x heading already matched.
- **The benchmark's run time.** "~10 min" in `README.md`, `LOCAL_SETUP.md`, `benchmark/README.md` and `benchmark/run.py`
  becomes about 15 minutes a seed on an Apple-silicon laptop, longer on CPU (measured 2026-10-22: 12.6 minutes a seed on
  the M-series machine, 27–29 on 2 vCPU).
- `tests/test_release_dates_and_runtime.py` holds both; `tests.yml` runs it.

### Changed (examples, oss-0093; no library change, no release)

- **`examples/editors/` rewritten from walks in each editor it names (2026-12-14, sulci 1.12.0, macOS).** VS Code,
  Grok Build (formerly Cursor), Devin Desktop (formerly Windsurf) and PyCharm ran the app through the observe proxy
  end to end, with the same status line; the MCP server answered, stored and served a reworded question in VS Code,
  Claude Code (also inside JetBrains Air), Devin Desktop and Grok Build. A *Walked with* table lists the versions.
- **The JetBrains recipe was wrong.** PyCharm waits for a *Before launch* configuration to finish, and the proxy never
  finishes, so the app never started. Now: start the proxy's run configuration first, then the app's. Also: select
  the `.venv` interpreter, name the `.env` file under *Paths to ".env" files*, and red uvicorn output is stderr.
- **The MCP configs run `sulci-mcp` by a full path.** An editor started from the Dock doesn't have the venv on its
  `PATH`, so the bare `sulci-mcp` failed ("No such file or directory"). The files ship a placeholder path, and the
  guide gives one `sed` line to fill it in. Each editor's file: `.vscode/mcp.json` (VS Code), `.mcp.json` (Claude
  Code, Devin Desktop), `.cursor/mcp.json` (Grok Build; it reads neither of the others).
- **How each editor starts the server.** VS Code: from a Copilot Chat message in Agent mode (the *Start* link fails
  before a chat exists). Claude Code: approve the project server. Grok Build: switch it on under *Customize › MCPs*;
  its writes are allowed without a prompt by default. Plus: don't delete `.sulci/mcp_db` under a running server
  (stores then fail with "attempt to write a readonly database"), the MCP cache is separate from the proxy's, and an
  agent without the server may improvise shell commands.
- **JetBrains AI Assistant removed** from the guide and the README: not walked, and JetBrains ends its support on
  2027-01-08 in favour of Air. `.gitignore` now also lists `.claude/settings.local.json`.
- `tests/test_editor_examples.py` 15 → 20: the placeholder and the fill-in line, each editor's MCP file, only walked
  editors named, the JetBrains order, and the `.gitignore` lines. Each new test fails on oss-0091's files.

### Fixed (examples, oss-0091; no library change, no release)

- **`examples/editors/vscode/tasks.json`: the proxy tasks' background matcher said `"activeBegins"`, a key VS Code
  does not read.** VS Code's key is `activeOnStart`, and it ignores unknown keys silently. So the task became active
  only when uvicorn printed `Started server process`, after the embedder had loaded. The debugger waits 5 s for a
  background `preLaunchTask` to become active, then asked "has not exited and doesn't have a 'problemMatcher'
  defined" (found in the owner's VS Code walk, 2026-12-13; *Debug Anyway* worked). Now `"activeOnStart": true`: the
  debugger tracks the task at once and starts the app on `Uvicorn running on`. oss-0089's test had asserted the wrong
  key; it now holds the matcher to the keys VS Code's parser reads.
- **`examples/editors/README.md`:** the VS Code steps need Microsoft's Python extension (it provides
  `${command:python.interpreterPath}` and installs the Python Debugger for the `debugpy` launch type); a new
  `vscode/extensions.json` offers both. Provider keys go in `.env` (read by the Python Debugger by default; listed in
  `.gitignore`), since `KEY=… code .` doesn't reach a VS Code window that is already open; the Node configuration
  needs `envFile`. The guide also says the first start can sit at *Waiting for preLaunchTask* while the embedding
  model loads, and that observe counts a call the provider rejected (a 401) as a call.
- `tests/test_editor_examples.py` 12 → 15: the matcher's keys, the recommended extensions, and no key in a launch
  configuration. Each new test fails on oss-0089's files.

## [1.12.0] — 2026-12-14 — only an answer the model finished is cached

A minor release with a **behaviour change**: every path that stores an answer now stores it only if the model
finished normally, as Sulci Cloud's chat completions route does. An answer cut off by `max_tokens`, stopped by a content
filter, or ending any other way is still returned to the caller, and is no longer cached. oss-0090.

### Changed

- **Answers the model did not finish are no longer cached.** Normal endings are OpenAI `finish_reason: "stop"`,
  Anthropic `stop_reason: "end_turn"` / `"stop_sequence"` and Gemini `STOP`. Anything else is not stored, unknown
  endings included (`length`, `max_tokens`, `content_filter`, `refusal`, `pause_turn`, `model_context_window_exceeded`,
  Gemini `MAX_TOKENS` / `SAFETY` / …), as the hosted route's `_not_storable`. Until 1.12.0 such an answer was stored,
  and `sulci-proxy` served each later hit on it labelled `stop` / `end_turn`: an answer cut off at 200 tokens was given,
  as if complete, to a request that allowed 4,000 (found 2026-12-13 in a VS Code walk through `sulci-proxy --observe`:
  the would-be hit's cached answer ended mid-word). `sulci.llm` had documented caching such answers since 1.3.0; that
  paragraph is reversed. Where it applies:
  - **`sulci-proxy`**: `x-sulci-cache: miss-uncacheable` with `x-sulci-reason: finish_length` (`finish_content_filter`,
    `finish_tool_calls`, `finish_missing`, …), checked before the refusal and identifier rules, as the hosted route
    does. A reply that reports no ending is not stored either (`finish_missing`).
  - **`sulci.llm` helpers** (`anthropic`, `openai`, `gemini`): the answer carries the response's ending; a response that
    reports none is not stored.
  - **`Cache.set` / `cached_call`**: a response made by `sulci.with_usage(text, usage, finish=...)` that did not end
    normally is not stored. With `session_id` its conversation turn is still recorded, like a follow-up's; on the
    managed backend nothing is sent. A plain `str`, or `with_usage` without `finish=`, is stored as before.
    Observe mode (`Cache(observe=True)`, `sulci-proxy --observe` through the helpers or `Cache`) reports such answers
    under *Not cacheable, by reason* as `not_stored` / `finish_length`; an observed would-be hit stays `paired`.
  - **`SulciLiteLLMCache`**: from the response's `finish_reason` (LiteLLM translates every provider's ending to it, and
    hands `set_cache` a response carrying it: measured on litellm 1.96.2). A response without one is not stored; a
    plain-string value, which is not a response, is stored as before.
  - **`SulciCache` (LangChain)** and **`SulciCacheLLM` (LlamaIndex)**: from the message's `response_metadata` /
    `generation_info`, or the response's `raw` / `additional_kwargs` (OpenAI, Anthropic, Gemini, and Ollama's
    `done_reason`). A wrapped LLM that reports no ending is stored as before, since many local LLMs report none.
- **Entries already stored are not touched.** A cache written by 1.11.0 or earlier may hold cut-off answers, and no
  entry records how its answer ended, so they cannot be found. They expire with the cache's TTL (24 hours by default;
  on Sulci Cloud the deployment's). If you ran with a small `max_tokens`, `Cache.clear()` (or a fresh `--db-path` for
  `sulci-proxy`) removes them now.
- The token limit is still not part of the scope (`sulci.chat_rules._NOT_SETTINGS`, unchanged): a finished short
  answer can be served to a request that allowed a longer one.

### Added

- **`sulci.with_usage(text, usage, *, finish=None)`**: `finish` is the provider's own ending, or the response object
  itself. `UsageText.finish` carries it.
- **`cached_call(...)["stored"]`** on a miss: `True` when the answer became an entry, `False` when it did not (a
  follow-up in a session, or an answer the model did not finish), `None` when it cannot be told (the managed backend,
  where the gateway decides, or a `Cache` subclass whose own `set` runs). A hit has no `"stored"` key.
- **`sulci.chat_rules.normal_finish`, `finish_of`, `finish_blocks`**, the `ANTHROPIC_STOP_REASONS` table, and
  `FINISH_MISSING`. `tests/test_chat_rules_parity.py` holds the table to the gateway's (`tests/fixtures/
  finish_reason_parity.json`, read from sulci-platform `2b09407`'s source).
- `tests/test_finish_reason.py` (64): the rule, every store path end to end (proxy, `Cache`, helpers, managed backend,
  LiteLLM including a real `litellm.completion`, LangChain, LlamaIndex), and the walk's scenario through an observed
  proxy and an observed `Cache`, each with a control that makes the same pair a hit when the answer is finished. On
  1.11.0, 53 of the 64 fail; the 11 that pass are the controls. A `Finish reason` step in `tests.yml`, every leg.
- Test doubles now carry the ending real responses carry: `tests/test_llm_helpers.py`'s fake Anthropic, OpenAI and
  Gemini clients (`end_turn`, `stop`, `STOP`), and the hand-built LiteLLM responses in `test_integrations_litellm.py`,
  `test_litellm_chat_rules.py` and `test_usage_integrations.py` (`"finish_reason": "stop"`, as LiteLLM's own).

### Also in this release (oss-0089, merged before it)

- **`examples/editors/`: try Sulci from VS Code, VS Code-based editors and JetBrains IDEs** (oss-0089). VS Code
  `tasks.json` / `launch.json` that start `sulci-proxy --observe` on `127.0.0.1:8787` before the app and point
  `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` at it, plus tasks for `python -m sulci.observe` status, rate, report,
  summary (for the dashboard's import) and forget; `sulci-mcp` configs for `.vscode/mcp.json` and the portable
  `.mcp.json`; a guide covering JetBrains run configurations and what the proxy skips (streams, tools, follow-ups,
  the Responses API). Docs and examples only: no library behaviour changes.
- `tests/test_editor_examples.py` (12): every file is strict JSON; every proxy and MCP invocation is accepted by
  the real parser, abbreviations refused; every observe task runs on a real observe file; the launch
  configurations point at the proxy task's port; the background task waits on lines uvicorn prints; the proxy stays
  on 127.0.0.1. The parser checks skip without fastapi / mcp / uvicorn (3.9). A new `Editor examples` step in
  `tests.yml`, every leg.

- **The module docstrings of `sulci.proxy` and `sulci.integrations.mcp_server` said `pip install "sulci[proxy]"` /
  `"sulci[mcp]"`.** Those extras don't bring the local embedder the default `sqlite` backend loads, so the proxy
  and the MCP server built that way stop with `sentence-transformers not found` (both measured 2026-12-13). They now say
  `"sulci[sqlite,proxy]"` / `"sulci[sqlite,mcp]"`, as the README always has.

## [1.11.0] — 2026-12-13 — the LiteLLM and LangChain adapters keep system prompts, conversations and users apart

A minor release with a **behaviour change**: `SulciLiteLLMCache` and `SulciCache` (LangChain chat models) now apply the
rules Sulci Cloud's chat completions route applies on the server, as `sulci-proxy` and the LlamaIndex adapter do since
1.10.0. They cache less in conversations and across system prompts, by design, and the LiteLLM adapter's default now
caches sync calls at all. No public name changed (`docs/API-SURFACE.md`: only the version banner moved). oss-0088.

### Fixed

- **The LiteLLM adapter's default never served a sync call.** LiteLLM hands a cache backend's sync lookup only
  `messages`, `input` and `metadata` (`Cache._get_safe_cache_lookup_kwargs`, litellm 1.96.2 and 1.113.4), but the store
  every kwarg. With `namespace_by_model=True` (the default) the adapter stored under the model and looked up under
  nothing, so a sync `litellm.completion` was never answered from the cache (reproduced end to end with
  `mock_response`); async calls were. The adapter's tests passed `model=` to `get_cache` directly, a call LiteLLM never
  makes, and its end-to-end tests ran with `namespace_by_model=False`. The model now comes from
  `metadata={"sulci_model": ...}`, which both sides see; a call without it shares across models and the adapter says
  so once per process (`namespace_by_model=False` silences it). Entries stored by 1.10.0 under a model are not reached.

### Changed

- **`SulciLiteLLMCache` (chat calls, `messages`)** applies `sulci.chat_rules`. Until 1.11.0 it embedded every
  message's content joined, the system prompt included, so with MiniLM one question under two users' system prompts
  scored 0.88-0.97 (M1, 2026-12-13) and Alice's answer was served to Bob. Now:
  - **only a conversation's first question** is looked up or stored, and the key is that question; with
    `metadata={"sulci_session_id": ...}` the library's session rules apply instead;
  - follow-up words, questions about one record or right now, personal details anywhere in the request, offered
    tools, `n` > 1 and streams never touch the cache (tools, `n` and `stream` are checked at store: LiteLLM's sync
    lookup does not see them);
  - **the system prompt is part of the scope** (a fingerprint in the `tenant_id`, from the messages, which both sides
    see); on `backend="sulci"`, which cannot take it into the key, such a call is not cached;
  - tool calls, refusals, answers naming other identifiers than the question and answers carrying personal details are
    never stored, and a hit naming other identifiers is turned away.
  The Responses-API / embeddings `input` path keeps 1.10.0's behaviour. Single-question calls with no system prompt
  keep their key.
- **`SulciCache` (LangChain chat models)** applies the same rules. A chat model hands the cache
  `langchain_core.load.dumps(messages)`; the adapter reads the messages back, keys on the first question, puts the
  system prompt in the scope and treats a model bound to tools (`llm_string`'s `tools`) as offering tools. A plain
  prompt (a completion LLM) keeps its key. Every chat-model entry stored by 1.10.0 is keyed on the JSON and is not
  reached. Subclasses that override `lookup` (as `examples/langchain_example.py` does) are untouched.
- `tests/test_integrations_litellm.py`: `test_namespace_by_model_keeps_models_apart` uses `metadata={"sulci_model"}`;
  `test_unserialisable_value_is_dropped_not_raised` stores a chat answer beside the unencodable field.
  `tests/test_usage_integrations.py`: a streamed LiteLLM call and one with `n` > 1 are now not stored at all
  (`test_litellm_a_streamed_call_is_not_cached`, `test_litellm_more_than_one_choice_is_not_cached`), as the proxy's since
  1.10.0; before, they were stored without token counts.

### Added

- **`metadata={"sulci_user_id": ...}`** on the LiteLLM adapter: one end user's answers. An adapter-built `Cache` is now
  `personalized=True`; a call without it uses the shared scope as before. With an injected `Cache` that is not
  personalized, such a call is not cached (said once) rather than shared.
- **`metadata={"sulci_model": ...}`** on the LiteLLM adapter: keeps models apart with `namespace_by_model=True`.
- `tests/test_litellm_chat_rules.py` (11) and `tests/test_langchain_chat_rules.py` (8): system prompts, conversations,
  first questions, records/tools/refusals, the identifier guard, users, the managed backend, the model scope, and end
  to end through `litellm.completion` and a LangChain chat model. On 1.10.0's adapters 15 of the 19 fail.

## [1.10.0] — 2026-12-13 — `sulci-proxy` and the LlamaIndex chat adapter keep conversations and users apart

A minor release with a **behaviour change**: `sulci-proxy` and `SulciCacheLLM.chat` now apply the rules Sulci Cloud's
chat completions route applies on the server, so they cache less, by design. Every request they now refuse to cache
could be served a wrong answer before. No public name changed (`docs/API-SURFACE.md`: only the version banner moved).
The entries below are oss-0086's and oss-0085's.

### Changed

- **`sulci-proxy` no longer serves another conversation's or another user's answer** (oss-0086). Until 1.10.0 the proxy
  keyed a request on its last user message alone, and the 1.1.1 follow-up rule ran only when `x-sulci-session-id` was
  sent. A chat app that only set a base URL sends the whole conversation and no header, so "How do I fix it?" in one
  conversation was served the answer stored for another, and "What is my account balance?" under Bob's system prompt
  was served Alice's (reproduced 2026-12-13). The proxy now applies `sulci.chat_rules`:
  - **only a conversation's first question** is looked up or stored: a request carrying earlier turns is forwarded
    and not stored (`miss-followup`, `x-sulci-reason: not_first_turn`). This also fixes a tool loop's final answer
    being stored under the original question (F1 of 2026-10-30): the request after a tool call carries the tool's turn;
  - **follow-up words** ("it", "that", "what about"…), **questions about one record or right now**, **personal
    details** (an email address, phone or card number) anywhere in the request, **requests offering tools** and requests for more than one
    choice (`n` > 1; before, one choice was stored) never touch the cache (`miss-followup` or `bypass`, with the reason);
  - **the system prompt and answer-shaping settings** (`response_format`, `stop`, any field not on the ignore-list;
    not `temperature`, `top_p`, `seed`, `user`, `metadata` or `max_tokens`) are part of the scope (F2 of 2026-10-30):
    `tenant::model::fp<16 hex>` on a local backend. A request with neither keeps its 1.9.0 key, so an existing cache
    keeps serving plain single-turn traffic. On `--backend sulci`, which refuses `tenant_id`, such a request is not
    cached (`bypass`, `fingerprint_on_managed`); use Sulci Cloud's chat completions route for those apps;
  - **refusals, answers naming other identifiers than the question, and answers carrying personal details** are never
    stored (`miss-uncacheable`), and a hit naming other identifiers is turned away (B8's identifier guard: an E42
    answer never answers E24);
  - with **`x-sulci-session-id`** the library's session rules apply instead of the first-question rule (lookups blended
    with the conversation; no answer stored after its first turn), and every other rule still applies;
    `x-sulci-standalone: true` lifts the first-question and follow-up-word rules only.
- **`SulciCacheLLM.chat` (LlamaIndex) applies the same rules** (oss-0086): it keyed on the last user message too.
  A chat the rules turn away goes to the wrapped LLM untouched; the system prompt becomes a `tenant_id` scope on a local
  backend, and a chat with a system prompt is not cached on the managed backend.
  `test_integrations_llamaindex.py`'s `test_uses_last_user_message_as_key`, which asserted 1.9.0's sharing across
  system prompts, is now `test_system_prompt_is_part_of_the_key`.
  The new `tests/test_llamaindex_chat_rules.py` skips itself below Python 3.10, as that file does (oss-0087): on 3.9
  llama-index-core's dependency `banks` fails at import with a `TypeError`, and the release gate's 3.9 job collects
  `tests/` whole.

### Added

- **`x-sulci-user-id`** on `sulci-proxy`: one end user's answers. A proxy-built `Cache` is now `personalized=True`; a
  request without the header uses the shared scope exactly as before. An injected `Cache` that is not personalized
  answers the header with 400 (`refused`, `sulci_user_unsupported`) rather than ignoring it. Works on `--backend sulci`.
- **`x-sulci-reason`** on every proxy response that skipped the cache: `not_first_turn`, `followup_words`,
  `record_or_now`, `email`, `card_number`, `phone`, `context_email`…, `tools`, `fingerprint_on_managed`, `refusal`,
  `identifier_guard`, `answer_email`…, `context_dependent`.
- **`sulci.chat_rules`**: the hosted route's rules (`classify`, `router_blocks`, `personal_details`, `ids`,
  `answer_allowed`, `followup_words`, `is_refusal`, `request_shape`, `scope_fingerprint`). Its patterns are the
  gateway's; `tests/test_chat_rules_parity.py` holds them equal, string for string, on the 6,494-string corpus the
  Salesforce package is already held to (`tests/fixtures/chat_rules_parity.json`).
- `examples/isolation_scenarios.py` gains scenario 6: a chat app that sends no headers, through the proxy.

### Documentation

- **The Quickstart says who shares answers** (oss-0085). A reader following the Quickstart built a shared cache and
  learned only ~350 lines later that `user_id` is ignored unless `personalized=True`, so an answer about one person's
  account could be served to someone else. A "Per-user answers?" note now follows the first example: on Sulci Cloud the
  cache is the whole Sulci account (every API key on it), self-hosted it is the store (divided by `tenant_id`), and per
  person takes `Cache(personalized=True)` with `user_id` on every call; a `session_id` doesn't keep answers apart.
  Raised by a reader on Bluesky.
- **`examples/isolation_scenarios.py`** runs five scenarios (the defaults, per customer, several businesses in one
  store, conversations, erasure) and asserts each promise; `tests/test_isolation_scenarios_example.py` runs it offline
  in CI, and `scripts/run_examples.py` with the real model.
- **`sulci-proxy` warning.** The proxy looks a request up by its last user message alone and the system prompt is not
  in the key, so a chat app that sends no `x-sulci-session-id` can be served another conversation's follow-up answer,
  and without a per-user scope another user's answer. The README now says to send both headers, or to use Sulci
  Cloud's chat completions route from an app that can only set a base URL and a key. No behaviour changes here.
  Superseded in this release by oss-0086's rules (above): the README now describes what the proxy caches.
- `docs/multi_tenancy_and_isolation.md`: the managed gateway isolates by the Sulci account behind the API key, not
  "by API key only".

## [1.9.0] — 2026-12-10 — `SULCI_MACHINE_ID`: one deployment identity across container restarts

A minor release: a new environment variable sets the machine id that the telemetry fingerprint is built from; no
public name was added or changed, so `Cache`, `sulci-proxy`, observe mode and the integrations are unchanged, and a
1.8.0 setup sends the same fingerprint unless `SULCI_MACHINE_ID` is set or its home directory can't be written. The
entries below are oss-0084's and oss-0083's (PR #228). No release candidate: both change telemetry or documentation
only, and oss-0084 was checked with every CI test step before it merged. Sulci Cloud's Deployments page (gateway
1.9.0) pins this release.

### Added

- **`SULCI_MACHINE_ID` keeps one deployment identity across restarts** (oss-0084). The per-deployment fingerprint is a
  hash of a machine id and the cache's settings, and the machine id was a `uuid4` kept in `~/.sulci/config`. A
  container whose home directory doesn't survive a restart made a new one at every start, so a new row on the
  Deployments page each time (223 in seven days on one account). When `SULCI_MACHINE_ID` is set (trimmed; up to 128
  characters of `A-Z a-z 0-9 . _ : -`; blank counts as unset), it is the machine id, used verbatim where the uuid
  would be, and `~/.sulci/config` is neither read nor written for it. Setting it to the `machine_id` already in
  `~/.sulci/config` keeps that fingerprint. An invalid value is ignored with one WARNING per process on the `sulci`
  logger, giving the reason and the length; the value is never logged or sent, only the 24-character fingerprint, in
  the same eight-field payload. Set one value per logical deployment (README, *Telemetry and privacy*). Tests:
  `tests/test_machine_id_env.py`, in CI's Telemetry step.

### Fixed

- **A home directory that can't be written no longer makes a new fingerprint every 30 seconds** (oss-0084).
  `get_machine_id()` made a new `uuid4` at every call when it could not save it, and the telemetry flush calls it
  every 30 seconds, so a read-only home sent a new fingerprint with every flush, not one per process as its docstring
  said. The id it generates is now kept for the life of the process, and the save is retried on the next call. A
  config written meanwhile by another process still wins.

### Documentation

- **Sulci Cloud's defaults are 0.85** (oss-0083). Since 2026-12-07 the managed gateway defaults to 0.85 for plain
  lookups and for lookups that blended history (sulci-platform 0662); it was 0.65 and 0.80. The docstrings of `Cache`,
  `Cache.get`, the LangChain and LlamaIndex adapters, the README, `docs/API-SURFACE.md` and
  `docs/context-threshold.md` say so. The adapters' and the README's LlamaIndex examples use 0.85 instead of 0.75, and
  the LangChain example of another threshold is a stricter 0.90. No code changed.

## [1.8.0] — 2026-12-04 — Cache warming (`Cache.set_many`, `sulci-warm`), and Qdrant stores that replace

1.8.0rc1, released, with one change after the release candidate: the `proxy` and `all` extras cap `opentelemetry-api`
below 1.46.0 (oss-0082, below), because OpenTelemetry 1.46.0, published the same day, breaks FastAPI's request
telemetry and so `sulci-proxy`. No library code changed after the release candidate: the `sulci/` package is the
one 1.8.0rc1 shipped, and the entries under `[1.8.0rc1]` are this release's too. The wheel published as 1.8.0rc1 was
checked on 2026-12-04 against the repository (its `sulci/` package identical to the tagged tree's), then installed from
PyPI into a fresh environment on macOS (Python 3.12) and run with the real embedder (all-MiniLM-L6-v2): a FAQ of 8
warmed in one `set_many` call on SQLite and on Qdrant and all 8 questions were served; on Qdrant, re-warming an edited
answer replaced it (8 points before and after) and a repeated `set` added none; the same question twice in one call
kept the last; one bad item refused the whole call, naming its index, with nothing stored; `AsyncCache.aset_many`
stored the FAQ; `sulci-warm` stored a JSONL file where a `Cache` on the same path then served it, read a CSV, stored
nothing on `--dry-run` and refused a bad line by its number; and `set_many` on the managed backend raised
`WarmUnavailableError` against Sulci Cloud, whose `POST /v1/cache/warm` is not live yet.

### Fixed

- **`sulci-proxy` works on a fresh install again: `opentelemetry-api` is capped below 1.46.0** (oss-0082).
  FastAPI 0.165 requires `opentelemetry-api`, and its request telemetry calls `get_logger()` with arguments that
  OpenTelemetry 1.46.0 (published 2026-12-04) no longer takes, so every request through `sulci-proxy` raised
  `TypeError` on any environment that installed both. The `proxy` and `all` extras now carry
  `opentelemetry-api<1.46.0`, beside the existing `litellm<1.97.0` cap; both are lifted together once upstream releases
  work together. An environment that already has 1.46.0 needs `pip install "opentelemetry-api<1.46"` (or a reinstall
  of `sulci[proxy]`). Tests: `tests/test_dependency_caps.py`, in CI's Caching proxy step.

## [1.8.0rc1] — 2026-12-04 — Release candidate: cache warming (`Cache.set_many`, `sulci-warm`), and Qdrant stores that replace

A minor release: `Cache.set_many`, `AsyncCache.aset_many`, the `sulci.warm` module and the `sulci-warm` console script
are new, and nothing existing was removed or renamed. One behaviour changes: on Qdrant (and so on Sulci Cloud, once
its gateway pins this release) storing the same question again in the same scope replaces its entry instead of adding
a second one, as the `Backend` protocol always said. The entries below are oss-0079's (PR #223). Sulci Cloud's
`POST /v1/cache/warm`, which `set_many` calls on the managed backend, is not live yet: until it is, `set_many` there
raises `WarmUnavailableError` and stores nothing.

### Added

- **Cache warming: `Cache.set_many`, `AsyncCache.aset_many` and `sulci-warm`** (oss-0079). Fill the cache from a FAQ
  before anyone asks. `set_many(items, *, tenant_id, user_id, ttl_seconds, plan, batch_size)` takes mappings
  `{query, response, metadata?, variant?, usage?}` and returns a `sulci.warm.WarmResult` (`stored`, `failed` as
  `(index, reason)`, `duplicates`). Decided in sulci-platform `docs/rfcs/cache-warming-design.md` (2026-12-04):
  - every item is checked first, with `set`'s rules, and one bad item refuses the call, naming its index, before
    anything is embedded or stored; a store that fails afterwards is reported against its item, never swallowed;
  - a warmed entry is standalone (no session), in one scope per call; `user_id` without `personalized=True` is a
    `ValueError`, where `set` drops it silently;
  - re-warming the same question replaces its entry; the same question twice in one call keeps the last;
  - `ttl_seconds` defaults to the Cache's own (self-hosted); no token counts unless an item carries real `usage`;
  - a backend that declares `SUPPORTS_STORE_MANY` (Qdrant, SQLite) gets one `store_many` call per batch (optional,
    **not** added to the `Backend` protocol); any other backend gets `store` per entry. In observe mode the entries
    are stored and nothing is recorded (warming is not traffic);
  - on the managed backend (`backend="sulci"`) it sends `POST /v1/cache/warm` in chunks of at most 100 items and about
    1.8 MB, and reports what the gateway stored. A gateway without the route raises `sulci.warm.WarmUnavailableError`;
    there is no fallback to `/v1/cache/set`, whose fire-and-forget writes past 100 per 10 s are lost without a word.
    `tenant_id`, `ttl_seconds` and `variant` are `TypeError` there;
  - **`sulci-warm FILE`** (also `python -m sulci.warm`): JSONL (`{query, response, metadata?, variant?, usage?}` per
    line) or CSV with a `query,response` header; `--dry-run`; exit 0 all stored, 1 some failed (listed by line), 2
    refused (nothing stored). Use the same `--backend`, `--db-path` and `--embedding-model` as your application.
  Tests: `tests/test_warm.py` (74), in CI's new Cache warming step.

### Changed

- **Qdrant: storing the same question again replaces its entry** (oss-0079). `QdrantBackend.store` gave every entry a
  random point id, so a second store of the same question in the same scope added a second entry, and both matched the
  question exactly, which the `Backend` protocol's "insert or replace" rules out. The point id is now derived from the
  scope, the key and the variant (`QdrantBackend.point_id`), so `set` and `set_many` replace. Entries stored before
  stay until they expire or are cleared. The managed gateway's Qdrant store inherits this when it pins this release.
  FAISS and Milvus still add a second entry (a replace there is not designed yet).
- **SQLite: a replaced entry takes its new metadata** (oss-0079). The upsert replaced the response, the vector and the
  expiry and kept the old metadata.

## [1.7.0] — 2026-12-03 — `SULCI_TELEMETRY=0`, and telemetry failures you can see

A minor release: a new environment variable turns telemetry off; no public name was added or changed, so `Cache`,
`sulci-proxy`, observe mode and the integrations are unchanged and a 1.6.0 setup behaves the same unless
`SULCI_TELEMETRY` is set or `SULCI_GATEWAY` is blank. The entries below are oss-0077's (PR #221) and oss-0076's
(PR #220). No release candidate (the owner's choice): both change telemetry only, and each was checked with the whole
suite before it merged.

### Added

- **`SULCI_TELEMETRY=0` turns telemetry off** (oss-0077). Until now the only off switch was in code (`telemetry=False` on
  `sulci.connect()` or `Cache()`), and the variable was read nowhere. `SULCI_TELEMETRY` set to `0`, `false`, `off` or
  `no` (trimmed, any case) now turns telemetry off for the process. **Off always wins:** either the variable or
  `telemetry=False` is enough, and the variable never turns telemetry on (any other value, including `1`, leaves the
  code's choice alone). It's read at each `connect()`, so `Cache()`'s auto-connect respects it too; the key is still
  resolved and used by the managed cache. An INFO line on the `sulci` logger says why telemetry is off. Tests:
  `tests/test_telemetry_env_off.py`, in CI's Telemetry step.

### Fixed

- **An empty `SULCI_GATEWAY` counts as unset for telemetry** (oss-0076). `sulci/__init__.py` read the variable with a
  default, so a set-but-empty value (a CI job writing `SULCI_GATEWAY: ${{ vars.SULCI_GATEWAY }}` with the variable
  undefined) made the telemetry URL the relative `/v1/telemetry`: every post raised and was dropped, while the cache
  calls, which the cloud backend already sent to `https://api.sulci.io` on a blank value, carried on. Found as Demo 4B's
  D1 (2026-11-28): the dashboard's Audit feed stayed empty with nothing to say why. A blank or whitespace value now falls
  back to `https://api.sulci.io`, and a padded one is trimmed.

### Changed

- **A failed telemetry post is logged once** (oss-0076). `_post` still never raises, but a failure (an exception, or an
  HTTP status of 400 or above, which `httpx` doesn't raise on) now logs one WARNING on the `sulci` logger naming the URL
  and the reason (`HTTP 422`, `ConnectError`), never the key or the payload, and how to turn telemetry off; later
  failures go to DEBUG until a post succeeds, after which the next failure is logged again.
- Tests: `tests/test_telemetry_post_failures.py` (12), in CI's Telemetry step.

## [1.6.0] — 2026-11-22 — Observe mode's review offers exact repeats last

1.6.0rc1, released: no library code changed after the release candidate, so the entry below is this release's. The
wheel published as 1.6.0rc1 was checked on 2026-11-22 against the repository (its `sulci/` package identical to the
tagged tree's), then installed from PyPI into a fresh environment on macOS (Python 3.12) and run with the real embedder
(all-MiniLM-L6-v2): in observe mode all 15 calls went to the LLM and none was served; 10 review pairs were kept, 5
rewordings and 5 exact repeats; `rate` offered the 5 rewordings first and the 5 exact repeats last, tagged;
`export-pairs` marked the exact repeats in its `exact_repeat` column and wrote them last; the summary file carried
`exact_repeats` and `rated_exact_repeats` in every sweep row and `exact_repeats` under `pairs`, and none of the
questions' or answers' words; and the report counted the exact repeats.

## [1.6.0rc1] — 2026-11-22 — Release candidate: observe mode's review offers exact repeats last

A minor release: three new names in `sulci.observe`; `Cache`, `sulci-proxy` and the integrations are unchanged, and a
1.5.0 summary file still imports. The entry below is oss-0073's (PR #217).

### Changed

- **Observe mode: exact repeats in the review** (oss-0073). An *exact repeat* is a would-be hit at similarity 0.9995 or
  above: the same question asked again. In the 1.5.0rc1 live check, 6 of the 10 pairs offered for rating were exact
  repeats, which spent reviewers' time where the answer is least in doubt. Exact repeats are still rated and still
  count in the wrong-hit bound, since an answer about the time or about one person can be wrong on a repeat too, but:
  - `python -m sulci.observe rate` offers rewordings first and exact repeats last, marked *exact repeat*;
  - `export-pairs` writes them last, with a new `exact_repeat` column (`import-ratings` reads the file as before);
  - the report counts them beside the would-be hits and the rated pairs, and says how many kept pairs are exact
    repeats;
  - the summary (`run.json`, still `sulci-observe-summary/1`) adds `exact_repeats` and `rated_exact_repeats` to each
    sweep row and `exact_repeats` to `pairs`. Sulci Cloud's Savings preview imports them (sulci-platform 0561); a
    1.5.0 file still imports;
  - they hold at most a quarter of the kept pairs (`REPEAT_CAP`, their own random sample), and when the file is full
    a new rewording takes an unrated exact repeat's place.

  New names in `sulci.observe`: `EXACT_REPEAT`, `REPEAT_CAP`, `is_exact_repeat()`. No change to `Cache`.

## [1.5.0] — 2026-11-17 — Observe mode (`Cache(observe=True)`, `sulci.observe`, `sulci-proxy --observe`)

1.5.0rc1, released: no library code changed after the release candidate, so the entries below are this release's.
The wheel published as 1.5.0rc1 was checked on 2026-11-17 against the repository (its `sulci/` package identical to
the tagged tree's), then installed from PyPI into a fresh environment on macOS and run with the real embedder
(all-MiniLM-L6-v2): `cached_call` in observe mode sent all 19 calls to the LLM and served none, recorded 10
would-be hits at 0.85 (12 at 0.75) with their token counts and review pairs, in a file readable by its owner only;
`sulci-proxy --observe`, run as its own process, forwarded every request and answered `x-sulci-observe: would-miss`,
then `would-hit`; the summary file held none of the questions' or answers' words; and `observe=True` was refused on
the managed backend.

## [1.5.0rc1] — 2026-11-17 — Release candidate: observe mode (`Cache(observe=True)`, `sulci.observe`, `sulci-proxy --observe`)

A minor release: two new constructor arguments, a new module and two new proxy options; every default is unchanged,
and a Cache built without `observe=True` behaves exactly as in 1.4.0. The entries below are oss-0070's (PR #214) and
oss-0069's (PR #213). Observe mode is for self-hosted backends; on Sulci Cloud the same measurement is a key
setting in the dashboard.

### Added

- **Observe mode: measure what the cache would serve, serving nothing** (`Cache(observe=True)`, `AsyncCache`, the
  integrations, `sulci-proxy --observe`). Every lookup runs and is then turned away, so every call is a miss and your
  LLM answers it; what the cache would have served is recorded in one local SQLite file (`observe_path=`, default
  `./sulci_observe.db`, created readable by its owner only). Nothing is sent anywhere. A would-be hit's following
  `set` stores nothing, as after a live hit, and completes a review pair (the question, the cached answer, the fresh
  answer: at similarity 0.80 or above, at most 400, a uniform sample). `delete_user` and `clear` erase the pairs.
  `python -m sulci.observe` (also `sulci-observe`): `rate` (blind), `report` (hit rate at 0.75-0.95, requests and
  tokens saved, people's ratings with a Wilson 95% bound), `summary` (the same numbers as JSON, no text and no
  hashes), `forget`. `TypeError` on `backend="sulci"`, where the key's Observe mode in the dashboard does this. See
  `docs/observe.md` (oss-0070).

### Changed (docs and tests only; no code change)

- **This repository no longer names the managed platform's internal test environment.** `LOCAL_SETUP.md` points
  development runs at a local gateway (`SULCI_GATEWAY=http://localhost:8000`) or a test gateway Sulci has given you;
  comments in `sulci/__init__.py` and `sulci/backends/cloud.py` say "test or local-dev gateway"; tests use example
  hosts (`gateway.example.test`, `gateway.example.com`); past entries below say "its test deployment". Mentions of a
  user's own pre-production environment (the README's and ADR 0001's `telemetry=False` advice) stay. New
  `tests/test_no_internal_environment_names.py`, run by CI on every change, fails on a new mention (oss-0068).
- **The managed backend's partition is named as the Sulci account behind the API key everywhere** (`sulci/proxy/app.py`'s design note 6 and a comment, a comment in `sulci/integrations/mcp_server.py`): every key on one account shares its cache. Wording only. oss-0061's guard test now also matches the inverted phrasing it missed (oss-0069).

## [1.4.0] — 2026-11-09 — `variant=`, `accept=` and `record_hit=` on `Cache.get` / `set`

1.4.0rc1, released: no library code changed after the release candidate, so the entries below are this release's.
The managed platform ran 1.4.0rc1 on its test deployment first (sulci-platform 0456-b, `72423fb`): the gateway's whole suite with
the real library, then a live check of its hosted chat endpoint against OpenAI and Anthropic on 2026-11-09 (a stored
miss, then a hit, for each provider; follow-ups, personal details and streams forwarded uncached; one billed unit per
call).

### ⚠️ Upgrade note — Qdrant strict mode: measured, the index is required

The candidate's note below said it was not yet measured whether strict mode refuses the new `is_empty` condition on
an unindexed `sulci_variant`. **It does.** On 2026-11-09 sulci-platform 0456-a asked both of its strict-mode
collections (`unindexed_filtering_retrieve: false`) for a plain lookup's filter before adding the index: both answered
`400 Index required but not found for "sulci_variant"`; with a keyword index on the field, `200`. So on a strict-mode
collection, **create the keyword payload index on `sulci_variant` before upgrading**, or every lookup fails:

```python
client.create_payload_index("sulci", field_name="sulci_variant", field_schema="keyword")   # QdrantBackend.COLLECTION
```

A collection without strict mode (the library's own auto-created collection, local and embedded Qdrant) is not
affected.

## [1.4.0rc1] — 2026-11-08 — Release candidate: `variant=`, `accept=` and `record_hit=` on `Cache.get` / `set`

The managed platform runs this release candidate on its test deployment (sulci-platform 0456, which pins it exactly and is the
first caller of all three) before 1.4.0. A minor release: new keyword arguments, every default unchanged. The
entries below are oss-0064's (`e9c07e0`, PR #208) and oss-0065's (PR #209).

### ⚠️ Upgrade note — Qdrant collections that run strict mode

From this release every Qdrant lookup made **without** a `variant` carries an `is_empty` condition on the payload
field `sulci_variant`, so that entries stored with a variant are never returned to it (oss-0064). A collection that
runs Qdrant **strict mode** with `unindexed_filtering_retrieve: false` (Qdrant Cloud's default) refuses a filter on
a field that has no payload index. ⚠️ Not yet measured whether strict mode refuses an `is_empty` condition this way;
sulci-platform measures it on its test collection with this candidate before 1.4.0. **Until that is settled, on a
strict-mode collection create a keyword payload index on `sulci_variant` before upgrading**:

```python
client.create_payload_index("sulci", field_name="sulci_variant", field_schema="keyword")   # QdrantBackend.COLLECTION
```

Without it, if strict mode refuses the condition, every lookup fails. A collection without strict mode (the
library's own auto-created collection, local and embedded Qdrant) is not affected.

### Added

- **`record_hit=` on `Cache.get` and `AsyncCache.aget` / `get` (oss-0065).** Default `True`, as since 1.1.1: a hit in a
  session is recorded as that conversation's newest turn. `False` records no turn for the hit; the hit is still
  returned, counted and emitted. It existed privately (`_get(record_hit=False)`, oss-0049, for the MCP
  `cache_lookup` tool, which now uses the public keyword).
  - It covers the hit only: `set(..., session_id=)` still records the turn (and trims to the window), so a caller
    that keeps its own history gives `set` no session, as the gateway does. With the built-in session store a lookup
    in a session still opens or refreshes the session's window, as every lookup there does; it adds no turn.
  - **Why it is public:** sulci-platform's gateway records every hit's turn itself, keeping up to 20 turns per
    session. Calling `get` with a session made the library record the same turn again and — because the session
    adapter trims to the looking-up `Cache`'s `context_window` when it appends — cut the conversation to that window
    (2 turns at the gateway's default). The gateway passes `record_hit=False` from its pin bump to 1.4.0 (0456).
  - A bool only (`TypeError` otherwise). `record_hit=False` raises `TypeError` on the managed backend, whose gateway
    records a hit's turn itself, rather than being accepted and ignored; the MCP tool does not pass it there.
  - Fixed with it: the MCP `cache_store` description said a lookup that hit leaves a turn in the session; since
    `cache_lookup` records nothing, it no longer says so, and it tells the agent to store a session's first question
    before its follow-ups.
- **`variant=` on `Cache.get` / `Cache.set`, and `accept=` on `Cache.get` (oss-0064).** Both are for the managed
  gateway's hosted chat endpoint (sulci-platform 0455), and both keep the rule that the billed hit or miss and the
  answer the caller gets are one decision, made in one place.
  - **`variant`** stores an entry so that only a lookup with the same variant returns it, and a lookup without one
    never does. It is a condition in the Qdrant search itself (`sulci_variant` must match, or must be empty), not
    a filter afterwards. The hosted endpoint passes a fingerprint of the request (system prompt, model and
    parameters), so an answer written for one app's system prompt is never served to another's, and never to a
    plain `/v1/cache/get`.
    - Only `QdrantBackend` supports it (`SUPPORTS_VARIANT = True`). Every other backend, and the managed backend,
      raises `TypeError` before anything is read or written, rather than ignoring it.
    - **`sulci_variant` is now a reserved metadata key** (`ValueError` on `set(metadata=...)`), so a writer cannot
      plant an entry that a variant lookup would return. A metadata key named `variant` is unaffected.
  - **`accept`** is `callable(response, similarity) -> bool`, run on a candidate hit before anything is recorded,
    counted or emitted. Anything but `True` turns the hit away, and an exception counts as a refusal (it is logged
    by type only). `get` then returns `(None, similarity, depth)`, counts a miss, records no session turn, and emits
    a `"miss"` event with `metadata={"refused": True}`.
    - This is for a guard that must look at the answer, such as the blueprints' identifier check (an E42 fix is
      not the answer to E24). With it, a hit nobody was served is never billed as one.
    - `TypeError` on the managed backend, whose gateway emits the event.
  - `AsyncCache` mirrors both (`aget`/`get`: `variant`, `accept`; `aset`/`set`: `variant`). `cached_call` takes
    neither.
  - **For subclasses of `QdrantBackend`:** a subclass that overrides `store`, `search` or `search_match`
    inherits the flag but not the variant condition, so `variant=` is refused on it (`TypeError`) until it
    declares `SUPPORTS_VARIANT = True` in its own body. The review reproduced the leak this prevents:
    sulci-platform's `ClockedQdrantBackend` has its own copy of the lookup, so a plain lookup there returned an
    entry stored with a variant. Plain calls (no `variant`) reach every backend exactly as before. sulci-platform
    0456 adds the variant condition to that copy before the gateway uses either option.
  - `accept` must return exactly `True` (`numpy.bool_(True)` is a refusal), and an async function is refused with
    `TypeError`. `QdrantBackend.store` refuses a variant that is not a non-empty string, for direct callers.
  - Known and documented: the session window is not keyed by variant, so in one session that spans variants,
    earlier turns blend into a lookup of another variant. No answer crosses variants, because the search condition
    still applies.

### Documentation

- **Context-aware means safe in conversations, not "follow-ups resolve correctly" (oss-0063).** The positioning set
  on 2026-11-06 keeps the headline ("context-aware semantic cache") and changes the promise under it: a follow-up
  never gets another conversation's answer. Measured on the Acme Service Desk evaluation (Sulci Cloud, MiniLM), a
  vague follow-up's blended similarity is 0.32–0.65, so at a careful threshold most are answered by the LLM. The
  `Cache` docstring now says what is guaranteed (a follow-up's answer is never stored, so never served to another
  conversation) and what is not (most vague follow-ups miss). `sulci/context.py`'s "Result" list no longer shows
  follow-ups returning Docker or billing fixes. The narration in `examples/context_aware.py`,
  `examples/context_aware_example.py`, `examples/llamaindex_example.py` (Round 2 and 3) and
  `examples/anthropic_example.py` says "looked up with the conversation", not "resolved". The README's context
  paragraph leads with the promise. `examples/context_aware.py` DEMO 3 printed another session's depth; it now
  doesn't. No library code change: `sulci/` is AST-equal once docstrings are stripped.

## [1.3.2] — 2026-11-06 — Messages and docs: on Sulci Cloud the account is the partition, not the API key

A patch release so the messages users see say how the managed backend isolates tenants. Every API key on one Sulci
account shares that account's cache; 1.0.1–1.3.1's refusals told users to "use one API key per tenant", which keeps
nobody apart. 1.3.2 says "use one Sulci account per tenant" (oss-0061, below), and calls the vector database Chroma
(oss-0060). What is refused, and when, is unchanged: the measured API surface is identical to 1.3.1's
(docs/API-SURFACE.md).

### Documentation

- **On the managed backend the Sulci account is the partition, not the API key (oss-0061).** Every API key on one
  account shares that account's cache, so the advice "use one API key per tenant" did not keep tenants apart. The
  `TypeError` for a `tenant_id` on `backend="sulci"`, `sulci-mcp`'s build refusal and managed instructions,
  `sulci-proxy`'s 400 for `x-sulci-tenant-id` and its per-model warning, and LiteLLM's `namespace_by_model` warning
  now say "one Sulci account per tenant" (or model, or project); so do the README's isolation rows,
  `docs/multi_tenancy_and_isolation.md` and `docs/API-SURFACE.md`. Message text only: what is refused, and when, is
  unchanged. `tests/test_managed_tenant_refused.py` pins the new wording and fails if the package advises a key per
  tenant again.
- **The vector database is called Chroma (oss-0060).** The README's install and backends tables,
  `docs/API-SURFACE.md`'s backends table, the module docstring of `sulci/core.py` (and its `db_path` line) and
  `sulci/backends/chroma.py`'s docstring said "ChromaDB"; the project's own name is Chroma, as sulci.io has said
  since 0393. The backend id `chroma`, the `chromadb` package and its import, and the `ImportError` text are
  unchanged. No code change.

## [1.3.1] — 2026-11-04 — Documentation: the configuration defaults the README and docstrings state

A documentation release, so the README and docstrings shown on PyPI say what 1.3.0 already does: unset
`context_window` is `None` (an explicit `0` on `backend="sulci"` turns off the account's default window of 2), and
the Sulci Cloud fallbacks are stated (oss-0057, below). No code change: the measured API surface is identical to
1.3.0's (docs/API-SURFACE.md).

### Documentation

- **Configuration defaults corrected against 1.3.0 (oss-0057).** README: the "Every parameter, at its default" block
  now reads `context_window = None` (was `0`, which on `backend="sulci"` sends 0 and turns off the tenant's default
  window of 2); the methods table gains `get(context_threshold=)`, `set(standalone=)` and
  `cached_call(standalone=, context_threshold=, **llm_kwargs)`, and its "measured at" sentence says 1.3.0. The
  constructor comments, the `Cache` docstring and `docs/API-SURFACE.md` now give the Sulci Cloud fallbacks
  (threshold 0.65, context window 2, context threshold 0.80), say `ttl_seconds` is sent but not honoured there
  (entries live 24 h), and that `session_ttl` applies only to the built-in session store (Sulci Cloud: 1 h after
  the last turn, last 20 turns). `docs/context-threshold.md`: the precedence list puts a per-call
  `context_threshold` first, and the *Remote transport* section, which still said the value had no effect on the
  cloud and that the tenant window defaulted to 0, now describes 0.10.2's behaviour. The LangChain and LlamaIndex
  adapter docstrings named `"sqlite"` as the default backend; it is `"chroma"`. No code change.

## [1.3.0] — 2026-11-03 — Token counts without writing `with_usage`: provider helpers, and the proxy and LiteLLM send them

One addition, below (oss-0053, #190):
- `sulci.llm`'s provider helpers return an answer carrying its token counts;
- `sulci-proxy` and `SulciLiteLLMCache` send each stored reply's counts on the managed backend, with no code change.

So the Sulci Cloud dashboard's Tokens Saved fills in without hand-written `with_usage`. Every token the avoided call
would have used is counted. Streams, tool calls and extra choices are never credited with a guess. Additive: nothing
that worked on 1.2.0 changes (docs/API-SURFACE.md: the measured surface is identical). One behaviour to know:
Anthropic `usage.iterations`, where present, is now summed, so `with_usage` and `set(usage=)` credit a multi-iteration
reply with all its tokens rather than the top-level part.

### Added — token counts without writing `with_usage` (oss-0053, #190)

- **`sulci.llm`: provider helpers.** `llm.anthropic(client, model, *, max_tokens=1024, system=None, **params)`,
  `llm.openai(client, model, *, system=None, **params)` and `llm.gemini(client, model, *, system=None, config=None,
  **params)` return a `cached_call`-ready function that calls your own sync client and returns
  `with_usage(text, usage)`. So every entry they produce is credited to the managed dashboard's Tokens Saved, and
  `cached_call` still returns plain text. Every token the avoided call would have used is counted (owner,
  2026-11-03): prompt-cache input as input, reasoning and thinking tokens as output. Refused, with the reason in the
  message:
  - `stream=True`: a stream's counts are never guessed (owner);
  - tool parameters, including Anthropic `mcp_servers` and Gemini `config.tools` /
    `config.automatic_function_calling`: a tool call is not an answer, and a tool loop's answer comes from several
    calls whose counts one response doesn't carry;
  - `n` / `candidate_count` > 1: one answer is cached, and its counts would include choices nobody receives again;
  - async clients (the coroutine is closed).

  A reply with no text, or one carrying a tool or server-tool block, raises `sulci.llm.NoTextError` (a
  `ValueError`), and nothing is cached. No provider SDK is imported by `sulci.llm`.
- **`sulci-proxy` sends the counts on `--backend sulci`.** A stored reply carries the upstream response's `usage`:
  OpenAI `prompt_tokens` / `completion_tokens`, or Anthropic `input_tokens` plus the prompt-cache counts /
  `output_tokens`. These are the whole call's counts, because a hit avoids the whole call. Not sent:
  - for streams (passed through uncached) or tool-call replies (never stored);
  - for more than one choice (`n` > 1): one is cached and served, so the call's counts would over-credit every hit;
  - to local backends (they store no counts; self-hosted Tokens Saved is sulci-platform #822);
  - when the counts can't be read (the reply is stored without them, with a warning).

  A subclass or instance-wrapped `set` that doesn't take `usage=` still stores, without counts.
- **`SulciLiteLLMCache` sends the counts on `backend="sulci"`.** They come from the response LiteLLM hands
  `set_cache`. LiteLLM normalises every provider to `prompt_tokens` / `completion_tokens`, with Anthropic's
  prompt-cache tokens already inside `prompt_tokens`, so they are counted once. Not sent for a streamed call
  (LiteLLM caches the assembled stream, and estimates its counts when the provider sent none), for `n` > 1, or for
  embeddings (cached by LiteLLM without a `usage`). Counts that can't be read are stored without them, warned once
  per adapter.
- **Anthropic `usage.iterations` is summed** (`sulci._usage`, so `with_usage` and `set(usage=)` too). A
  multi-iteration reply (server-side compaction, beta) reports each iteration there, and its top-level counts cover
  only part of the call. Input is the sum of each iteration's `input_tokens` plus both prompt-cache counts; output is
  the sum of its `output_tokens`, as LiteLLM's Anthropic transform does.
- `sulci._usage.accepts_usage(fn)`: whether a `set` takes `usage=`, shared by both integrations. It reads the
  wrapper's own signature (`follow_wrapped=False`), so a `functools.wraps(Cache.set)` wrapper with a narrower
  signature keeps storing, without counts.
- Independent review before cut: no blockers; its eight findings are all addressed. One is a documentation change
  only: a reply cut short by `max_tokens` or a content filter is cached as it is, as the proxy does.
- Not changed: telemetry's eight fields; the gateway (it has accepted `usage` since sulci-platform 0325); the hit
  envelope's zero usage; `sulci-mcp` (an agent's `cache_store` has no provider response to read counts from).

## [1.2.0] — 2026-11-01 — `standalone` through the proxy and integrations; the proxy keeps its headers to itself

A minor release: new options in `sulci-proxy`, LiteLLM, LlamaIndex and MCP (below), one privacy fix, and one visible
label change in the proxy. `Cache` / `AsyncCache` are unchanged (the public surface is identical to 1.1.1's).
**Upgrade note for `sulci-proxy` users:** a follow-up miss now reads `x-sulci-cache: miss-followup` (or
`miss-session-unavailable`) instead of `miss` on a self-hosted backend — a client that tests `== "miss"` should accept
`miss-*`; and the provider no longer receives `x-sulci-*` request headers.

Follow-up caching itself is unchanged from 1.1.1 (a follow-up is answered and recorded, not stored, unless
`standalone=True`). Two ways of caching follow-ups again were measured for this release and neither was adopted:
a context tag on the entry (no threshold separates near topics such as PostgreSQL / MySQL on all-MiniLM-L6-v2) and
rewriting the follow-up into a standalone question with a small model (safe, but it recovers 10–27 % of repeated
follow-ups for an extra model call on every follow-up).

### Added — `standalone` through the proxy and the integrations (oss-0051)

1.1.1 stores no follow-up (a miss after a session's first turn) unless `standalone=True`, and only `Cache.set` /
`cached_call` / `AsyncCache` could say so. Now every integration can:

- **`sulci-proxy`:** request header **`x-sulci-standalone: true`** (also `1` / `yes`; anything else is false) stores the
  reply even when `x-sulci-session-id` already holds a turn. A miss that was not stored now says why, on a self-hosted
  backend: **`x-sulci-cache: miss-followup`** (a follow-up) or **`miss-session-unavailable`** (the session store could
  not be read) instead of `miss`. The managed backend does not report its decision, so there it stays `miss`.
- **`sulci-proxy` no longer forwards its own headers upstream.** `x-sulci-tenant-id`, `x-sulci-session-id` and
  `x-sulci-standalone` (any `x-sulci-*`) went to OpenAI / Anthropic with every miss — an app's tenant and conversation
  ids sent to the provider. They are now stripped; the client's other headers (`Authorization` included) still go.
- **LiteLLM:** `metadata={"sulci_standalone": True}` beside `sulci_session_id` (only the boolean `True` counts).
- **LlamaIndex:** `complete(..., standalone=True)` / `chat(..., standalone=True)` (and the async forms, which delegate);
  the keyword is removed before the call reaches the wrapped LLM, as `session_id` is. The uncached streaming methods now
  remove both `session_id` and `standalone` too (they forwarded `session_id` to the wrapped LLM before).
- **MCP:** `cache_store` takes `standalone` (default false); its description tells the agent what a follow-up is and
  when to set it.
- **What a client may notice:** a proxy follow-up miss reads `miss-followup`, not `miss` (a client testing
  `== "miss"` should accept `miss-*`); the provider no longer receives `x-sulci-*` headers. `Cache` / `AsyncCache`
  signatures are unchanged. Internally `Cache._set(..., with_reason=True)` returns `(stored, reason)` and a
  `SulciSessionError` from `set` carries `.reason` — the gateway's `context_dependent` / `session_unavailable`.
- Tests: 15 across `test_proxy.py`, `test_integrations_litellm.py`, `test_integrations_mcp.py`,
  `test_integrations_llamaindex.py`; the 10 for the routes fail with the code reverted, and each proxy fix (labels,
  the error branch, the header strip, an instance-wrapped `set`) has a test that a mutant of it fails. Independent
  review: no blocker; its 2 should-fix and 5 notes taken.

## [1.1.1] — 2026-10-31 — A follow-up is not stored on self-hosted backends

A behaviour change on self-hosted backends, below (oss-0049): they now apply the managed gateway's follow-up rule, so a
vague follow-up's answer is no longer filed under its bare words and served to other conversations. No signature
changes (docs/API-SURFACE.md), hence a patch release, as 1.0.1. **Multi-turn apps will cache less:** a miss after a
session's first turn is answered and recorded, not stored — pass `standalone=True` for a follow-up your app has rewritten
into a self-contained question. The README changes below (oss-0048, oss-0049) reach PyPI with this release.

### Changed — a follow-up is not stored on self-hosted backends (oss-0049)

Self-hosted backends now apply the managed gateway's follow-up rule (0.10.2; `sulci-platform` routes/cache.py, item 158
decision D), all three parts of it:

- **A follow-up is recorded, not stored.** `Cache.set` with a `session_id` whose window already holds a turn — a set's
  or a hit's — and `standalone` not set records the turn and writes **no entry**. `cached_call`, `AsyncCache` and the
  integrations follow, since they store through `set`. `standalone=True` stores it, as on managed. The first question
  of a session, a `set` without `session_id`, and a `Cache` with `context_window=0` store exactly as before.
- **`get()` records a hit's turn** when it has a `session_id` (the gateway's `/cache/get` has since 0164). Code that
  calls `get()` then `set()` — `sulci-proxy`, the LiteLLM, LlamaIndex and MCP integrations, the FastAPI example —
  otherwise left a session whose first question HIT empty, and its follow-up was stored as a "first question".
  `cached_call` no longer records the hit itself (it now goes through `get`), so it is recorded once, without a second
  embed. A failure to record is logged and the hit stands.
- **A session that cannot be read stores nothing** (the gateway's `session_unavailable`): an injected store whose read
  fails can't say whether the set is a follow-up, so nothing is stored and no turn recorded, with a WARNING. A missed
  entry costs one LLM call; a wrong one is another conversation's answer.
- **Why.** Entries are stored under the raw query vector, so a vague follow-up's answer was filed under words like
  "How do I speed it up?" — and every other conversation that asked them hit it. Found 2026-10-31 on sulci.io's
  demo, which mirrors `Cache.set`; measured on all-MiniLM-L6-v2 with the default blend (α=0.70, decay=0.50): the
  stored follow-up scored **0.961** in a Python conversation, the right (Python) answer **0.767**. A repeated
  follow-up also misses on its own turn (0.631 / 0.620 at threshold 0.65), which is how such an entry was written.
- **Cost.** Misses after a session's first turn are no longer written, so a multi-turn app caches less; `sulci-proxy`
  with a stable `x-sulci-session-id` caches only each session's first miss (no header yet sets `standalone`).
  Pass `standalone=True` where your app has rewritten a follow-up into a self-contained question. Context-tagged
  entries, which would cache follow-ups again without crossing conversations, are planned for 1.2.0.
- **What the caller is told.** `set` reads the session history once (0.10.0 made it write-only). When recording a
  follow-up's turn fails, the `SulciSessionError` now says "no entry was stored (a follow-up)" and carries
  `stored = False` (it said "the entry WAS stored" for every set); the proxy, LiteLLM and LlamaIndex warnings no
  longer claim the reply was stored. The MCP `cache_store` tool answers `"stored": false` for a follow-up on a
  self-hosted `Cache` or `AsyncCache` (on managed it still answers true: the transport does not report the
  gateway's decision). A skipped set still emits its `set` event and `cache.set` telemetry, as the
  gateway still meters it.
- **Session state now changes on a hit.** Each `get()` hit with a `session_id` is a turn, as on managed: looking the
  same query up repeatedly fills the window (with `context_window=4`, three probes push the real topic out), and code
  that recorded hits itself (`get_context().add_turn` after `get`) now records them twice. `AsyncCache.aget` writes
  the session from its worker thread; the in-process `SessionStore` takes no lock (unchanged, and already true of
  `aset`). The MCP `cache_lookup` tool, annotated read-only, does not record (an internal `record_hit=False`).
- **An unreadable session store stops the cache filling.** While an injected store's reads fail, every `set` with a
  `session_id` — a first question too — stores nothing, with a WARNING each time; lookups keep working. That is the
  gateway's choice (`session_unavailable`), stated plainly because it is an availability trade.
- Not covered, by design: a session whose turns expired (`session_ttl`) starts again, so its next set is stored as
  a first question. The MCP `cache_store` tool runs a `Cache` subclass's own `set()`, so for one it cannot tell
  whether a follow-up was skipped and answers `"stored": true`, as before.
- API unchanged: no parameter added, `set` still returns `None`.

### Documentation

- **README shows the token counts by default (oss-0048).** 1.1.0 shipped `sulci.with_usage` and `Cache.set(usage=)`
  with no word of them in the README. Added: a **Tokens Saved (1.1.0)** paragraph under *Sulci Cloud* with the
  `cached_call` and `set` forms; the *Drop-in with `cached_call`* quickstart returns `with_usage(...)` (on its local
  backend the counts are accepted and not stored, and the comment says so); `usage=None` in the `set` row of the
  methods table; and, under *Managed cloud backend*, that a set sends the response and, only when supplied, the two
  token counts. Telemetry is unchanged and the README now says so where the counts are described: they travel in the
  request that stores the answer, not in telemetry's eight fields. `usage` stays optional (owner's decision,
  2026-10-31). Reaches PyPI with the next release. No code change.

## [1.1.0] — 2026-10-31 — The token counts behind a cached answer, for the managed tier's Tokens Saved

One addition, below: `sulci.with_usage` and `usage=` on `Cache.set` / `AsyncCache.aset` record the token counts of the
LLM call that produced an answer, and the managed backend sends them, so the Sulci Cloud dashboard can show the tokens
your hits saved, as reported by your app. Additive: nothing that worked on 1.0.1 changes (docs/API-SURFACE.md). The
README fix below (oss-0045) reaches PyPI with this release.

### Added — the token counts behind a cached answer (oss-0044)

- **`sulci.with_usage(text, usage)`** — a `str` that carries the token counts of the LLM call that produced it. Return
  it from a `cached_call` `llm_fn` and the counts are stored with the entry; on the managed backend
  (`backend="sulci"`) every hit on that entry is then credited with them — sulci-platform 0325's **Tokens Saved**,
  beside the estimated Cost Saved. The figure is what your app reports: Sulci records the counts as given and does not
  audit them. It reads Anthropic's, OpenAI's and Gemini's usage objects or a mapping; Anthropic's prompt-cache input
  tokens count as input. Unreadable counts warn (`UserWarning`) and are not
  recorded — the answer, already paid for, is never lost over a statistic. An `llm_fn` that returns a plain `str` is
  unaffected.
- **`Cache.set(..., usage=)`** (and `AsyncCache.aset` / the `set` passthrough) — the same counts, given explicitly. A
  value that cannot be read raises `TypeError` / `ValueError` before anything is embedded, stored or sent, as
  `metadata` does.
- The managed backend sends them as `"usage": {"input_tokens", "output_tokens"}` on `/v1/cache/set`, only when there
  are counts (`SulciCloudBackend.ACCEPTS_USAGE`; a custom transport is handed `usage=` only if it declares it). A
  gateway older than sulci-platform 0325 ignores the field and stores the entry as before. Self-hosted backends
  accept `usage` and store nothing for it. `cached_call` returns the plain text either way.
- `docs/API-SURFACE.md`: the 📌 oss-0044 rows and the `usage` section.

### Documentation

- **README: the "Why Sulci Cache" table carries no unmeasured figure (oss-0045).** The "Without" column said
  "$0.005 per call, every time" and "1–3 second response time". Neither is a measured figure: $0.005 is the
  benchmark's flat assumed cost per query (`cost_per_call`'s default, used only to express hits in dollars), and the
  LLM latency was never measured here. The two cells now say what is true without a number: every call is billed by
  your LLM provider, and every call waits on the model. The measured column (~87 ms p50, with its table below) is
  unchanged. PyPI's copy of the README updates with the next release.

## [1.0.1] — 2026-10-22 — Security: the managed backend refuses a tenant_id instead of sharing one cache

One change, below: on `backend="sulci"` a `tenant_id` was dropped without a word, so one cache was shared across your
tenants; it is now refused (`TypeError`), and the proxy, LiteLLM and MCP integrations follow. Self-hosted backends
are unchanged. The public API surface is unchanged (docs/API-SURFACE.md). It can break a caller that passed a
`tenant_id` on the managed backend, which is why it is a patch release under **Security**: that caller's isolation
never existed.

### Security — `tenant_id` on the managed backend is refused, not dropped (can break a caller)

- **`Cache.get`, `Cache.set` and `cached_call` (and `AsyncCache`) raise `TypeError` for a `tenant_id` on the managed
  backend (`backend="sulci"`).** The SDK never sent it: the API key is the managed backend's only partition. Before,
  it was dropped without a word, so one cache was shared across every `tenant_id` passed — one of your tenants could
  be served another's cached answer — while `docs/multi_tenancy_and_isolation.md` said the scopes held "on every
  backend". `delete_user` has refused it since 0.10.0; `get` and `set` now agree. Nothing is read, written or sent
  first. Isolate tenants on the managed backend with one API key each. Found by the 2026-10-21 hit-semantics sweep.
- **The integrations follow.** `SulciLiteLLMCache(namespace_by_model=True)` on the managed backend warns once and
  shares across models (as `SulciCache(namespace_by_llm=True)` already did) instead of failing every lookup.
  `sulci-proxy --backend sulci` shares across models with a warning, and answers a request carrying
  `x-sulci-tenant-id` with **400** (`sulci_tenant_unsupported`; Anthropic's error shape on `/v1/messages`;
  streaming requests too; nothing forwarded). `sulci-mcp` on the managed backend sends instructions that no
  longer ask the agent for a `tenant_id`. `sulci-mcp --tenant-id` (or
  `SULCI_MCP_TENANT_ID`) with the managed backend refuses at build; a tool call's `tenant_id` returns the error.
  Self-hosted backends are unchanged.

## [1.0.0] — 2026-10-20 — General availability: 0.10.2's library, declared stable

1.0.0rc1, released: no library code changed after the release candidate (nor since 0.10.2), so the entry below is
this release's. Semantic Versioning holds for the public API in docs/API-SURFACE.md from this release. The managed
platform ran 1.0.0rc1 on its test deployment before this release (sulci-platform `d57d984`: Tests, Performance, post-deploy smoke and
Book demo smoke green; the Acme demo's real-library suite, 52 tests with MiniLM, passed against it).

## [1.0.0rc1] — 2026-10-20 — Release candidate for 1.0.0: 0.10.2, declared stable

1.0.0 is 0.10.2's library, renumbered for general availability (owner decision, 2026-10-20). **No library code
changed:** the public API is 0.10.2's, measured identical (docs/API-SURFACE.md). What 1.0 adds is a promise:
from 1.0.0, Semantic Versioning holds for the public API in docs/API-SURFACE.md — no breaking change within 1.x;
additions in minor releases, fixes in patch releases. The PyPI classifier moves from "3 - Alpha" to
"5 - Production/Stable". `_SDK_VERSION`, the deprecated alias of `__version__`, stays through 1.x.
The managed platform runs this candidate on its test deployment before 1.0.0.

## [0.10.2] — 2026-10-19 — The managed backend sends your context window and context threshold; `standalone`

0.10.2rc1, released: no library code changed after the release candidate, so its entries below are this release's.
The managed platform ran 0.10.2rc1 on its test deployment (sulci-platform `f8facd1` and later; on 2026-10-19 its 96-turn
context benchmark, `benchmark/context_d`, served 0 wrong answers at window 2 with a 0.80 context threshold) before
this release.

## [0.10.2rc1] — 2026-10-19 — Release candidate: the managed backend sends your context window and context threshold; `standalone`

The managed platform runs this release candidate on its test deployment (sulci-platform 0248, which uses the per-call
`context_threshold` below) before 0.10.2. The entries below are oss-0037's (`fce7403`, CI `49337f1`).

### Changed — the managed backend sends your `context_window` (can change hit rates on `backend="sulci"`)

- **A `context_window` you set is sent with every managed lookup** (oss-0037). `Cache(context_window=...)` now
  defaults to `None`, which reads as `0` exactly as before; on a local backend nothing changes. On
  `backend="sulci"` a window you set — at construction or by assignment, `0` included — is sent, and the gateway
  prefers it over the tenant's setting; one you did not set is not sent, so the Context window saved in your
  dashboard applies. Before, the SDK never sent it: measured on production 2026-10-19, `Cache(backend="sulci",
  context_window=4)` returned `context_depth` 0 on every turn while the dashboard said 0. A window above the
  gateway's limit of 20 is sent as 20, and one that is not a whole number from 0 is not sent; each warns once and
  neither raises.

### Added — `standalone` on `set` and `cached_call` (managed backend)

- **`set(..., standalone=True)` and `cached_call(..., standalone=True)`** send `"standalone": true` (oss-0037);
  `AsyncCache.aset`, `acached_call` and the sync passthroughs mirror them. On the managed backend a set whose
  `session_id` already holds a turn records the turn and stores no entry (`reason: "context_dependent"`) unless it
  is standalone; before 0.10.2 the SDK could not say so, so no follow-up asked through it was ever stored — in the
  Acme demo's agent loop only step 1 was. Local backends store every set already; there it changes nothing.
  ⚠️ `cached_call` used to forward any `standalone=` keyword to `llm_fn`; it no longer does.
- A custom transport is handed `context_window=` and `standalone=` only when it declares
  `ACCEPTS_CONTEXT_WINDOW = True` / `ACCEPTS_STANDALONE = True`, as `SulciCloudBackend` does.
- ⚠️ **If you pass `context_window=0` on `backend="sulci"`, remove it to keep your dashboard's setting.** Before
  0.10.2 it was ignored there; now it is sent, and 0 means stateless. The same goes for any other value you pass.
- **`sulci-proxy` and `sulci-mcp`: `--context-window` has no default any more.** Unset, they use 4 on a local
  backend, as before, and on `--backend sulci` send no window, so your dashboard's setting applies; a default of 4
  would otherwise have been sent with every managed lookup.

### Added — a per-call `context_threshold` (blended lookups)

- **`get(..., context_threshold=...)`**, and on `cached_call`, `AsyncCache.aget` / `acached_call` and the sync
  passthroughs (oss-0037): the threshold for a lookup that blended conversation history (`context_depth` > 0). It
  wins over `threshold` and `Cache.context_threshold` for such a lookup; a lookup that did not blend ignores it. One
  call can so compare a question with no history at one threshold and a follow-up at a stricter one. Measured
  2026-10-19 on all-MiniLM-L6-v2 (sulci-platform `benchmark/context_e`): at window 2, follow-ups served 9 wrong
  answers in 96 turns at 0.70, 3 at 0.75 and none at 0.80, while single questions keep 61.6% paraphrase recall at
  0.65 (23.8% at 0.80). The managed gateway uses this from sulci-platform 0248. Validated 0..1 (`ValueError`).
- **On `backend="sulci"` the context threshold is now sent**: the per-call value, else `Cache(context_threshold=...)`,
  when set. Before, the instance value warned that it had no effect on the managed backend; a transport that declares
  `ACCEPTS_CONTEXT_THRESHOLD = True` no longer warns. A gateway older than sulci-platform 0248 ignores the field,
  so it takes effect once the managed gateway runs 0248 (0.10.2rc1 is what 0248 is built on). Sent with the
  local precedence: the instance value is not sent when a per-call `threshold` is given, since an explicit
  `threshold` beats the instance `context_threshold` locally too.
  `cached_call` no longer forwards a `context_threshold=` keyword to `llm_fn`.

## [0.10.1] — 2026-10-17 — The managed backend honours the dashboard threshold; FAISS scores cosine

0.10.1rc1, released: no library code changed after the release candidate, so its entries below are this release's.
The managed platform ran 0.10.1rc1 on its test deployment (sulci-platform `97b3291`) before this release.

## [0.10.1rc1] — 2026-10-17 — Release candidate: the managed backend honours the dashboard threshold; FAISS scores cosine

The managed platform runs this release candidate on its test deployment before 0.10.1. 📌 The commit that carries these changes
(oss-0032, `18553bd`) is titled "the LangChain adapter ignores context_window"; the entry below is what it does: it
warns, and still forwards the window.

### Changed — what a managed lookup compares against (can change hit rates on `backend="sulci"`)

- **The managed backend sends a threshold only when you set one** (oss-0032). `Cache(threshold=...)` now defaults
  to `None`. On a local backend that means 0.85 (`sulci.core.DEFAULT_THRESHOLD`), exactly as before. On
  `backend="sulci"` no threshold is sent, and the gateway applies the threshold saved in your dashboard (0.65 unless
  you changed it). Before, every managed lookup sent 0.85, and the gateway prefers a per-request threshold, so the
  dashboard setting never applied from Python (measured on 0.10.0: `Cache(backend="sulci", api_key=...)` sent
  `"threshold": 0.85`). A threshold you set is sent as before, 0.85 included: `Cache(threshold=0.9)`,
  `cache.threshold = 0.9`, or `get(..., threshold=0.9)`. `cache.threshold` reads `None` on the managed backend
  until one is set. `sulci-proxy` and `sulci-mcp` no longer default `--threshold` to 0.85.
  ⚠️ A managed user who relied on the implicit 0.85 now gets the tenant setting (by default 0.65: more hits, some
  of them looser). Pass `threshold=0.85` to keep the old comparison.
  ⚠️ **Code that reads `cache.threshold` on the managed backend can break:** it is `Optional[float]` now and reads
  `None` until set, so `f"{cache.threshold:.2f}"` or arithmetic on it raises `TypeError`; `repr` shows
  `threshold=None`. Local backends still read `0.85`. A custom transport (any backend with `remote_get` and
  `remote_set`) is still handed a number unless it declares `ACCEPTS_UNSET_THRESHOLD = True`, as
  `SulciCloudBackend` does. The anonymous telemetry fingerprint includes the threshold, so a managed deployment
  that set none is counted as a new deployment once after upgrading.

### Fixed

- **`FAISSBackend` reports cosine similarity** (#172, oss-0032), as `SQLiteBackend` computes it (the scope scored in
  float32, the best five rescored in float64). It
  reported `1 - d`, d the squared L2 distance: `2·cos − 1` for unit vectors, so FAISS ran stricter than the
  threshold every other backend applies (measured on 0.10.0: cos 0.895 reported as 0.79, a miss at 0.85 that SQLite
  serves), and a vector not of unit length was scored by its length (`a` against `3a`, cos 1, never a hit). Stored
  entries are unaffected; only the score of a lookup changes. If you tuned a FAISS threshold down to compensate,
  raise it back.
- **The LangChain adapter says when `context_window` does nothing** (oss-0032). Its stock `lookup`/`update` pass no
  `session_id` (LangChain's cache interface carries no conversation), so there a window has no effect (documented
  2026-10-14); `SulciCache(context_window=4)` was accepted silently and now logs a warning. The value is still
  forwarded: a subclass that passes its own `session_id`, as `examples/langchain_example.py` does, blends with it
  unchanged. The docstrings no longer offer it as a way to make the stock adapter context-aware.

## [0.10.0] — 2026-10-16 — Erase one user on every backend; local backends safe across threads

0.10.0rc1, released: no library code changed after the release candidate, so its entries below are this release's.
The managed platform ran 0.10.0rc1 on its test deployment (sulci-platform #747) before this release.

## [0.10.0rc1] — 2026-10-16 — Release candidate: erase one user on every backend; local backends safe across threads

### Documentation — GA refresh, 2026-10-14

Docs only; no library code changed. Every statement re-read against the released 0.9.3 (tag `v0.9.3`).

- **Tenant and user isolation is described as it ships in 0.9.3:** every self-hosted backend enforces
  `tenant_id` and `user_id` (README, `docs/multi_tenancy_and_isolation.md`, `docs/protocols.md`,
  `examples/`). The old "enforced by one backend of seven" statements carry dated superseded notes.
- **The LangChain adapter is documented as stateless** — it passes no `session_id`, so `context_window`
  has no effect there; the README's context-aware LangChain samples are removed and point to the
  LlamaIndex adapter or `cached_call(..., session_id=...)`.
- README: refused ids, erasure behaviour on the managed backend (`SulciErasureError`), FAISS described as
  exact search within a scope, no comparative claims. `LOCAL_SETUP.md`, `CONTRIBUTING.md` (full dev install;
  `make release-check` / `make check-tag`) and `SECURITY.md` (supported: latest 0.9.x) brought to 0.9.3.
- This file: release dates on the 0.9.1–0.9.3 headings, and dated notes beside the 0.9.1 and 0.9.2 entries
  for changes those entries did not list.

### Added

- **`Cache.delete_user(user_id, *, tenant_id=None)` erases one end user of one tenant** — their cache entries and
  their conversation history — and returns `{"entries": N, "sessions": M}`. `AsyncCache.adelete_user` and a sync
  passthrough mirror it. It needs `personalized=True` (otherwise `ValueError`: nothing is filed per user, and
  `clear()` is the route), refuses the ids `get` and `set` refuse, and on the managed backend sends
  `DELETE /v1/cache/user/{id}` (a `tenant_id` there is a `TypeError`: the API key decides the tenant). A failure
  raises `SulciErasureError` with `.entries` / `.sessions` — the count of each half that completed, `None` for a
  half that did not; a repeated call completes the erasure. One `delete_user` event is emitted afterwards, without the user id. Measured on 0.9.3: `Cache` had no
  such method (`AttributeError`), and on SQLite a user's entries and sessions stayed until `clear()`.
- **`Backend.delete_user(user_id, *, tenant_id=None) -> int`** joins the `Backend` protocol (ADR 0005 Amendment 2):
  remove exactly one (tenant, user) scope's entries, expired ones too, return a true count, idempotent, raising on
  failure. `SQLiteBackend` implements it; the other self-hosted backends follow before 0.10.0 is released, and until
  then `Cache.delete_user` raises `NotImplementedError` on them. The conformance suite gains `TestUserErasure`.
  ⚠️ Breaking for `isinstance`: `Backend` is `runtime_checkable`, so `isinstance(b, sulci.backends.Backend)` is
  `False` for a backend without `delete_user` — a custom backend written for 0.9.3 among them. `Cache` does not
  check it: such a backend still serves `get`, `set` and `clear`.
  📌 oss-0017: `RedisBackend` implements it. An entry's hash name is a digest of its scope, so it SCANs this
  instance's entry keys and reads each one's `tenant_id` and `user_id` — O(keys under the prefix). An entry past its
  expiry has usually been removed by Redis already (`store` sets `EXPIREAT`) and is then not counted; one still held
  is erased and counted. Not for Redis Cluster (one `DEL` names many keys).
  📌 oss-0018: `ChromaBackend` implements it. It reads the user's ids a page at a time with `search`'s own filter
  and deletes them by id until none is left; the count is the ids read and deleted. Chroma's own answer is not used
  (measured on chromadb 1.5.9: `delete` answers the number of ids passed, existing or not; 0.4 and 0.5 answer
  nothing), so two erasures of one user at once may both count the same entries. Expired entries are held until
  deleted, so they are erased and counted. Entries written before sulci 0.4.0 carry no `tenant_id`: neither `search`
  nor `delete_user` reaches them, and `clear()` removes them.
  📌 oss-0020: `QdrantBackend` implements it: an exact `count` with the scope `store` files under, then one `delete`
  by that filter with `wait=True`. Qdrant's answer to a delete carries no count (measured on qdrant-client 1.10.0 and
  1.19.1, local mode), so the count is the one taken first: an entry stored for the user between the two calls is
  erased without being counted, and two erasures of one user at once may both count the same entries. A delete
  Qdrant does not answer `completed` raises. Expired entries are held until deleted, so they are erased and counted;
  entries written before sulci 0.4.0 carry no `tenant_id` and are not reached (`clear()` removes them).
  📌 oss-0021: `MilvusBackend` implements it: one `delete` by the entry's scope key, the filter `search` uses; the
  count is Milvus's own answer. Measured on Milvus Lite (milvus-lite 2.4.1 with pymilvus 2.4.2; 2.5.1 with pymilvus
  2.5.18 and 3.0.2): the list of primary keys deleted, exact, or `{"delete_count": 0}` when none matched; a delete
  straight after the user's last store counted every entry and left none visible (macOS and Linux, 50 trials each).
  A Milvus server from 2.3.2 answers `{"delete_count": N}` (per pymilvus's source; not measured here). An answer
  with no count raises. As in `store`, `None` and `""` mean the shared scope and `"global"` is an id like any other.
  Expired entries are held until deleted, so they are erased and counted; entries written before 0.10.0 have no
  scope field and are not reached (`clear()` removes them).
  📌 oss-0024: `FAISSBackend` implements it, and with it every self-hosted backend has `delete_user`. An HNSW index
  cannot remove a vector, so the index is rebuilt from every other entry's vector and written with the entries, under
  the backend's lock: stores and lookups wait for it. Measured on faiss-cpu 1.15.1 (Linux, 384 dimensions, one
  machine): about 0.06 s at 1,000 entries, 1 s at 10,000, 6.4 s at 50,000. Both files are written in full to
  `.erasing` files, then replace the old ones, the index first. Whatever stops an erasure part way — the process
  killed, or an error — is settled before the files are next read or written (by this backend, or the next one on the
  directory): undone if the index was not yet replaced, completed if it was. So an index is never used with entries of
  another generation, whose positions would not match. On Windows the replaces are whole or not at all, but a power
  cut may lose the last of them. A user with nothing stored rewrites nothing. Expired entries are held until deleted,
  so they are erased and counted; entries written before 0.9.3 carry no scope and are not reached (`clear()` removes
  them). The old files' bytes may stay on disk until the file system reuses them.
  📌 oss-0025: `store()` now writes the same way; the files beside the old ones are named `.pending`, not `.erasing`.
- The built-in in-process session store gains `clear_scope(scope) -> int`, as the protocol stores have.
- `SulciErasureError` lives in `sulci.errors`, shared by both erasure paths; `sulci.backends.cloud` imports it from
  there. It gains `entries`, `sessions` and `detail`.
- Old data: entries stored while a cache was not personalized are not attributable to a user, and Milvus entries
  written before 0.10.0 are unreachable by a scope filter — `clear()` removes both. Turning `personalized` on later
  does not make earlier entries erasable per user.

### Changed

- **The `qdrant`, `milvus` and `all` extras require versions sulci works with.** The floors admitted releases sulci's
  tests fail on. Measured on Python 3.12 (Linux), each in a fresh environment with sulci's Qdrant or Milvus tests, and
  the boundaries confirmed on 3.11 by an independent review: `qdrant-client` 1.9.2 failed 27 of 64 and 1.7.0 28
  (`search` uses `query_points`, added in 1.10.0), 1.10.0 passed all; `pymilvus` 2.4.9 and older no longer import on a
  fresh install (their `environs` dependency fails on marshmallow 4), 2.4.10 does; with `pymilvus` 2.4.15,
  `milvus-lite` 2.4.1 to 2.4.3 failed 22 or 23 of 88, 2.4.4 passed all 88 (with `pymilvus` 2.4.10 too). The extras now
  require `qdrant-client>=1.10.0`, `pymilvus>=2.4.10` and `milvus-lite>=2.4.4`. Notes elsewhere that cite older
  versions record what was measured then. Python 3.9 was not measured, nor the `chroma` and `faiss` floors.
- **⚠️ Breaking: `MilvusBackend` filters on a scope key, and entries stored before 0.10.0 are misses.** Each entry
  now carries a `scope` field — the same digest-based key `sulci.sessions.scope.user_scope(tenant_id, user_id)`
  gives sessions — and a lookup filters on that key alone, so no caller-supplied text reaches a Milvus filter
  expression. Through 0.9.3 the filter quoted the ids themselves, and on milvus-lite 2.5.1 (measured beside
  pymilvus 2.6.12 and with 3.0.2) a `tenant_id` or `user_id` holding a newline, carriage return or tab never found
  its own entries: no escape form of those characters matched; milvus-lite 3.2.2 matched them. The raw ids are no longer stored. An entry written before
  0.10.0 has no `scope` field, so it is never returned and stays in the collection until `clear()`; storing the
  answer again adds a new entry. A collection with a fixed schema and no `scope` field (one sulci did not create)
  is refused with a `RuntimeError` saying so. Called directly, the backend treats `"global"` as an id like any
  other, not as the shared scope (`Cache` refuses it, as in 0.9.3).

- **⚠️ Breaking: an injected session store's failures are no longer silent.** With `Cache(session_store=...)`,
  `set` and `clear_context` raise the new `sulci.sessions.SulciSessionError` when the store fails (its own
  exception is `__cause__`). `set` raises only after the entry is stored and its event emitted — the message says
  the entry WAS stored; `clear_context` says the history was NOT cleared. A failed read (`get`, `get_context`,
  `context_summary`) logs a WARNING on the `sulci` logger and continues without history; `cached_call` logs a
  WARNING and returns the response, cached or fresh, without raising. `AsyncCache` follows. `clear()` now raises
  `SulciSessionError` (the store's exception as `__cause__`) where 0.9.3 let the store's own exception through;
  the entries WERE cleared and the `clear` event is emitted.
  A read that fails part-way uses none of the history (0.9.3 kept what had been read). Recording a turn no
  longer reads the history first. The MCP server's `cache_store` reports `"stored": true, "session_recorded":
  false` for such a failure, and the proxy, LiteLLM and LlamaIndex adapters log that the entry was stored.
  Measured on 0.9.3: against a store whose every call raised, `set`, `clear_context` and `get` each returned
  normally and nothing was logged. The built-in in-process session store is unaffected.

### Fixed

- **`scripts/check_api_surface.py` reads its files as UTF-8.** It read `docs/API-SURFACE.md`, `pyproject.toml` and
  the sources it measures in the platform's encoding; on Windows that is cp1252, which cannot decode the doc (its `⚠️`
  holds byte 0x8F). CI ran the script on Linux only until `tests/test_release_check.py` (oss-0027) ran it on every
  leg, and the four Windows legs went red. The suite now also fails if any file read in the release scripts names no
  encoding, so a Linux run catches it.
- **`make release-check` reads only the newest measurement in `docs/API-SURFACE.md`, and reads a pre-release
  version whole.** It was red on a tree ready to release, at v0.9.3 and on main since: `check_release_ready.py`
  compared every `sulci` + version in the file, so the 0.9.2 measurement kept disagreeing with `pyproject.toml`. Both
  of its checkers read `x.y.z` only. Measured on main with a new top line and `pyproject.toml` at `0.10.0rc1`:
  `check_release_ready.py` read 0.10.0, 0.9.3 and 0.9.2, and `check_api_surface.py` — which CI runs on every pull
  request — skipped the new line and compared the next one down (0.9.3), so preparing a release candidate would have
  turned CI red. Both now read the version the same way, through one function: the first `**Measured:**` in the file
  that a reader sees (wherever it stands on its line; not in an HTML comment, a fenced block or a code span), and
  the version bolded after `` `sulci` `` on that line,
  `X.Y.Z` or a pre-release (`X.Y.ZaN`, `bN`, `rcN`). A newest measurement neither can read fails both, and so does one
  that text no reader sees contradicts; `check_api_surface.py` used to skip its version check and pass. New suite: `tests/test_release_check.py`.
- **`FAISSBackend`: a write stopped part way never leaves the files unreadable or out of step.** `store()` wrote
  `index.faiss` and then `meta.pkl` in place. Measured on main before this fix: a `store()` stopped while writing
  either file left it empty or short, and the directory would not open again (`EOFError: Ran out of input`, `read
  error in index.faiss`); one stopped between the two files left the index one vector longer than the entries, and 4
  of 10 later lookups answered with another entry's response; a `clear()` stopped between its two files broke every
  later lookup. An independent review killed a process storing, erasing and clearing at random moments 90 times on
  main (28 directories would not open, 2 lookups answered wrongly) and 180 times with the fix (none). `store()` now
  writes both files the way `delete_user` does: in full to `.pending` files, then replacing the old ones, the index
  first, and whatever a stop leaves is settled before the files are next read or written. It costs the same as before
  (measured at 100 and 1,000 entries) because it does not flush to disk: a power cut may lose the latest stores or, on
  a file system that does not flush a file replaced by rename (ext4 does), leave a file empty — as before.
  `delete_user` and repairs flush. A directory whose files disagree in length is repaired when it is opened: the first
  entries and vectors, which still belong together, are kept, the rest dropped, with a WARNING.

- **`FAISSBackend`: calls from several threads run one at a time.** `AsyncCache` runs each backend call on a thread of
  its own, and FAISS's index and the backend's entry list were changed by several threads at once. Measured on main
  before this fix (faiss-cpu 1.15.1, Linux): 400 concurrent `AsyncCache.aset` calls aborted the Python process
  ("corrupted size vs. prev_size", "double free or corruption") or raised in 4 of 5 runs, and the run that finished
  answered 4 of 20 lookups with another entry's response; 8 threads calling `store()` aborted it in 5 of 5. `store`,
  `search` and `clear` now hold one lock per backend: 10 of 10 runs found all 20, and a store or a lookup costs the
  same as before (measured at 500 entries of 384 dimensions). Still one process per `db_path`: two processes, or two
  `FAISSBackend` objects on one directory, each write the files over the other's.

- **`QdrantBackend` in local mode (`db_path=`): calls from several threads run one at a time.** `AsyncCache` runs each
  backend call on a thread of its own, and qdrant-client's local mode writes through one SQLite connection and reads
  in-memory arrays that a write may be resizing. Measured on main before this fix: 400 concurrent `AsyncCache.aset`
  calls raised `sqlite3.InterfaceError` ("bad parameter or other API misuse") inside qdrant-client in 5 of 5 runs on
  Linux (qdrant-client 1.19.1), and killed the Python process with a segmentation fault in 3 of 3 on macOS (1.17.1).
  `store`, `search`, `delete_user` and `clear` now hold one lock per backend in local mode: every run on both found
  all 20 sampled entries, and a store or a lookup costs the same as before (measured at 300 entries of 384
  dimensions). Both machines' SQLite was built THREADSAFE=1; where it is built otherwise, qdrant-client refuses calls
  from any thread but the one that opened the store, lock or not. A Qdrant server (`url=`) serves concurrent requests
  itself and is not locked.

- **Milvus Lite: `store()` returns once the new entry can be read back.** Milvus Lite did not always make an insert
  visible before `insert()` returned: measured on macOS (milvus-lite 2.5.1, pymilvus 3.0.2), a lookup straight after
  the last of 301 inserts missed the entry just stored in 6 of 50 trials — through `Cache.get`, `MilvusBackend.search`
  and a search at consistency "Strong" alike — and found it 0.5 s later; on Linux it never missed. Now, on Milvus Lite
  (a local file, by `db_path=` or a `uri=` ending in `.db` without a network scheme), `store()` reads the new row back
  by id until it is there. Measured on that Mac over 50 trials: the lookup never missed (0 of 50); about one store in
  five needed a second read; the median store went from 0.33 to 1.15 ms, p95 from 0.85 to 8.0 ms. On Linux, where
  the miss never appeared, the read costs about the same (+1.4 ms median per store, measured). If the row cannot
  be read back within 2 s, or the read fails, that store logs a WARNING and returns — the entry was stored, and a
  lookup may miss it until Milvus Lite shows it. A Milvus server is unchanged.

- **`RedisBackend` reads, clears and erases only its own entries.** Its `SCAN` pattern was the key prefix with its
  glob characters unescaped, and every key under it counted. Measured on two instances on one Redis: with prefixes
  `P[x]:` and `Px:`, the first one's `search` served the second one's answer; with `X:` and `X:a:`, `clear()` on the
  first deleted the second's entries. Now the prefix is escaped and only a key whose remainder is an entry's name
  (32 hex digits; 16 for an entry written before 0.9.3) is read, cleared or erased. `clear()` therefore no longer
  deletes other keys under the prefix, such as a `RedisSessionStore`'s on its default `sulci:sessions:` (`Cache.clear()`
  still clears the sessions, through the store), and uses `SCAN` instead of the blocking `KEYS`. A hash written
  before 0.9.3 by calling `RedisBackend.store` directly with a key that is not such a digest is no longer reached
  by `clear()`; delete it by name. An empty `key_prefix` is refused with `ValueError` (it made every key in the
  database the backend's own); end a prefix with a separator such as `:`.

- **`SQLiteBackend` is safe to share between threads**, as `AsyncCache` shares it (each call runs in a worker
  thread). Every use of its one connection now holds a lock. Measured before: with one thread storing beside
  another, about one call in five raised (`InterfaceError`, "cannot commit - no transaction is active",
  `SystemError`), and `delete_user` could return 0 with the user's rows still in the file.

- **`sulci[milvus]` installs Milvus Lite again.** pymilvus 3 no longer installs `milvus-lite`, so the extra gave a
  `MilvusBackend` whose default — a local file — failed at construction ("milvus-lite is required for local
  database connections"). The extra now names `milvus-lite` below 3 (not on Windows: use `uri=` there), keeps
  `setuptools` below 82 (milvus-lite 2.x imports `pkg_resources`) and requires `pymilvus>=2.4.2`. milvus-lite 3.2.2
  is excluded: on macOS it killed the process with a bus error when a collection was dropped while its own
  background thread built an index. CI now installs the extra and runs the Milvus tests on Linux and macOS — it
  never ran them.
  📌 oss-0026: the extra now requires `pymilvus>=2.4.10` and `milvus-lite>=2.4.4` (measured: older ones fail).
- **`MilvusBackend` opens an existing collection.** Every lookup missed until the process had stored something.
  A lookup now opens an existing collection and loads it unless it is loaded: a Milvus server (and milvus-lite 3.x)
  refuse to search a collection that is not — measured on milvus-lite 3.2.2 for a collection another process wrote.
- **Python 3.9: `sulci[milvus]` keeps `grpcio` below 1.80.** With grpcio 1.80, milvus-lite 2.5.1 failed to start
  about one time in eight ("Open local milvus failed"). Installing the extra also caps `setuptools` at 81.x (a
  downgrade in an environment that has a newer one), and importing milvus-lite 2.x warns that `pkg_resources` is
  deprecated. Both pins go on Python 3.10+ when milvus-lite 3.x can be used again; on 3.9 they stay. ⚠️ Run one
  Milvus Lite 2.x process per user at a time: each shares `~/.cache/milvus`, and two starting or stopping together
  failed with "Mmap manager has not been init" (measured).
- **`MilvusBackend` retries a Milvus Lite server that failed to come up.** milvus-lite 2.5.1 counts a server as
  started once its process has lived half a second, not once it serves; in CI (macOS, Python 3.12) the first server
  of a job was gone when pymilvus connected, and `MilvusBackend(db_path=...)` raised. A local server that started
  but could not be reached is now tried again up to twice, after stopping what milvus-lite left for that file; if
  every attempt fails, the last error is raised. A start that failed outright — for example a file another process
  has open — is not retried (on 2.5.1 a retry started a second server on the same file). A Milvus server (`uri=`)
  is unaffected.
- **`RedisSessionStore`: an index no longer outlives every session it lists.** The per-tenant and per-user indexes
  (0.9.3) were pruned only by later writes to the same index, so the index of a user who never wrote again kept its
  expired sessions forever (measured on a real Redis: TTL -1, the expired session still listed). Each index key now
  expires when its latest entry does, set in the same transaction as each write and each erasure, relative to the
  writing client's clock; an index shared with a store that has no TTL stays persistent, and a store with a shorter
  TTL cannot shorten it. Redis 6.2 remains the minimum. ⚠️ This covers index keys written from this release on: an
  index left by 0.9.3 for a user who never writes again keeps no expiry. Upgrade every process that shares a
  `key_prefix` before relying on erasure — a 0.9.3 writer does not extend an expiry set by a 0.10.0 one, so a session
  it adds can fall out of the index.

## [0.9.3] — 2026-10-10 — Security: cache scope, erasure and conversation history

Six security fixes and the behaviour changes that come with them — read **Security** and the **Breaking** entries under **Changed** before upgrading. The managed backend's `delete_user` / `clear` now raise on an unconfirmed erasure; every self-hosted backend now enforces `tenant_id` and `user_id`; `metadata` may not use the entry's own field names; sessions belong to one tenant and user.

### Security

#### Sulci Cloud: `delete_user` could erase the wrong user, or the tenant's whole cache

**Who is affected:** applications on the managed backend (`backend="sulci"`) that call
`SulciCloudBackend.delete_user(user_id)` with an id that can contain `/`, `.`, `?`, `#` or `%` — for example
an id chosen by end users. The id was placed into the request path without encoding: `"../clear"` was sent
as `DELETE /v1/cache/clear` and erased every entry of the tenant; `"a?b"` and `"a#b"` erased the user `"a"`;
`"x/../bob"` erased the user `"bob"`; any other id containing `/` erased nothing. The method returned
normally in every case.

**What to do:** upgrade to 0.9.3. Until you can, pass only ids made of letters, digits, `-` and `_`. Ids
containing `/` are erasable from 0.9.3 together with the managed gateway release that precedes it; against an
older gateway they answer `404`, which 0.9.3 now reports (below) instead of ignoring.

#### Qdrant, Chroma, FAISS: `metadata` could replace an entry's user, tenant, expiry or answer

**Who is affected:** self-hosted applications on the Qdrant, Chroma or FAISS backend that pass `metadata` to
`Cache.set` / `AsyncCache.aset` (or to a backend's `store`) built from input they do not fully control. Those
backends wrote `metadata` into the entry *after* the entry's own fields, so a key with the same name replaced
the field: `{"user_id": "bob"}` filed the entry under another user, `{"user_id": "global"}` moved it to the
shared scope, `{"tenant_id": "t2"}` planted it in another tenant (Qdrant), `{"expires": 0}` made it never
expire, `{"response": ...}` replaced the answer served (Qdrant, FAISS), and `query`, `key` and `created` could
be rewritten. SQLite (which stores `metadata` in its own column), Redis and Milvus (which do not store it) and
the managed backend (`backend="sulci"`, which does not send `metadata` to the gateway) were not affected.

**What changed:** `key`, `query`, `response`, `tenant_id`, `user_id`, `expires` and `created` are reserved.
They are dropped from `metadata` — by `Cache.set` and again by each backend's `store` — and one WARNING on the
`sulci` logger names the keys that were dropped, never their values. The entry keeps its own values; every
other `metadata` key is stored exactly as before. ⚠️ This applies on **every** backend, SQLite included: a
SQLite application that stored one of those seven names in `metadata` for its own use no longer stores it
(the WARNING says which).
📌 Superseded before release: such a `metadata` is **refused** — `ValueError` naming the keys (never their
values), from `Cache.set` / `AsyncCache.aset` on every backend including the managed one, before anything is
embedded, stored or sent, and from the `store` of Qdrant, Chroma, FAISS and SQLite — as the managed gateway
answers `422`. Nothing is dropped and nothing is logged. See *Changed*.

**What to do:** upgrade to 0.9.3. Until you can, do not pass any of those seven names in `metadata`. Entries
stored before upgrading keep what was written — an entry planted with `{"expires": 0}` never expires, and
FAISS keeps its records on disk — so if a Qdrant, Chroma or FAISS cache may have been written with untrusted
`metadata`, call `clear()` on it after upgrading.

#### Chroma, Redis: storing a question could erase another tenant's or user's entry for it

**Who is affected:** self-hosted applications on the Chroma or Redis backend that keep more than one tenant
(`tenant_id`) or user (`personalized=True` with `user_id`) in one store. An entry's key is derived from the
query text alone, and these two backends stored it under that key, so when a second tenant or user stored the
same question, its entry **replaced** the first: the first tenant's or user's next lookup missed. Anyone able
to store a question could erase other tenants' and users' entries for it. Qdrant, FAISS and Milvus never store
by key, and SQLite was fixed in 0.9.2; they were not affected, nor was the managed backend.

**What changed:** Chroma and Redis store each entry under an id scoped to its tenant and user
(`sulci.backends._scope.scoped_id`). Other tenants and users keep their entries; the same tenant and user
storing a question again still replaces its own.

**What to do:** upgrade to 0.9.3, then call `clear()` on every Chroma or Redis store written before the
upgrade. Entries stored before upgrading keep their old ids, so storing a question again after upgrading does
**not** replace the old entry: Chroma keeps serving the old answer, and Redis serves either one, until the old
entry expires — never, if the cache was built with `ttl_seconds=None`. The example backend in
`examples/extending_sulci/custom_backend.py` had the same flaw and now upserts by key, tenant and user, as
`docs/protocols.md` requires of every backend.

#### Every backend: `user_id` or `tenant_id` `"global"` or `""` addressed the shared scope

**Who is affected:** self-hosted applications that pass a `user_id` (with `personalized=True`) or a `tenant_id`
taken from input they do not fully control. Every backend files entries stored without a tenant or user under
the sentinel `"global"` — the shared scope — so a caller passing `"global"` read and wrote the shared scope as
if it were its own, and `""` was stored there too. On Qdrant a lookup with `""` could not even read back what
it had stored.

**What changed — and it can break a caller:** `Cache.get` and `Cache.set` (and so `cached_call`, `AsyncCache`
and the integrations built on them) raise `ValueError` for a `tenant_id`, or a `user_id` when
`personalized=True` (otherwise `Cache` ignores `user_id`, as before), that is `"global"` or any falsy value
other than `None` — `""`, `0`, `False`, `b""`, which every backend also filed under `"global"`. Nothing is read,
written or sent first. This applies on every backend, the managed one (`backend="sulci"`) included, where a
`tenant_id` is not sent at all and used to be ignored. Omit the argument (`None`) to mean "no tenant" or
"no user". The proxy, MCP server and LiteLLM adapter treat a cache error as a miss, so there such a request is
answered without the cache; the proxy now treats an empty `x-sulci-tenant-id` header as no tenant, and the MCP
server refuses a reserved default tenant (`--tenant-id`, `SULCI_MCP_TENANT_ID`) when it is built.

**What to do:** upgrade to 0.9.3, and map empty or zero ids to `None` before calling `Cache`.

#### Chroma, FAISS, SQLite, Redis, Milvus: a lookup read other tenants' and users' entries

**Who is affected:** self-hosted applications on any backend but Qdrant that keep more than one tenant
(`tenant_id`) or user (`personalized=True`) in one store. Those backends accepted `tenant_id` and ignored it,
and a lookup without `user_id` read every user's entries, so one tenant or user could be served another's
cached answer. Measured through `Cache`: 14 of 32 cross-scope lookups returned another scope's answer on each of
the five. Qdrant and the managed backend were not affected.

**What changed:** every backend reads only the caller's own scope — the `tenant_id` and the `user_id` given,
`None` meaning the shared scope and nothing else — and the scope is part of the search, so other scopes' copies
of a question cannot crowd out the caller's own (FAISS searches the caller's own entries exactly). A tenant or
user id that is not valid Unicode text (a lone surrogate) raises `ValueError`, on every backend alike. Redis,
FAISS and Milvus now store `tenant_id`; an entry stored
before 0.9.3 has no scope and matches none, so `clear()` such stores after upgrading. `ENFORCES_TENANT_ISOLATION`
is `True` on every local backend, and the `ScopeNotEnforcedWarning` the proxy, MCP server and LiteLLM adapter
raised on backends that ignored the scope is gone.

#### Every session store: conversation history was shared across tenants and users, and `clear()` left it

**Who is affected:** self-hosted applications that pass `session_id` (context-aware caching) and serve more than one
tenant (`tenant_id`) or user (`personalized=True`) from one `Cache`, or from one shared session store (a
`RedisSessionStore` behind several replicas). The Cache handed the store the caller's `session_id` unchanged, so a
lookup by one tenant or user with another's session id blended the other's earlier turns into its query — measured
on the built-in, in-memory and Redis stores alike — and with the built-in store (the default) `get_context` and
`context_summary` handed the other tenant or user the text of the earlier questions and answers; the injected stores
hold the embedding vectors of the user's turns, derived from that text. With an injected store, `Cache.clear()`
removed no session at all. The
managed backend was not affected (the gateway scopes sessions itself).

**What changed:** the Cache scopes every session id by tenant and, when personalized, by user before any store sees
it (`sulci.sessions.scoped_session_id`), so a session belongs to one scope and nothing else. `get_context`,
`clear_context` and `context_summary` (and `AsyncCache`'s) take `tenant_id` and `user_id` to name it. The
`SessionStore` protocol gains `clear_scope(scope)` and `clear_all()`; `RedisSessionStore` indexes every session by
tenant and user and removes them from the index, never by scanning the keyspace; `Cache.clear()` removes every
session from any store, and a store without those two methods is refused when the Cache is built. Both shipped
stores lose their `tenant_id` argument. `context_summary()` with a `tenant_id` or `user_id` but no `session_id`
raises `TypeError` (it summarizes every session). `RedisSessionStore`'s default prefix becomes `sulci:sessions:`, with
sessions under `{prefix}s:…` and expiry-ordered indexes under `{prefix}i:…`: sessions written before 0.9.3 are
never read again. Delete them once (`sulci:session:*`); if you set your own `key_prefix`, choose a new one or delete
its keys BEFORE upgrading — an old session at `{prefix}i:` would block every write. `RedisSessionStore` now needs
Redis 6.2 or later, and not Redis Cluster (one write spans four keys).

**What to do:** upgrade to 0.9.3. Until you can, make the session ids you pass unique per tenant and user (for
example, prefix them with both), and clear an injected store yourself when you call `clear()`.

### Fixed

- `SulciCloudBackend.delete_user` and `clear` now check the HTTP status. Before, a `422` or a `503
  erasure_incomplete` from the gateway produced no exception and no log line. Now both log a WARNING with the
  status and the gateway's error code and return `None`; with `raise_on_error=True` they raise the new
  `SulciErasureError` (from `sulci.backends.cloud`). They still never raise by default, including for an id
  that cannot be encoded; raising becomes the default in 0.10.0.
  📌 Superseded before release: they never return `None`. An erasure the gateway does not confirm — a
  transport error, any non-2xx answer, a 2xx answer that is not `{"status": "ok", ...}`, an id that cannot
  be encoded — raises `SulciErasureError`, and `raise_on_error` does not exist. See *Changed*.

### Changed

- On success `SulciCloudBackend.delete_user` and `clear` return the gateway's answer
  (`{"status": "ok", "deleted": N, ...}`) instead of `None`; `None` now means the erasure was not confirmed.
  Only a 2xx answer whose JSON says `"status": "ok"` counts as success.
  📌 Superseded before release: they never return `None`; an unconfirmed erasure raises (next entry).
- **Breaking:** `SulciCloudBackend.delete_user` and `clear` raise `SulciErasureError` (from
  `sulci.backends.cloud`) whenever the gateway does not confirm the erasure, and log nothing — the exception
  is the report; its message names the operation, the HTTP status and the error code (with no response,
  the transport error's type), never the user id.
  They return the gateway's answer otherwise, never `None`. So `Cache.clear()` and `AsyncCache.aclear()` on
  the managed backend raise too, before resetting stats or sessions. From 0.6.2 to 0.9.2 a failed erasure
  logged a WARNING (or, for a non-2xx answer, nothing) and returned normally, and `Cache.clear()` reset its
  stats as if the erasure had happened. Code that must not stop on a failed erasure catches
  `SulciErasureError`. `sulci.integrations.langchain.SulciCache.clear()` (and `aclear()`) no longer log and
  ignore a failure either: it propagates, and a namespace partition that failed to clear is kept.
- **Breaking:** a `metadata` key named `key`, `query`, `response`, `tenant_id`, `user_id`, `expires` or
  `created` raises `ValueError` (it was dropped with a WARNING), and a `metadata` that is not a mapping raises
  `TypeError` (SQLite, Redis, Milvus and the managed backend stored or ignored a list; the others failed with
  an unrelated `TypeError`). Both are checked by `Cache.set` before anything is embedded, stored or sent, and
  by the `store` of every backend that keeps `metadata`. `sulci._metadata.without_reserved` is replaced by
  `checked_metadata`, which returns a new dict or raises.

## [0.9.2] — 2026-10-01 — SQLite and Milvus: enforce cache scope

### Security

Two separate issues, both in self-hosted backends and both present in every
release from 0.1.1 through 0.9.1.

#### SQLite: entries for different users were not kept apart

**Who is affected:** self-hosted deployments using `backend="sqlite"` with
`personalized=True`, through `Cache` or `AsyncCache`. The SQLite backend
identified a row by the query text alone, so the same query stored for two
different `user_id`s did not reliably stay separate: a lookup scoped to one
user could return the response stored for another.

**What to do:** upgrade to 0.9.2. Until you can, set `personalized=False`
(and keep per-user responses out of the shared cache), or give each user their
own `db_path`.

#### Milvus: `user_id` was not escaped in the lookup filter

**Who is affected:** self-hosted deployments using `backend="milvus"` with
`personalized=True`. The Milvus backend placed `user_id` into its filter
expression without escaping it, so some `user_id` values could change the
filter and match entries outside that user's scope.

**What to do:** upgrade to 0.9.2. Until you can, pass only `user_id` values
your application generates itself (for example UUIDs), never values taken from
user input, or set `personalized=False`.

#### Not affected

- The hosted Sulci service (`backend="sulci"`) was never affected — that path
  uses neither backend.
- `personalized=False` (the default), and any deployment that never passes
  `user_id`.
- The `chroma`, `faiss`, `qdrant` and `redis` backends (but see *Known
  limitations* below).
- The LangChain, LlamaIndex, LiteLLM, MCP and proxy integrations, which do not
  pass `user_id`.

#### `tenant_id` isolation is unchanged

It is enforced by `qdrant` only (and server-side by the hosted service). On
`sqlite` a `tenant_id` is now stored and is part of what makes a row unique,
so two tenants no longer overwrite each other's entry, but lookups are still
not filtered by it. `milvus` does not store or filter on `tenant_id`.

> ⚠️ **Superseded 2026-10-14 (GA doc refresh):** 0.9.3 made every backend filter
> lookups on `tenant_id` and `user_id`. See [0.9.3] *Security*.

### Changed

- **`SQLiteBackend` rows are unique on `(key, tenant_id, user_id)`**, and a
  write upserts only within the same scope. New `tenant_id` column.
- **Existing SQLite databases are migrated in place on first open** (one
  transaction, guarded against concurrent openers; tracked with
  `PRAGMA user_version`, now `1`). **Every row written before the upgrade is
  discarded** — with or without a `user_id` — because no old row's scope can be
  reliably determined. The cache starts cold and re-populates on misses; a
  `RuntimeWarning` reports how many entries were discarded.
- **Downgrading is not supported** for a migrated database: 0.9.1 cannot write
  to the new schema. Point 0.9.1 at a fresh `db_path` if you must roll back.
- **`MilvusBackend` escapes every value it places in a filter expression.**
- `docs/protocols.md`: `store()` must upsert by `(key, tenant_id, user_id)`,
  not by `key` — `Cache.set` derives the key from the query text alone.
- Docs now say that `user_id` is ignored unless `personalized=True`, and that
  a lookup without `user_id` is unscoped on every backend except `qdrant`.

> 📌 **Added 2026-10-14 (GA doc refresh), beside this record:** also in this release, read from `git log v0.9.1..v0.9.2` — not in the entry as published.
>
> - `NOTICE` states that U.S. Patent Application No. 64/018,452 is assigned to
>   Kathiravan Sengodan, not to Sulci Labs Inc., matching the served pages (`e4d3dd5`, #156).
> - Tests and CI only: a denied device code ends `connect()` on the next poll in the
>   tests; each test is bounded by `pytest-timeout`; Redis is probed once; the
>   v0.9.0 integration install is guarded on code changes (#158).

### Known limitations

- **`chroma` and `redis` still upsert by `key` alone**, contrary to the
  updated protocol. The same query stored for a second user or tenant replaces
  the first one's entry. That entry is lost, not served to the wrong user: the
  first user's next lookup misses. To be fixed in a later release.

> ⚠️ **Superseded 2026-10-14 (GA doc refresh):** fixed in 0.9.3 — Chroma and Redis store
> each entry under an id scoped to its tenant and user (`sulci.backends._scope.scoped_id`).

## [0.9.1] — 2026-08-30 — the two Qdrant cost levers become reachable

`QdrantBackend.__init__` gains `on_disk` and `quantization`. Both were
documented as Qdrant capabilities and neither was reachable from this class:
`create_collection` was called with `VectorParams(size, distance)` and nothing
else, so no caller could configure either without subclassing.

`sulci-platform`'s cost modelling prices them and finds they are
**interchangeable** at 4M vectors and **compound** when stacked — a configured
12M-vector cluster costs less than half an unconfigured 4M one. Configuration
dominates scale. That analysis described a collection nobody using this library
could produce.

### Added

- **`on_disk: Optional[bool] = None`** — store vectors on disk rather than
  resident in RAM.
- **`quantization: Optional[Any] = None`** — `"scalar"`, `"binary"`, or a
  qdrant-client quantization model forwarded untouched. `"product"` has no
  shorthand on purpose: it needs a compression ratio this class has no
  defensible default for, so the model must be passed explicitly.

### ⛔ Both apply at COLLECTION CREATION ONLY

The constructor is a no-op when the collection already exists, so passing
either kwarg against a live collection does **not** reconfigure it. Nothing
errors, the cache works, and the cluster is not what the operator believes.

**This release refuses to be silent about that.** When the collection exists
and its stored config differs from what was requested, a `RuntimeWarning` names
the live value, the requested value, and the two ways to close the gap
(`update_collection`, or drop and rebuild). A matching config warns nothing —
a warning that fires on every restart is a warning people filter, and then it
is absent on the day it matters.

To actually apply either lever to an existing collection, reconfigure or
rebuild it. A rebuild is cheap under a short TTL: the resident set is one
period of traffic, and a cold cache costs an extra upstream call per distinct
query, not a wrong answer.

### ⚠️ An unrecognised shorthand raises

`quantization="scaler"` is a `ValueError`, not a silent fall-through to "no
quantization". A typo that disables the lever produces a green run, a working
cache, and a cost line nobody can account for.

### ❌ Corrected — a latency claim for a configuration nobody could reach

`sulci/backends/qdrant.py`'s module docstring read *"Latency: <5 ms local,
sub-ms with quantization"*. Quantization was not reachable from this
constructor when that was written. The figure is withdrawn rather than
re-stated: these kwargs make the configuration **available**, and its effect on
latency on the shipped engine is **unmeasured**. Offload in particular buys its
saving by serving vector reads from disk, and that is a latency cost, not a
free one. Measure before enabling either in production.

### Unchanged

Omitting both kwargs passes nothing to `VectorParams` and leaves Qdrant's own
defaults in force, so upgrading does not alter an existing deployment. There is
a test asserting exactly this, because it is the property that makes the
release safe to ship.

> 📌 **Added 2026-10-14 (GA doc refresh), beside this record:** also in this release, read from `git log v0.9.0..v0.9.1` — not in the entry as published.
>
> - **Packaging:** the `litellm` extra and `sulci[all]` cap `litellm<1.97.0` —
>   1.97.0 fails `Message` forward-ref resolution on Python 3.10
>   (BerriAI/litellm#36384) (`5dd0f16`).
> - **Copyright:** copyright, licence and trademark attribution move to Sulci Labs
>   Inc. (`9245a8a`, #153).
> - **Benchmark:** `--agent` honours `--seed` and defaults to seed 42 (#145); the
>   four seeded MiniLM context draws are committed under
>   `benchmark/results/minilm/` (#154); loose output beside pinned draws is refused
>   (#150).
> - **Release tooling and CI:** the publish workflow's `release-guard` fails when the
>   tag disagrees with `pyproject.toml` (#144); a CI job installs `sulci[all]` (#149);
>   `scripts/check_agent_draws.py` (#147) and recursive suite discovery for the CI
>   coverage check (#135).

## [0.9.0] — 2026-08-13 — three new integration surfaces, and the figures that ship with them

Sulci is reachable **seven** ways as of this release; three of them are new.
`sulci-mcp` serves the cache over the Model Context Protocol, `sulci-proxy`
speaks the OpenAI and Anthropic wire formats so any SDK can be pointed at it
with no code change, and `SulciLiteLLMCache` supplies the context-aware cache
LiteLLM does not have.

**Read the two corrections before the features.** This release also retires
figures that were published for months and were measured on an engine that
ships in no product — including the ones on this package's own PyPI page. 0.8.3
is still serving them; upgrading is the fix.

### ⚠️ Retired figures — if you have quoted Sulci's benchmarks, re-read them

`85.9%` hit rate, `0.74ms` hit latency, `$21.47` saved, `56.8% → 77.6%
(+20.8pp)` context accuracy, `~60–75%` agent hit rate, and the per-domain gain
table (`32% → 88%`, `+56pp`) are **withdrawn**. Every one came from the built-in
TF-IDF engine, not the shipped `all-MiniLM-L6-v2` embedder, and the context
corpus is 125 follow-ups across 25 sessions rather than the "800 pairs" the
README claimed since v0.2.0.

Replaced with seeded, ranged figures on the shipped engine — see `README.md`.
The `+56pp` table also shipped inside `sulci/integrations/langchain.py` and
`llamaindex.py` docstrings, so it reached anyone who read the adapter source or
installed the package. Those docstrings now carry the withdrawal instead.

### ⚠️ `tenant_id` is enforced by ONE backend of seven

`ENFORCES_TENANT_ISOLATION` is `True` for **qdrant** only. `chroma`, `faiss`,
`milvus`, `redis` and `sqlite` accept `tenant_id` and **ignore it**; the managed
`sulci` backend enforces it server-side. This was always true and was never
stated.

It matters now because all three new surfaces offer scoping as a safety
property — `sulci-mcp --tenant-id`, `namespace_by_model=True`, the proxy's
per-model scoping — and **each is a no-op on the default sqlite backend.** They
now emit `ScopeNotEnforcedWarning` naming the feature and the fix rather than
failing silently.

> ⚠️ **Superseded 2026-10-14 (GA doc refresh):** since 0.9.3 every backend enforces
> `tenant_id` and `user_id` and declares `ENFORCES_TENANT_ISOLATION = True` (only the
> managed `SulciCloudBackend` reads `False`, enforced server-side); `ScopeNotEnforcedWarning`
> no longer exists. See [0.9.3] *Security*.


### `Cache` had one threshold for two kinds of lookup (2026-08-12)

`benchmark/run.py` has calibrated `--context-threshold` separately since it was
written, with the reason in a comment above the assignment: the 70/30 blended
vector has structurally lower raw cosine to any stored entry than an exact-match
lookup. `Cache` never read that, so a user following the class docstring's own
`Cache(backend="sqlite", context_window=6)` example ran every blended lookup at
exact-match calibration.

Adds `context_threshold`, unset by default. Unset falls back to `threshold`; all
17 baseline metrics stay at Δ=0.

The discriminator is `context_depth > 0`, **not** `context_window > 0`.
`_context_vec` returns the raw embedding when there is no session, no
`session_id`, or an empty window, and those are exact-match lookups whatever the
constructor said. Keying off `context_window` would apply the blended threshold
to all of them — and would pass `make checkin-fast` green while doing it, since
with `context_threshold` unset the two numbers are equal.

The blended threshold is reassigned onto `eff_threshold` rather than carried in a
second variable. The backend search, the telemetry payload and the `CacheEvent`
must be decided by the number that served the answer; that is the v0.8.0 (#34)
invariant, and two names would recreate the defect it closed.

⚠️ **No default ships and no value is recommended.** 125 synthetic follow-ups
across 5 domains cannot size a default every context user inherits. The four
committed draws under `benchmark/results/minilm/seed-{1,2,3,42}` disagree on the
sign of the accuracy delta (+3, +4, −1, −1) while false-hit rises on every one.
The supported claim is that the corpus cannot discriminate — **not** that the
feature does not work.

---

### The benchmark attributed its numbers to the wrong engine (2026-08-12)

`--use-sulci` is opt-in, so the plain documented invocation of
`benchmark/run.py` measured a built-in TF-IDF engine that ships in no product.
The shipped engine is `all-MiniLM-L6-v2`. Four separate mechanisms made the
wrong engine the path of least resistance: the flag is opt-in;
`verify_benchmark.py` hard-coded the omission and called itself *"the canonical
benchmark"*; TF-IDF finishes in ~4s against ~592s, so anything on a check-in
loop converges on it; and **both engines defaulted to `benchmark/results/`**, so
`summary.json`, `domain_breakdown.csv` and `context_summary.json` were whatever
ran last. A `--use-sulci` run silently overwrote a `make checkin` result on
2026-08-11.

Provenance already existed and did not help. `baseline.json` carried
`_meta.engine`; every artifact carried `_provenance.engine`; the banner printed
`Engine: built-in TF-IDF engine` — twelve lines above the numbers people copy,
and off-screen by the time you reach the domain breakdown. **Provenance that
lives one level deeper than the thing being copied is provenance nobody reads.**

- **Output directories are engine-qualified.** The DEFAULT `--out` is suffixed:
  `benchmark/results/tfidf/` and `benchmark/results/minilm/`. Two runs can no
  longer collide and every consumer names the engine by construction rather
  than by discipline. An explicit `--out` is used verbatim and unchanged, so
  pinned paths — including the committed `results/minilm/seed-*/` draws — keep
  working. This is the change that ends the class; the rest is labelling.
- **One `_engine_banner()` helper, four call sites**, and the engine slug is
  inside the metric lines themselves: `Hits (tfidf)`, `Domain breakdown
  (tfidf)`, `Context false-hit rate (tfidf)`. A TF-IDF run also prints *"TF-IDF
  ships in no product. Publishable figures require `--use-sulci`."*
- **`verify_benchmark.py` declares what it is**: a TF-IDF regression check, not
  the canonical benchmark. It keeps TF-IDF — 4 seconds on every check-in is the
  right trade — but its pass line now reads `TF-IDF PATH UNCHANGED — no
  regression in 'builtin-tfidf'` rather than `ALL METRICS WITHIN TOLERANCE`,
  which was a green statement about an engine nobody runs. It derives its
  results directory from the baseline's `_meta.engine`, so it cannot read one
  engine's output while checking another engine's numbers.
- **Every public usage line names the engine and says `python3`.** 29 `python
  benchmark/run.py` occurrences across `README.md`, `benchmark/README.md`,
  `LOCAL_SETUP.md`, `run.py`'s own header, the CI workflow and
  `scripts/_make_issues.py`. `python` is not on the PATH on macOS
  (`zsh: command not found: python`), and the command merged into
  langchain-ai/docs#3554 inherited that from `run.py`'s header — the repo's own
  docs are where that defect came from. Lines that legitimately want the fast
  engine keep it and say so inline (`# TF-IDF, fast; not the shipped engine, do
  not cite`) rather than being silently correct.
- **`benchmark/README.md`'s context-aware results table is withdrawn**, not
  corrected. It carried `+17.6pp` / `+20.8pp` / `+56pp` under a heading
  asserting all results came from `--use-sulci --use-claude`. The root
  `README.md` withdrew these on 2026-08-11; this file had not. No replacement
  table is published: whether the 125-follow-up corpus can discriminate on the
  shipped engine is an open question, and one draw at one seed is not a result
  either way.
- **`_provenance` records the machine** — platform, processor, python, torch,
  torch device, sentence-transformers — probed and degrading to `null` on the
  TF-IDF path. Per `CLAIMS.md`: every other figure in `summary.json` is a ratio
  and travels to a buyer's hardware; the four latency fields do not.

⚠️ **The first `benchmark-verify` after this lands may look odd** until both
directories exist, because `benchmark/results/` currently holds MiniLM output
from the 08-11 investigation that overwrote that morning's TF-IDF run. That
confusion is the defect, one last time.

### The published figures had no committed source (2026-08-12)

`CLAIMS.md` on sulci-platform lists five figures as *Measured — safe to
publish*, sourced to `--use-sulci --fresh`, four draws, threshold 0.85. None
was in any committed artifact in this repo.

`baseline.json` and everything under `benchmark/results/` carried
`_provenance.engine: builtin-tfidf`. There was no latency field anywhere.
`baseline.json._meta.description` named the MiniLM numbers and pointed at
`CLAIMS.md` for them — a chain that terminates in prose.

The register's own first rule is *"a figure on the site must be reproducible
from the public repo. A technical buyer will run it."* A buyer running
`--use-sulci` had nothing committed to compare against, and
`verify_benchmark.py` checks TF-IDF only.

Four draws are now committed under `benchmark/results/minilm/seed-{1,2,3,42}`.
All five reproduce: `recall .9990 [.9985–.9995]` n=4,000 · `false_hit_rate
.0106 [.0062–.0185]` n=2,588 → 98.9% declined · `precision .9377
[.9213–.9469]` n=4,014 · agent `27.0% → 99.4%` at seed 1729 · latency p50
`87.2ms [87.0–87.7]`.

⚠️ The run databases (`*_db`) are gitignored — regenerable, 28M across four
seeds. Only the JSON and CSV outputs are committed.

---

### `--seed` was not reaching `run_agent_bench` (2026-08-12)

`run.py`'s agent invocation omitted the `seed` argument, so every agent run used
that function's hardcoded `1729` regardless of `--seed`. Four draws were one
draw, four times.

It surfaced because the derived figure ranges were **zero-width** —
`[0.2700–0.2700]` across four different corpus draws, with `total_hits` and the
per-category dispatch counts byte-identical. Extraordinary stability and no
variation measured at all look identical in a summary; they differ in the range.

Seeded, over seeds 1/2/3/42: cold `.335 / .35 / .30 / .35` — mean **33.4%**,
range **[30.0–35.0]**. Warm `.9973 / .9969 / .9981 / .9973` — mean **99.74%**.

⛔ The published `27% → 99.4%` reproduces **only at seed 1729** and sits below
every seeded draw. Registered in `CLAIMS.md`. `None` is guarded to `1729` at the
call site rather than passed through — `random.Random(None)` would seed from the
OS and make the agent benchmark non-deterministic by default, which is worse
than one fixed draw.

---

### Correction: the unseeded path IS deterministic (2026-08-12)

Recorded so the claim is not re-derived. `run.py:146` guards the reseed:

```python
if getattr(args, "seed", None) is not None:
    random.seed(args.seed)
```

so `random.seed(None)` never runs and the module RNG stays at the
`random.seed(42)` set at `:86`. The `--seed` help saying *default: 42* is
accurate in effect. `verify_benchmark.py` regenerated the baseline this session:
**17 metrics, every one Δ=0.0000**, byte-identical. `baseline.json`'s
`STATUS: CURRENT` is supported.

---

### Outstanding: `README.md` still carries retired figures (2026-08-12)

No claims checker exists in this repo, and `check-claims.py` on sulci-web sets
`ROOT` to its own repo, so neither has ever read it. `pyproject.toml:9` makes it
the PyPI project page.

Live: `85.9%`, `0.74ms`, `$21.47`, `77.6%`, `+20.8pp` ×2, `~60–75%` (U+2013),
and the withdrawn per-domain table in full at `:830–838` — including `+16pp` and
`+20pp`, the two domains `CLAIMS.md` records as dropped.

Also `:32` and `:830` say **800 conversation pairs**. `benchmark/run.py:7–10`
says the corpus is **125 follow-ups (25 sessions × 5)** and that it *"has said
800-pair since v0.2.0."* Off by 6.4×, flagged by the harness, repeated by the
README.

Tracked as Tier 5 of the marketing rebuild. It is a rewrite, not a sweep.


### Added: three new integration surfaces — MCP, proxy, LiteLLM (2026-08-11)

**`sulci-oss` was reachable four ways and is now reachable seven.** The three
added here are the doors the agentic-CI ecosystem actually uses: a
containerised agent cannot `pip install sulci` into its own process.

- **`sulci.integrations.mcp_server`** — a Model Context Protocol server.
  `sulci-mcp` console script; tools `cache_lookup`, `cache_store`,
  `cache_stats`; stdio / sse / streamable-http transports.
  Extra: `sulci[mcp]`.
- **`sulci.proxy`** — an OpenAI- and Anthropic-compatible HTTP shim.
  `sulci-proxy` console script; `POST /v1/chat/completions`,
  `POST /v1/messages`, `GET /healthz`, `GET /stats`. Point `OPENAI_BASE_URL`
  or `ANTHROPIC_BASE_URL` at it and every call is cached with no code change.
  Extra: `sulci[proxy]`.
- **`sulci.integrations.litellm`** — `SulciLiteLLMCache(BaseCache)` plus
  `install()`. Extra: `sulci[litellm]`.

All three are additive. No existing module changed behaviour.

**Three API facts, measured against the shipping libraries on 2026-08-11 and
recorded because each contradicts what the obvious guess would be:**

1. **`mcp` is at 2.0.0 and `mcp.server.fastmcp.FastMCP` no longer exists.**
   The entry point is `mcp.server.MCPServer`. The extra pins `mcp>=2.0.0`
   deliberately — a `>=1.0.0` pin resolves fine and then fails at import.
   `call_tool()` returns a `CallToolResult` whose `.content` is a list of
   `TextContent`; `ToolAnnotations` is set in camelCase and reads back in
   snake_case (`readOnlyHint` in, `read_only_hint` out).
2. **LiteLLM has no `custom` cache type.** `LiteLLMCacheType` is exactly
   {local, redis, redis-semantic, valkey-semantic, s3, disk, qdrant-semantic,
   azure-blob, gcs}. `Cache(type="custom", custom_cache=...)` does not exist.
   The supported injection point is replacing the inner implementation after
   construction — `litellm.cache.cache = <BaseCache>` — which is how
   LiteLLM's own semantic caches are wired. A test asserts `"custom" not in
   LiteLLMCacheType` so a future first-class mechanism is caught.
3. **The prompt reaches a LiteLLM cache via `kwargs["messages"]`**, not via
   the `key` argument, which is a hash of the whole request and useless for
   semantic lookup. Mirrors `RedisSemanticCache._get_prompt_from_kwargs`.

### Fixed: scoping now warns instead of silently doing nothing (2026-08-11)

**`ENFORCES_TENANT_ISOLATION` is `True` for the qdrant backend and `False`
for chroma, cloud, faiss, milvus, redis and sqlite.** `tenant_id` is accepted
by all seven and filtered by one. On the other six it is accepted and
IGNORED, and entries from different tenants can be served for each other.

That was survivable while `tenant_id` was a hint a human passed. It is not
survivable in the three surfaces above, because **all three sell scoping as a
safety property** — `sulci-mcp --tenant-id`, `namespace_by_model=True` (on by
default), and the proxy's per-model scoping (on unless
`--share-across-models`). On `sqlite`, which is the default backend for both
new CLIs, **every one of those is a no-op.**

Shipping them quietly would have been the `delete_user` defect again: a
documented capability the code does not have. New internal helper
`sulci.integrations._scope` emits `ScopeNotEnforcedWarning` once per process
per backend, naming the feature and the fix. It warns; it does not raise —
the cache still works, it is only the isolation that is absent, and the
caller may not need it.

**The tests assert the behaviour the code actually has**, not the behaviour
the docs would prefer:

```python
def test_tenant_id_is_accepted(server):
    # On sqlite, tenant_id is accepted and IGNORED. If a future sqlite
    # backend starts enforcing, this test SHOULD fail. That is the point.
    assert lookup(tenant_id="repo-b")["cache_hit"] is True
```

### Added: offline test fixture for adapter suites (2026-08-11)

`tests/_fake_embedder.py` — a deterministic, dependency-free `Embedder`.

`test_integrations_langchain.py` and `..._llamaindex.py` build a real `Cache`
and therefore load `all-MiniLM-L6-v2` from huggingface.co. On a runner without
model access those suites do not fail, they **error**, 37 of 56 — and the
2026-08-05 reconciliation could not upgrade a marker for exactly that reason.
Adapter code translates between someone else's contract and `Cache`; that is
fully testable without a real embedder.

The three new suites — 73 tests total, `make test-surfaces` — run offline in
about five seconds. Uses `zlib.crc32` rather than builtin `hash()`, because
`PYTHONHASHSEED` randomises str hashing per process and a persisted SQLite
store written by one process would not match vectors computed by the next.

⚠️ **This is not a substitute for the embedder-backed suites.** It proves the
plumbing, not retrieval quality. Bag-of-characters similarity is not semantic
similarity — draw no hit-rate conclusions from it.


### Docs: the telemetry allowlist is EIGHT fields, not nine (2026-07-25)

`WIRE_FIELDS` has held exactly eight names since v0.5.2 — `event`, `backend`,
`hits`, `misses`, `avg_latency_ms`, `sdk_version`, `python_version`,
`fingerprint` — and `tests/test_telemetry.py` has asserted that exact set for
just as long. The *number* written beside it said nine.

Traced to `sulci-platform`'s ADR 0010, which printed the eight-field
`TelemetryEvent` model under the heading "The 9-field allowlist" and closed
with "That's it. Nine fields." It propagated to 80 occurrences across two
repos, including this file's own v0.5.2 entry (corrected in place rather than
left standing — a wrong field count in a privacy contract is not history, it
is just wrong), `README.md`'s privacy-firewall paragraph (which said "nine"
and then listed eight in the same sentence), and `sulci/__init__.py`'s module
docstring.

**No behaviour changed and no wire field moved.** What changed is that the
count is now asserted: `test_wire_field_count_is_eight` sits beside the
existing set-equality test, because a set assertion cannot see a wrong number
in a docstring. `sulci-platform` carries the mirror
(`test_allowlist_is_exactly_eight_fields`).

## [0.8.3] — 2026-07-24 — AsyncCache `cost_per_call` default parity + docs-only CI gate

### Fixed: `AsyncCache(cost_per_call=…)` was overridden on every call (2026-07-24)

**Behavioural.** `AsyncCache.acached_call` and the sync `cached_call`
passthrough both declared `cost_per_call: float = 0.005` and forwarded it
unconditionally to `Cache.cached_call`, whose own default is `None` — the
sentinel meaning *"use the value this Cache was constructed with"*. So an
`AsyncCache` built with any other `cost_per_call` had it silently discarded.

Measured on 0.8.2, `AsyncCache(cost_per_call=0.02)`, one seeded query, one hit:

```
Cache      cost_per_call=0.02   saved_cost=0.02     ← correct
AsyncCache cost_per_call=0.02   saved_cost=0.005    ← acached_call
AsyncCache cost_per_call=0.02   saved_cost=0.005    ← sync passthrough
```

The failure is worse than a wrong default because two errors compound into a
plausible number. `Cache.get()` credits the instance value (`core.py`, #88);
`cached_call` then applies a per-call *delta* at `core.py:828`, which fires
only when an explicit override differs from the instance value — and the
wrapper's hardcoded 0.005 always did. `0.005 + (0.005 − 0.02)` lands on
exactly 0.005: the default masquerading as a measurement, for every hit, on
both surfaces.

- `acached_call` / `cached_call` — `cost_per_call: Optional[float] = None`.
  Callers passing an explicit value are unaffected; callers who never set one
  are unaffected (the instance default is also 0.005). Only the case that was
  broken changes.
- `tests/test_async_cache.py` — three new tests (40, was 37), and
  `test_cost_per_call_tracked` strengthened. It asserted `saved_cost >= 0.0`
  against a call that **missed**, and `saved_cost` only accrues on hits, so
  the value under assertion was 0.0 and the test could not fail. It passed
  identically before and after this fix.
- `test_full_mirror_of_sync_cache_kwargs` now compares **defaults**, not just
  presence. That is the guard that should have caught this: v0.8.1 and v0.8.2
  closed the "which kwargs are forwarded" gap and nobody checked what they
  forward *as*. `cost_per_call` was also absent from its mirrored set.

The module docstring's "100% mirror" claim is now qualified in place. Mirror
has three axes: **which** kwargs (guarded), **what they default to** (now
guarded), and **how they are passed** — the last is deliberately not a mirror
and is documented in `docs/API-SURFACE.md` rather than fixed.

### CI: docs-only PRs no longer run the 12-job matrix (2026-07-24)

No library changes, no behaviour — workflow only.

**`.github/workflows/tests.yml`** — the matrix is 3 OS x 4 Python = 12 jobs and
it ran in full on every documentation-only PR. Measured on #116, which touched
three markdown files: roughly **2 hours** of runner time. Windows 3.12 alone was
17m17s; the three Windows jobs came to ~38m against ~18m for all four Ubuntu.

This is the only workflow with the gap. `benchmark.yml` already carries a
positive `paths: ["benchmark/**"]`, which is stricter, and `publish.yml`
triggers on `tags: ["v*"]`, where path filters do not apply at all — so "none of
the three workflows filters" was literally true and misleading.

The fix is deliberately asymmetric, because **this repo has a base branch
policy** (#116 was refused and needed `--admin`):

- **`push`** gains `paths-ignore`. Safe unconditionally — a push to `main` is
  never a required status check on a pull request, so nothing can be left
  pending by a run that does not start.
- **`pull_request`** stays *unfiltered*. A `paths-ignore` here would leave a
  required check permanently pending on a docs-only PR. Instead a new ~15s
  `changes` job diffs `base.sha..head.sha` and the matrix keys off it with an
  `if:`. A job skipped by a conditional reports a conclusion, and GitHub treats
  a skipped required check as satisfied; a workflow filtered out by
  `paths-ignore` reports nothing at all. Same minutes saved, no starved check.

The gate fails toward running the suite in every ambiguous case: a non-PR event,
a diff that cannot be computed, or an empty file list all set `code=true`.

**The condition is on every STEP, not on the job.** A job-level `if:` was the
obvious way to write this and it does not work: measured on PR #118, a
docs-only probe, GitHub does not expand the matrix before evaluating a
job-level condition. It emitted **one** check run named `test`, conclusion
`skipped` — not twelve named `test (ubuntu-latest, 3.9)` and so on. The
ruleset requires those twelve individually, and a context that never reports
is not "skipped and therefore satisfied", it is permanently Expected. The PR
would have been blocked forever. Guarding each step instead lets the job
complete `success` under its real matrix name, at the cost of runner start-up
only (~15-30s against the 3-18 minutes each job takes with steps enabled).

Consequence stated plainly: on a docs-only PR those twelve checks go green
having tested nothing. `DOCS_ONLY` in the `changes` job is the entire safety
argument — widen it carelessly and green stops meaning anything.

**Do not generalise the trigger shape across repos.** `sulci-platform` is the
opposite case — `gh api .../branches/main/protection` returns 403 there, so
narrowing its triggers outright is free. An earlier read generalised that 403 to
this repo and was wrong.


### Documentation refresh (2026-07-22)

No code, no behaviour — documentation only, from the cross-repo sweep run on the
day `www.sulci.io` cut over to the 2.0 site.

**New: `docs/API-SURFACE.md`** — the measured public surface of `Cache` and
`AsyncCache`, AST-parsed out of `sulci/core.py` and `sulci/async_cache.py` at
0.8.2, **with the command that regenerates it at the top of the file**. It exists
because six documents across three repos have carried a wrong description of this
API at some point and the wrongness survived for months each time: four
constructor defaults stated wrongly (two of them behavioural), `metadata`
attributed to a method that has never had it, and a method attributed to `Cache`
that has never been on `Cache`. **Link to that file rather than restating
signatures elsewhere.** PR #114 fixed the README; this makes the fix durable.

**`README.md` corrections:**

- **The `+20.8pp` context-aware claim is now qualified.** It is measured on
  synthetic TF-IDF embeddings; on the shipped MiniLM embedder the same 800-pair
  corpus gives a peak Δ of roughly **+4.0pp** at τ=0.65 — about five times
  smaller, still a real gain, not the same number. Both are now stated with their
  basis attached, alongside the agent-workload result (~60–75% on real MiniLM),
  which is the headline figure and *is* measured on the shipped embedder.
- **The `AsyncCache` "mirrors `Cache` exactly" line is now accurate.** The mirror
  is of *which* kwargs are forwarded, not *how* they are passed: on
  `aget`/`acached_call`, `threshold` — with `user_id`, `session_id`,
  `cost_per_call` — is positional-or-keyword, whereas `Cache.get` is keyword-only
  after `query`. So `await cache.aget(q, uid, sid, 0.9)` is legal and
  `cache.get(q, uid, sid, 0.9)` is a `TypeError`. Reading "100% mirror" as full
  signature parity would mislead.
- **`delete_user` is now stated plainly as not being a `Cache` method.** It is on
  `SulciCloudBackend` only (`sulci/backends/cloud.py:233`); `Cache` has no base
  class, no `__getattr__`, does not re-export it, and `self.backend` is the
  backend **string** while the instance is the private `self._backend` — so
  `cache.delete_user(...)` raises `AttributeError`. It is also absent from the
  `Backend` protocol, so the six self-hosted backends have no per-user delete to
  proxy to, while `personalized=True` is documented as partitioning by `user_id`.
  Portable erasure is `cache.clear()`; per-user erasure is
  `DELETE /v1/cache/user/{id}` on the managed tier only.

  This one had propagated to **22 files**, including a published privacy policy
  that asserted it as a GDPR right-to-erasure mechanism. The `[0.6.2]` entry
  below is titled *"GDPR-adjacent fix: `cache.clear()` and `cache.delete_user()`
  now actually delete"* and calls the old behaviour *"a success-shaped no-op for
  a GDPR-relevant operation"* — that fix made the backend method really delete,
  and nobody noticed the documented call site was never reachable. The no-op
  became an exception. Those past-tense release notes are accurate as history and
  are left alone; the forward-facing docs are what changed.

  **Whether to add a guarded `Cache.delete_user()` proxy, add `delete_user` to
  the `Backend` protocol, or keep per-user deletion managed-tier-only and say so
  everywhere, is an open design decision** — see `docs/API-SURFACE.md`.

**`LOCAL_SETUP.md`** — added a measured current-state block and the shell and
tooling gotchas that cost real time (zsh glob quoting, `find` aliased to `fd`,
`pip` absent from `PATH` under macOS Command Line Tools Python, and the editable
install reporting a pre-bump version until `pip install -e . --no-deps`).

---

## [0.8.2] — 2026-07-16 — AsyncCache passthrough `threshold` parity

### Fixed

- **The sync passthrough `get` / `cached_call` on `AsyncCache` now forward the
  per-call `threshold`** (v0.8.0's #34 kwarg). v0.8.0 added `threshold` to
  `Cache.get`/`cached_call` and to the async `aget`/`acached_call`; v0.8.1
  brought `tenant_id`/`plan`/`metadata` to the sync passthroughs — but those
  passthroughs still dropped `threshold`, so `AsyncCache(...).get(q,
  threshold=0.9)` silently ignored it (used the instance threshold). It is now
  keyword-only, default `None`, forwarded straight through — additive and
  back-compat. `Cache.set` has no `threshold`, so the `set` passthrough
  deliberately does not grow one; the mirror is faithful, not a superset.

  With this, the **entire** `AsyncCache` surface — the `a`-prefixed methods and
  the sync passthroughs alike — is a 100% mirror of `Cache`'s forwardable
  kwargs (`threshold`, `tenant_id`, `plan`, `metadata`).

### Tests

- `TestAsyncSyncParity` gains `test_sync_passthrough_mirrors_threshold` and its
  `test_full_mirror_of_sync_cache_kwargs` guard now includes `threshold` and
  checks **both** the async and sync-passthrough surfaces against `Cache`, so
  neither can silently drop a forwardable kwarg again.
  `TestSyncPassthrough` gains a behavioral case proving a permissive per-call
  `threshold` through the passthrough `get` flips a near-miss paraphrase into a
  hit. `smoke_test_async.py` Step 10 gains a passthrough-threshold check.

### Notes

- **Library-only**, same as 0.8.1: the gateway calls the sync `Cache`, never
  `AsyncCache`. No coordinated `sulci-gateway` release, no `GATEWAY_VERSION`
  bump (ADR 0013 axis independence).

---

## [0.8.1] — 2026-07-16 — AsyncCache partition-kwarg parity (`tenant_id` + `plan`)

### Fixed

- **`AsyncCache` now mirrors `Cache`'s partition kwargs** (#108). `aget`,
  `aset`, and `acached_call` accept and forward `tenant_id` (partition
  isolation, on the sync API since v0.4.0) and `plan` (plan tier on the
  emitted `CacheEvent`, since v0.5.6); `aset` also forwards `metadata`. All
  are **keyword-only, default `None`** — purely additive, so no existing
  async caller changes behavior. Closes the "Known gap" noted under 0.8.0.

  Before this fix, `AsyncCache.aget(..., tenant_id="t")` raised `TypeError`,
  and even where a kwarg was silently absent, tenant isolation and plan
  attribution simply didn't reach the async path — the docstring's "mirrors
  every method exactly" claim was untrue. Now the same kwarg is decided in
  one place for both sync and async surfaces.

- **Sync passthrough methods on `AsyncCache` mirror the same kwargs.** The
  `get` / `set` / `cached_call` passthroughs (provided so `AsyncCache` works
  in mixed sync/async codebases) also gained `tenant_id` / `plan` (and
  `metadata` on `set`), so the whole `AsyncCache` surface — not just the
  `a*` methods — is a faithful mirror of `Cache`.

### Tests

- `tests/test_async_cache.py`: added `TestAsyncPartitionKwargs` (proves
  `tenant_id` / `plan` / `metadata` land on the emitted `CacheEvent` through
  the async path via a recording sink — the async mirror of
  `test_core.py::TestCacheEventPlan`, including the miss-then-set no-leak
  case on `acached_call` and the back-compat `plan=None` default),
  `TestAsyncTenantIsolation` (hard cross-tenant boundary through `aget` on
  Qdrant; skips cleanly without `qdrant-client`), and `TestAsyncSyncParity`
  (introspective guard asserting the async and sync-passthrough methods
  carry the same partition kwargs as their sync `Cache` counterparts, so the
  gap cannot silently reopen).

### Notes

- **Library-only.** `sulci-platform`'s gateway calls the sync `Cache` (in a
  FastAPI threadpool), never `AsyncCache`, so this changes no gateway
  behavior and needs no coordinated `sulci-gateway` release. Independent of
  the gateway / REST-contract / TS-SDK version axes per ADR 0013.
- Out of scope (tracked separately): the sync passthrough `get` / `cached_call`
  still lack the per-call `threshold` kwarg added to their async twins in
  v0.8.0 — a distinct gap from this `tenant_id`/`plan` parity work.

---

## [0.8.0] — 2026-07-12

### Added

- **`Cache.get(threshold=...)` — a per-call similarity threshold** (#34).
  `None` (the default) uses the instance value, so **every existing caller is
  unaffected**. Also forwarded by `Cache.cached_call()`, `AsyncCache.aget()` and
  `AsyncCache.acached_call()`.

  Closes sulci-platform **#44** (option a), sulci-platform **#59** (option 3),
  and sulci-platform **ADR 0022 Open-7** — three issues, one kwarg.

- **`make smoke-fast` and `make checkin-fast` Makefile targets** — opt-in
  CPU-forced smoke runs for macOS Apple Silicon (closes sulci-oss #48).
  Sets `SENTENCE_TRANSFORMERS_DEVICE=cpu` + `CUDA_VISIBLE_DEVICES=""` +
  `PYTORCH_ENABLE_MPS_FALLBACK=1` + `TOKENIZERS_PARALLELISM=false` +
  `SULCI_SMOKE_FAST=1` before invoking each smoke script. Reduces total
  smoke wall time on M2/M3 laptops from ~8 min to ~30 s by skipping the
  MPS warm-up pass on each of the four smoke processes. Default
  `make smoke` and `make checkin` are unchanged — CI continues to
  exercise the accelerator path on macos-latest matrix rows. Full
  rationale + alternatives-considered documented in
  [`docs/architecture/adrs/0002-smoke-fast-cpu-mode.md`](docs/architecture/adrs/0002-smoke-fast-cpu-mode.md).
  `make checkin` success message now points macOS contributors at
  `make checkin-fast` explicitly.

### Fixed

- **The emitted `CacheEvent` can no longer disagree with the answer the caller
  received.** This is the reason #34 exists, and it is a correctness fix, not an
  ergonomic one.

  Before this release, a caller who wanted a threshold other than the instance
  value had exactly one option: let `Cache` return a hit at *its* threshold, then
  throw the hit away. sulci-platform's gateway did precisely that. The effect:

  ```
  the LIBRARY decided CacheEvent.cache_hit   (at the instance threshold, 0.65)
  the CALLER  decided what the customer saw  (at the effective threshold, 0.85)
  ```

  Two numbers, two decisions. For similarity in `[0.65, 0.85)` the library
  emitted **`event_type="hit"`** while the customer received a **miss** — so
  Stripe meter events, `usage_daily` rollups, dashboard hit rates and per-entry
  hit counters all recorded a hit that never happened. Present since v0.6.0.

  The library now filters at the effective threshold itself, so the event is
  derived from the same decision that produced the answer. The gateway's
  post-filter is deleted.

- **A threshold below the instance value is now reachable.** Previously the ANN
  search discarded those candidates before any caller could see them, so a
  per-call threshold *lower* than the instance value was not merely unhonoured —
  it was unreachable. It now reaches the backend unchanged.

- **`examples/langchain_example.py` and `examples/llamaindex_example.py`
  now fail fast with a useful message when an API key is rejected** —
  extends the pattern shipped in v0.5.4 (`anthropic_example.py` +
  `async_example.py`, sulci-oss #20) to the two multi-provider integration
  examples. Both now catch `AuthenticationError` (matched by class name to
  avoid hard-importing `openai` / `anthropic` — they're optional deps),
  print a one-line `"<Provider> rejected the API key (HTTP 401). Verify
  your key at <URL>. Falling back to mock LLM for the rest of this demo."`
  message on first rejection, flip an internal `_key_state["rejected"]`
  sentinel, and route all subsequent LLM calls in the run to the deterministic
  mock. Same sentinel + fallback shape as v0.5.4. The rest of the demo
  still runs so the reader gets to see semantic hits, context blending, and
  the summary stats even with a stale key. Previously a stale or wrong key
  surfaced as a raw `HTTPStatusError` traceback mid-output.

  In the LangChain example this involved refactoring the mock LLM out of
  the `if _llm is None:` branch to top-level so the rejected-key path can
  reach it too. In the LlamaIndex example, the mock class had to move to
  top level and become abstract-method-complete (all `complete` / `chat` /
  `stream_*` / `a*` variants) so `SulciCacheLLM(llm=_MockLLM(), ...)` can
  wrap it as a genuine drop-in replacement for the real provider LLM
  mid-run.

### Docs

- **`sulci.connect(prompt=False)` — explain the sustained default** rather
  than promise the v0.6.0 flip that v0.5.3's CHANGELOG note pre-committed
  to. Updates the docstring in `sulci/__init__.py::connect()` and adds a
  clarifying note in the `[0.5.3]` CHANGELOG section. The full OSS-Connect
  chain (SDK device-code client D12 in v0.5.3, gateway endpoints D4/D4.5/D5
  in sulci-platform PR #51 shipped 2026-05-04, dashboard `/oss-connect`
  page D7 in sulci-platform PR #67 shipped 2026-05-05, cutover 2026-05-08)
  has been live end-to-end for two months. The default nonetheless stays
  `prompt=False`, and this change makes that decision permanent and
  auditable rather than a stale promise. Rationale for keeping opt-in as
  the default:
    1. **Non-interactive default is the safe default** for a library called
       from LangChain / LlamaIndex agents, FastAPI request handlers,
       LangGraph nodes, and CI runners — none of which have a tty or a
       browser. `prompt=True` at import time would block those callers on a
       15-minute device-code timeout with no visible cause.
    2. **v0.7.0 shipped `Cache()` auto-connect** — passing an `api_key=` to
       the `Cache` constructor now attaches telemetry automatically, which
       is the ergonomic "make it easy" path users actually reach for. That
       covers the goal the pre-committed flip was aimed at without
       introducing a blocking browser prompt as an import-time side effect.
    3. **Explicit `prompt=True` remains a first-class supported call** —
       nothing changed there; users on interactive machines can still opt
       in per call with one keyword argument.

  No API or behavior change from v0.7.4; just documentation truth-in-labeling.

### Notes

- **The public `Backend` protocol is UNCHANGED.**
  `Backend.search(embedding, threshold, ...)` has accepted a per-call threshold
  since v0.4.0 — `Cache` simply never passed anything but `self.threshold` to it.
  No custom backend needs updating; the conformance suite is untouched. This is
  why the fix is a minor, not a major.

- **Validation:** a threshold outside `[0.0, 1.0]` raises `ValueError`. It can
  never be satisfied (`>1`) or never be missed (`<0`), so it is a programming
  error, not a runtime condition — and clamping would hide the bug rather than
  surface it. Safe to raise: the value comes from the caller's own code, never
  from data.

- **`0.0` is an override, not an inherit.** The resolution uses `is None`, never
  `or` — a caller asking to match anything must not silently get the instance
  default.

- **Coordinated release:** requires `sulci-gateway` ≥ 0.8.0, which pins
  `sulci>=0.8.0` as a hard floor. **Publish this to PyPI *before* deploying the
  gateway.** On an older library `Cache.get(threshold=...)` raises `TypeError`,
  the gateway's fail-soft `except` catches it, and every request silently
  degrades to a cache miss — the service stays up and the hit rate goes to zero.

### Known gap (unchanged by this release)

- `AsyncCache.aget()` still does not accept `tenant_id` or `plan`, though
  `Cache.get()` has since v0.4.0 / v0.5.6. The docs claim `AsyncCache` mirrors
  every `Cache` method; it does not. Filed separately — out of scope here.
  **→ Closed in [0.8.1](#081--2026-07-16--asynccache-partition-kwarg-parity-tenant_id--plan)**
  (#108): `aget` / `aset` / `acached_call` and the sync passthroughs now
  forward `tenant_id` / `plan` (+ `metadata` on set), and the "mirrors every
  method" claim is true again.

---

## [0.7.4] — 2026-07-06 — SULCI_GATEWAY on cloud backend + CHANGELOG housekeeping

### Fixed

- **`SULCI_GATEWAY` env var now redirects cache traffic too** (closes the
  v0.5.5 `#TBD-2` follow-up). Previously the env var only redirected
  telemetry POSTs; `Cache(backend="sulci")` cache reads and writes
  continued hitting `https://api.sulci.io` regardless of `SULCI_GATEWAY`,
  creating a split-brain state on a non-production gateway (telemetry
  to that gateway, cache traffic to prod). `sulci/backends/cloud.py::__init__`
  now honors the env var as the second rung in a 3-tier precedence chain:
    1. explicit `gateway_url=` kwarg (VPC customers, unchanged)
    2. `SULCI_GATEWAY` env var (new)
    3. `https://api.sulci.io` default

  Env var is read at instance construction time, not import time, so
  `os.environ["SULCI_GATEWAY"] = "..."; Cache(...)` works without needing
  to set the var before `import sulci`. Backward-compatible: explicit
  `gateway_url=` still wins, so anyone currently passing the kwarg is
  unaffected. Six new tests in `tests/test_cloud_backend.py::TestConstruction`
  lock in the precedence chain, including a regression guard against a
  future refactor that would promote the read to module level.
  (sulci-oss #106)

### Docs

- Restored missing `## [0.6.5]` and `## [0.5.2]` version headers to
  CHANGELOG.md (sulci-oss #105). Both versions shipped and their bodies
  were documented, but the `## [X.Y.Z]` headings had been dropped,
  leaving content under wrong parent versions and breaking GitHub
  anchor links `#065` / `#052`. Zero content changes — only headings
  added, plus one missing `---` separator above 0.6.5.

---

## [0.7.3] — 2026-06-06 — Release integrity: PyPI Trusted Publishing (OIDC)

No library changes — `sulci==0.7.3` is 0.7.2 plus the version bump. This
release exists to live-verify the new credential-free publishing path.

### Changed

- **`publish.yml` publishes via PyPI Trusted Publishing (OIDC).** The
  publish job now declares `environment: pypi` + `permissions: id-token:
  write` and uploads with `pypa/gh-action-pypi-publish@release/v1` — no
  password input, no `twine`. The long-lived `PYPI_TOKEN` was deleted from
  repo secrets **and revoked on PyPI** (the `sulci-github-actions`
  all-projects token). Releases can now only originate from this repo's
  `publish.yml` on a `v*` tag. PEP 740 attestations are generated
  automatically — **0.7.3 is the first attested release** (verified on the
  PyPI file listing and the repo Attestations panel). (PR #100; live
  verification: Publish to PyPI run #48 on tag `v0.7.3`.)

### Added

- **`.gitleaks.toml`** — allowlists the deliberately fake `sk-sulci-*`
  test-fixture credentials so `gitleaks detect --log-opts="--all"` is a
  clean, usable gate. Full-history scan 2026-06-05: 148 commits, 7 hits,
  all fixtures, zero real secrets.
- **`docs/OSS_BOUNDARY_POLICY.md`** — the per-PR checklist for what may
  never land in sulci-oss (fleet-derived tuning, billing/quota/plan logic,
  platform internals) plus the release-integrity runbook this release
  executed.

---

## [0.7.2] — 2026-06-05 — Per-entry hit attribution, agent benchmark mode, agent examples

> Note: no 0.7.1 was published to PyPI — the fixes below that reference
> 0.7.1-era behavior shipped here.

### Added

- **Per-entry hit attribution (`v0.7.2`)** — three additive pieces enabling
  downstream consumers (sulci-platform's Top Queries pipeline) to count how
  many times each cached entry is actually SERVED, aligning the dashboard's
  "Hits" column with the hit-rate stat computed from the same events:
  - `QdrantBackend.store()` writes a `created` timestamp in the payload, so
    aggregators can report an honest "last seen" for entries never served.
  - `QdrantBackend.search_match()` — like `search()`, plus the matched
    entry's STORED query text as a third element. `search()` keeps its
    2-tuple contract by delegating; the `Backend` protocol and the other
    backends are untouched (feature-detected via `hasattr`).
  - `CacheEvent.matched_query_hash` — populated on hits when the backend
    exposes `search_match()` (additive-with-default per ADR 0005, same
    pattern as `plan` in v0.5.6). Privacy: a hash, never text, and
    deliberately NOT on the sink allowlist — `TelemetrySink` and
    `RedisStreamSink` scrub it, so it is consumable only by in-process
    sinks injected by the caller.
  - `sulci.sinks.query_hash()` — the hash scheme (sha256, first 32 hex
    chars), exported as a documented cross-repo contract and pinned with a
    literal-value test on both sides.
  - New test module `tests/test_hit_attribution.py` (12 tests against
    embedded Qdrant).

- **`benchmark/run.py --agent` — measured agent-workload deduplication.** New
  benchmark mode simulates 50 sessions × 200 LLM-call dispatches drawn from a
  realistic workload distribution (45% structural, 35% semi-structural, 20%
  novel) and reports per-session hit rate, cold→warm progression, per-category
  breakdown, and the headline `200 dispatches → X misses` framing that maps
  directly to homepage agent positioning.
  - New CLI flags: `--agent`, `--agent-sessions N` (default 50),
    `--agent-dispatches N` (default 200), `--agent-threshold F` (default 0.85).
  - Synthetic mode (TF-IDF, default) is regression-gated via the new
    `benchmark/baseline.json` `agent_workload` block — locked to 8 metrics
    including aggregate hit rate, cold/warm session rates, per-category
    breakdowns, and p50/p95 misses-per-session.
  - Real-MiniLM mode (`--agent --use-sulci`) produces the conservative
    headline number cited externally (~60-75% aggregate hit rate vs ~95%
    TF-IDF upper bound).
  - Real-Anthropic mode (`--agent --use-sulci --use-claude`) adds measured
    LLM latency + dollar cost saved — the launch-post anchor.
  - New Makefile target: `make benchmark-agent` runs the agent benchmark +
    verifies against baseline. Daily `make checkin` is unchanged — the
    verifier graceful-skips when `agent_summary.json` is absent.
  - Outputs `agent_summary.json` + `agent_per_session.csv` to
    `benchmark/results/`.

### Fixed

- **`Cache.stats()['saved_cost']` now populates for users of the raw
  `get()`/`set()` API (closes #88).** Previously `saved_cost` only
  incremented inside `cached_call()`, which left LangChain integrations —
  the most common high-traffic path, via `set_llm_cache(SulciCache(...))`
  — reporting $0 saved indefinitely. `Cache.__init__` now accepts
  `cost_per_call: float = 0.005`; `get()` contributes that amount to
  `saved_cost` on every hit. `cached_call()` continues to support a
  per-call override (signature changed: default now `None` instead of
  `0.005`, meaning "use the Cache's setting"); explicit overrides apply
  as a delta to preserve identical numeric output for the existing
  `cached_call(cost_per_call=X)` pattern.

  Behavior change worth noting: pre-v0.7.1, `Cache().get()` alone left
  `saved_cost` at $0; now it adds $0.005 per hit (using the default).
  Opt out with `Cache(cost_per_call=0)` to preserve old semantics.
  All other paths produce identical numeric output to v0.7.0.

- **No more `FutureWarning` from sentence-transformers v3+ (closes #89).**
  `sulci/embeddings/minilm.py` now uses `get_embedding_dimension()` when
  available, falling back to the deprecated `get_sentence_embedding_dimension()`
  on sentence-transformers v2.x. The warning was harmless but appeared on
  every smoke run since the v3 upgrade earlier this year, polluting the
  examples output.

### Added

- **`examples/agent_example_crewai.py`** — CrewAI + Sulci agent demo with
  multi-shot warm-up loop. Builds a 2-agent Crew (researcher + writer) with
  a sequential task chain, runs it 3 times against the same topic, and
  prints per-run + aggregate cache stats showing the same cold → warm → hot
  pattern as the LangGraph example. Real Anthropic via the CrewAI `LLM`
  wrapper when `ANTHROPIC_API_KEY` is set; deterministic `BaseLLM` mock
  when not.
  - Demonstrates the BaseLLM-subclass integration pattern (in contrast to
    LangGraph's `set_llm_cache()` global-cache pattern). The same recipe
    works for any non-LangChain agent framework: subclass the framework's
    LLM base, intercept `call()`, route through `cache.get()`/`cache.set()`.
  - Suppresses CrewAI's first-run telemetry opt-in dialog and OTEL upload
    by setting `CREWAI_TRACING_ENABLED=false`, `CREWAI_TELEMETRY_OPT_OUT=true`,
    `OTEL_SDK_DISABLED=true` at module load. Users who want CrewAI tracing
    can re-enable it in their own code.
  - Registered in `scripts/run_examples.py` (LLM-using examples block)
    so `make checkin` exercises it on every dev run.
- **`examples/agent_example_langgraph.py`** — LangGraph + Sulci agent demo
  with multi-shot warm-up loop. Builds a 2-node ReAct-style graph (planner →
  actor), runs the same research task 3 times, and prints per-run + aggregate
  cache stats. Demonstrates the agent-workload value prop concretely
  (planner/reflector inner-loop dedupe) that GA-era homepage messaging
  references. Real Anthropic via `ANTHROPIC_API_KEY` when set; falls back to
  a deterministic `BaseChatModel` mock so the demo runs in CI / sandboxes
  without a key.
  - Documents the install pattern: `pip install "sulci[sqlite,langchain]" langgraph langchain-anthropic`.
  - Uses `set_llm_cache(SulciCache(context_window=4, threshold=0.85, ...))`
    so every LLM call in the LangGraph automatically routes through Sulci —
    no LangGraph-specific code needed.
  - Subclasses `SulciCache` as `CountingSulciCache` to expose per-run
    hit/miss counters for live demo visibility. Production code should use
    `SulciCache` directly and read aggregate numbers from `cache.stats()`.
  - Filename namespaces the framework explicitly (`agent_example_langgraph.py`)
    so future `agent_example_crewai.py` and `agent_example_autogen.py` siblings
    can land without disturbing existing references.

---

## [0.7.0] — 2026-05-26 — Cache() auto-connects telemetry when an api_key is resolvable

> Minor release closing a long-running footgun across **all tiers**
> (OSS-Connect, Pro, Business): pre-0.7.0, constructing
> `Cache(backend="sulci", api_key=...)` registered the key for cache backend
> auth but did **not** enable the telemetry flush path. The four
> telemetry-backed dashboard panels — TrendChart, AuditEventsTable,
> DeploymentsTable, the Active-SDKs counter — stayed empty until the user
> separately called `sulci.connect()`. The aggregate stat cards (Cost Saved,
> Hit Rate, Requests, Quota) populated normally via the cache event pipeline,
> producing a half-broken dashboard that looked like a product bug.
>
> The footgun was identical for paid managed-tier customers: a $29/mo Pro
> tenant following the documented `Cache(backend="sulci", api_key=...)`
> quickstart would land on `ProOverview` with a blank trend chart and empty
> audit feed immediately after upgrade.
>
> v0.7.0 unifies the opt-in rule per §5.2 trust-boundary spec and
> sulci-oss ADR 0001 (mirror: sulci-platform ADR 0021):
>
>     If api_key is resolvable AND telemetry=True (default) → telemetry flows.
>
> One sentence. Three personas covered (paid managed, OSS-Connect, pure
> self-hosted). One canonical quickstart shape everywhere.

### Changed — Cache() auto-connects telemetry

- `Cache.__init__` now auto-calls `sulci.connect()` when **all three** hold:
  1. `self._telemetry` is `True` (the constructor default; explicit
     `telemetry=False` opt-out remains and wins),
  2. an api_key is resolvable from any of `{kwarg, SULCI_API_KEY env,
     module-level _api_key set by a prior connect()}`,
  3. `sulci._telemetry_enabled` is still `False` (no prior `connect()` has
     run — the user's earlier explicit `telemetry=False` choice survives).
- Auto-connect runs with `prompt=False` so it never blocks Cache
  construction on a 15-minute device-code timeout. Users who want the
  device-code flow continue to call `sulci.connect(prompt=True)` explicitly
  before constructing a Cache; the "already connected" short-circuit
  preserves that ordering.
- Auto-connect failures **never crash Cache construction**. The cache
  itself stays fully functional; only telemetry stays disabled, and a
  WARNING is logged on the `sulci` logger naming the exception type +
  message and pointing the operator at `sulci.connect()` to retry.

### Why this is not a breaking change

- The semantic contract — *passing an api_key is explicit opt-in to
  telemetry* — was already documented in §5.2 trust-boundary spec via the
  "or set SULCI_API_KEY" clause. v0.7.0 makes the kwarg path behave
  identically to the env-var path that was already an authorized opt-in
  signal.
- Users who want the prior "cache without telemetry" shape have a clean,
  documented opt-out: `Cache(backend="sulci", api_key=..., telemetry=False)`.
  That kwarg has existed since the cloud backend shipped (v0.6.x); v0.7.0
  doesn't change its semantics, only makes it more useful as an explicit
  opt-out anchor.
- Existing `sulci.connect()` callsites are unchanged. The short-circuit
  at `_telemetry_enabled is False` (rung 3 above) means any prior
  `connect()` invocation wins — including `connect(telemetry=False)`.

### Canonical one-line quickstart (new)

The pattern that now works for every tier and every backend:

```python
from sulci import Cache

cache = Cache(
    backend = "sulci",                # or "sqlite"/"chroma"/etc. for OSS-Connect
    api_key = "sk-sulci-...",         # or set SULCI_API_KEY env var
)

cache.get("hello")  # populates the entire dashboard
```

`sulci.connect()` remains as the canonical entry point for two advanced
flows: the OSS-Connect device-code browser onboarding
(`sulci.connect(prompt=True)`), and the "register key without constructing
a Cache yet" boot pattern (`sulci.connect()` at module load, Cache instances
spawn later in worker threads).

### Added — Tests

- `tests/test_connect.py::TestCacheAutoConnect` — 8 new tests covering:
  kwarg trigger, env-var trigger with local backend, no-api-key short-circuit,
  `telemetry=False` opt-out, prior-connect-with-telemetry-False respect,
  prior-connect-no-re-call, connect-failure-does-not-crash-Cache, and the
  default-backend-no-key regression guard.
- Total test count: 488 → 496 passed (8 new), 30 skipped (unchanged).

### Added — Documentation

- `docs/architecture/adrs/0001-cache-auto-connect-telemetry.md` —
  decision capture, mirroring sulci-platform ADR 0021. First ADR in the
  sulci-oss repo; `docs/architecture/adrs/README.md` introduces the registry
  with the same conventions used in sulci-platform (sequential, never
  renumbered, ISO date-stamped going forward).
- `README.md` § "Sulci Cloud — zero infrastructure option" rewritten to
  show the auto-connect quickstart as primary. Advanced `sulci.connect()`
  patterns moved into a clearly-flagged subsection. Key resolution order
  table updated to reflect three equivalent opt-in signals (kwarg, env,
  prior `connect()`).

### Coordinated release

`sulci-cache==0.7.0` ships alongside `sulci-gateway==0.7.0` in the
sulci-platform repo. The gateway version bump is purely operational —
no behavioral change on the gateway side, since the auto-connect logic
lives entirely in the SDK. Bumping both to the same `0.7.0` marker
keeps the canonical version cross-reference clean in docs and support
conversations.



---

## [0.6.5] — 2026-05-13 — Resolution-path logging in `connect()` + `~/.sulci/config` age-gate (90 days)

> Patch release closing the two sulci-oss follow-up issues filed during
> the v0.6.x close-out (#79, #80). Both target the same surface — the
> four-rung api_key resolution chain in `sulci.connect()` — and the same
> failure mode: silent fallback to a stale key with no signal to the
> caller. Together they make "which key is the SDK actually using?"
> answerable without raw SQL access to the gateway, and they prevent
> stale persisted keys from winning the resolution race in the first
> place.

### Added — Resolution-path logging (closes #79, PR #82)

- `sulci.connect()` emits an INFO-level log line on the `sulci` logger
  indicating which resolution rung supplied the key:
sulci.connect: using explicit api_key argument (prefix=sk-sulci-abcd)
sulci.connect: using SULCI_API_KEY env var (prefix=sk-sulci-efgh)
sulci.connect: using persisted ~/.sulci/config (prefix=sk-sulci-ijkl, mtime=2026-05-13T14:23:00+00:00)
sulci.connect: using device-code flow result (prefix=sk-sulci-mnop)

- For the config rung, the file's mtime is included — knowing *when*
  the config was written is the single most useful diagnostic for
  stale-key cases.
- Default Python logging level (WARNING) keeps INFO lines quiet. Opt in
  with `logging.getLogger("sulci").setLevel(logging.INFO)` when
  debugging "wrong key" or "telemetry not arriving" issues.
- Two new internal helpers in `sulci/__init__.py`:
  - `_key_prefix(api_key)` — first 16 chars, enough to identify in
    logs, not enough to use as a credential
  - `_config_file_mtime()` — ISO mtime of `~/.sulci/config`, or `None`
    on any failure mode (file missing, permission, etc.)
- The "no key resolved" case emits a DEBUG line (not INFO) — fine
  behavior when `prompt=False`, not worth INFO-level attention.

### Added — Config staleness guard (closes #80, PR #83)

- `sulci/config.py::update()` now auto-stamps a `written_at` UTC ISO-8601
  timestamp whenever `api_key` is among the fields being written. Other
  field writes (e.g. `machine_id`-only via `get_machine_id()`) do not
  stamp — those are not authentication events.
- `sulci/__init__.py::_read_key_from_config()` now refuses to use
  `~/.sulci/config` entries that are stale. Three reject paths, all
  returning `None` and emitting WARNING with remediation text:
  - **Missing `written_at`** — config predates v0.6.5, age can't be
    verified, treated as stale
  - **Older than 90 days** (`_CONFIG_MAX_AGE_DAYS`) — over threshold
  - **Unparseable `written_at`** — corrupt or future-incompatible
- WARNING example:
sulci.connect: ~/.sulci/config is 127 days old (written
2026-01-06T10:30:00+00:00; threshold 90 days) — treating as stale
and skipping. Re-run with sulci.connect(prompt=True) to refresh,
or pass api_key=... explicitly.

### Why this matters

During the v0.6.x close-out debugging session (2026-05-13), an operator
had three different keys across three locations: an explicit arg in a
test script, `SULCI_API_KEY` env var set to a key from a previous
account, and `~/.sulci/config` with yet another stale key. Any no-args
`sulci.connect()` call silently picked whichever key was first in the
fallback chain. Multiple hours of debugging time were spent diagnosing
this. The v0.6.5 changes make the same diagnostic visible in 30 seconds:

```python
import logging
logging.getLogger("sulci").setLevel(logging.INFO)

import sulci
sulci.connect()
# INFO sulci: using persisted ~/.sulci/config (prefix=sk-sulci-EHPt5T,
#                                              mtime=2026-02-15T14:23:00+00:00)
```

A user seeing a February mtime on a config they thought was current has
their answer in one log line. And under the v0.6.5 rules, a config that
old would have been *skipped* with a WARNING in the first place,
forcing a fresh resolution that picks the actually-current key.

### Backward compatibility

- No API surface changes. Same `sulci.connect(...)` signature, same
  resolution order, same key selection in the fresh-key case.
- **One upgrade-path behavior change**: existing `~/.sulci/config` files
  from v0.6.4 and earlier have no `written_at` field. On the first
  `sulci.connect()` call after upgrading to v0.6.5, those configs are
  treated as stale and skipped, with a WARNING. The user has two paths
  to resolve:
  1. Pass `api_key=` explicitly (immediate bypass)
  2. Re-run with `sulci.connect(prompt=True)` to refresh via device-code

  This forces one fresh re-auth after upgrade, giving us a known-fresh
  key with a known timestamp going forward. The benefit (stale keys
  silently winning resolution races stop happening) substantially
  outweighs the one-time friction.
- The `~/.sulci/config` write format gains a `written_at` field. Reads
  tolerate its absence (treat missing as stale per the rule above).

### Verification

- 6 new tests in `tests/test_connect.py::TestResolutionPathLogging`
  cover each rung's log line, the mtime field, the DEBUG path for
  no-key cases, and the WARNING-default quiet behavior.
- 5 new tests in `tests/test_connect.py::TestConfigAgeOut` cover fresh
  config used (1 day + 90-day boundary), stale config skipped (91 days),
  missing `written_at` treated as stale, and unparseable `written_at`
  treated as stale.
- 4 new tests in `tests/test_config.py::TestWrittenAtStamping` verify
  that `update()` stamps `written_at` only when `api_key` is among the
  fields, and that subsequent api_key writes refresh the timestamp.
- `tests/test_telemetry_lifecycle.py` (v0.6.4 atexit regression suite)
  unchanged — no behavior change to the telemetry pipeline.
- Full `make checkin`: **496 passed, 0 failed, 0 errors, 30 skipped**
  on the v0.6.5 prep branch.
- Benchmark verification: every stateless + context-aware metric
  exactly matches the pre-v0.4.0 baseline (Δ=+0.0000 across the board).

---

## [0.6.4] — 2026-05-12 — Drain telemetry buffer on process exit

> Patch release. Closes the "I ran the snippet, nothing appeared on
> dashboard.sulci.io" failure mode: short-lived processes (CLI commands,
> demo scripts, serverless invocations, test runs) now flush their
> telemetry buffer before exit instead of silently dropping it.

### Changed

- `_start_flush_thread()` now registers an `atexit` hook that drains
  the event buffer on process exit. Previously, the daemon flush
  thread was killed when the main thread exited, losing any events
  buffered since the last 30s tick — which for any process shorter
  than 30 seconds meant *all* events.

### Why this matters

Before v0.6.4: running the /why-connect demo snippet (or any script
shorter than 30 seconds) showed no telemetry on dashboard.sulci.io. The
script exited before the first 30-second flush tick fired, and the
daemon thread died with the buffer intact. Workaround required adding
`time.sleep(35)` to scripts — fine for development, broken for
serverless/CLI use cases where it's not feasible.

After v0.6.4: the same script flushes its buffer at process exit
(typically within a few hundred milliseconds), then exits cleanly.
Telemetry appears on the dashboard within ~1-2 seconds of script
completion.

### Verification

A new behavioral test `tests/test_telemetry_lifecycle.py::
TestAtexitFlush::test_flush_on_exit_drains_buffer` mocks the HTTP
layer, emits an event, runs `atexit._run_exitfuncs()`, and asserts
the POST to `/v1/telemetry` was made. Catches future regressions
where someone removes the atexit hook or changes the flush thread
to non-daemon (which would block process exit instead).

### Backward compatibility

- No API surface changes. Same `sulci.connect(...)` signature.
- Long-running services (web servers, batch jobs, the benchmark
  suite) are unaffected — the existing 30-second flush loop continues
  to run identically. The atexit hook only fires once, at process
  exit, and is a no-op if telemetry is disabled.
- The atexit handler is wrapped in try/except to preserve the
  "telemetry never raises" contract. A stalled gateway at exit will
  delay process termination by httpx's default timeout but won't
  crash the process.

---

## [0.6.3] — 2026-05-12 — Promote `httpx` to mandatory dependency (closes B1)

> Patch release. Closes a packaging gap that was open since the first
> release: `pip install sulci` alone now ships what it needs to call
> `sulci.connect()` and use `Cache(backend="sulci")`. Previously `httpx`
> lived only in the `[cloud]` extra, so bare-install users hit silent
> telemetry failures and loud `ModuleNotFoundError` on the cloud backend.

### Changed

- `httpx>=0.27.0` is now a mandatory dependency (was `[cloud]`-extra-only).
- The `[cloud]` extra is preserved as a back-compat no-op so existing
  `pip install "sulci[cloud]"` install commands keep working without
  warnings.

### Why

`pip install sulci` on a fresh environment historically produced three
asymmetric outcomes depending on which code path the user hit first:

| User action                                | Pre-fix behavior |
|---|---|
| `Cache(backend="sqlite")`                  | Loud `ImportError` with helpful "install `sulci[sqlite]`" message (via the existing `sulci/embeddings/minilm.py` try/except wrapping). |
| `Cache(backend="sulci", api_key=…)`        | Loud but unhelpful `ModuleNotFoundError: No module named 'httpx'` from the top-of-module import in `sulci/backends/cloud.py`. |
| `sulci.connect(api_key=…)`                 | **Silent** failure: the telemetry path is contractually "never raise"; the missing-httpx ImportError is swallowed by the flush thread. User sees no error, but their deployment never appears on `dashboard.sulci.io`. |

The third outcome is the worst — it looks like everything works but the
user gets zero signal that anything's wrong. Promoting `httpx` to
mandatory deps eliminates all three failure modes at once.

Cost: ~150KB on disk, no transitive bloat. The heavier embedding stack
(`sentence-transformers` ~500MB with torch) remains in per-backend
extras because it's only needed for local-embedding backends.

### Verification

The B1 closure is verified by `tests/integration/flows/flow_2_e2e.py`
running on `pip install sulci` (no extras) in a clean venv: the
SulciCloudBackend construction succeeds and the wire-shape assertions
hold.

### Backward compatibility

- `pip install "sulci[cloud]"` keeps working (no warning, no change in
  resolved package set — pip dedupes the redundant httpx declaration).
- All other `pip install sulci[…]` extras keep working.
- No SDK-side API changes.

---

## [0.6.2] — 2026-05-11 — GDPR-adjacent fix: `cache.clear()` and `cache.delete_user()` now actually delete (sulci-oss #103 SDK companion)

> Patch release. Closes the SDK half of the cross-repo `cache.clear()` /
> `cache.delete_user()` bug — companion to **sulci-platform #103** which
> shipped the gateway-side DELETE routes the same day. With both halves
> live, customer requests for cache wipe or user-data deletion now
> actually delete data on the server instead of being silently swallowed.

### What was broken

Since v0.3.0 (~14 months) the SDK's `SulciCloudBackend.delete_user(id)` and
`.clear()` sent HTTP DELETEs to two paths that **never existed** on the
gateway:

  - `DELETE /v1/user/{user_id}` — gateway returns 404
  - `DELETE /v1/cache`          — gateway returns 404

Each method wrapped the call in `try: ... except Exception: pass`, so the
404 was silently swallowed and the method returned `None` — looking like
success to the calling app. **The customer-visible effect was a
success-shaped no-op for a GDPR-relevant operation:** a user requesting
deletion of their cached responses got `None` back (which the app could
not distinguish from success), but the data stayed in the gateway's
managed Qdrant.

The bug was masked from discovery for ~14 months by sulci-oss #62 (a
separate payload-contract mismatch that 422'd every cloud cache call
before any of these DELETEs would have mattered). Once #62 closed in
v0.6.0 (2026-05-11) and cloud transport actually started reaching the
gateway, the DELETE silent-404 became load-bearing for customer GDPR
compliance.

### Fixed

- **`sulci/backends/cloud.py:delete_user(user_id)`** now sends
  `DELETE /v1/cache/user/{user_id}` (the gateway's canonical route per
  sulci-platform #103). Path was `/v1/user/{user_id}` pre-fix.

- **`sulci/backends/cloud.py:clear()`** now sends `DELETE /v1/cache/clear`
  (canonical route per sulci-platform #103). Path was `/v1/cache` pre-fix.

- **Failures no longer silent.** Both methods previously wrapped the
  HTTP call in `try: ... except Exception: pass`, swallowing every
  failure mode including the 404. Both now use
  `except Exception as e: log.warning(...)` instead — the contract is
  still that neither method raises (preserves the v0.6.x non-crashing
  guarantee), but customers and operators can now see deletion failures
  in standard application logs. `log` is `logging.getLogger(__name__)`,
  so the warnings inherit whatever logging config the calling app
  already uses.

- **Vendored gateway contract extended.** Two new pydantic models
  added to `tests/test_cloud_backend.py::_GatewayContractModels`:
  `CacheClearResponse` and `CacheDeleteUserResponse`. These pin the
  gateway's DELETE-route response shapes so future drift in either
  the SDK or the gateway fails CI loudly rather than silently
  mis-deserializing in production — the same pattern v0.6.0 introduced
  for the GET/SET request contracts (closes the same class of bug at
  one layer up).

### Tests

- **`tests/test_cloud_backend.py::TestDeleteAndClear`** rewritten (4
  tests → 8 tests). New tests:
  - `test_delete_user_posts_to_canonical_path` and
    `test_clear_posts_to_canonical_path` — assert the corrected URLs
    (`/v1/cache/user/{id}` and `/v1/cache/clear`).
  - `test_delete_user_logs_warning_on_failure` and
    `test_clear_logs_warning_on_failure` — assert `log.warning` is
    called on `httpx` errors, replacing the pre-v0.6.2 silent-swallow
    behavior.
  - `test_delete_user_does_not_raise_on_failure` and
    `test_clear_does_not_raise_on_failure` — preserved as
    contract-pin tests: even with warnings, the methods still never
    crash the customer's app.
  - `test_delete_user_response_round_trips_through_CacheDeleteUserResponse`
    and `test_clear_response_round_trips_through_CacheClearResponse` —
    vendored-contract round-trip checks for the gateway's DELETE
    response shapes.

- **`tests/test_cloud_backend.py::TestCanonicalGatewayPaths::test_no_legacy_paths_in_source`**
  extended: now asserts cloud.py contains zero references to the
  pre-v0.6.2 broken DELETE paths (`"/v1/user/"` and the bare `"/v1/cache"`
  as a complete URL string). This catches future regressions where a
  new method is added but a `/cache/` prefix is forgotten.

### Notes for upgraders

- This is a **patch release** — no API surface changed. The contract for
  `delete_user(user_id) -> None` and `clear() -> None` is preserved.
  Drop-in upgrade from 0.6.1 → 0.6.2 with no code changes needed.
- If you were relying on the pre-fix silent-failure behavior for any
  reason (e.g., calling `delete_user` from a path where you didn't want
  log lines), the new `log.warning` may appear in your logs when the
  gateway is unreachable or returns an error. To suppress, configure
  your logging to silence the `sulci.backends.cloud` logger.
- If you were running pre-v0.6.0 (and therefore pre-v0.6.2 by extension),
  none of this matters — sulci-oss #62 prevented every cloud cache call
  from succeeding anyway. The GDPR risk only materialized for customers
  who upgraded to v0.6.0 + v0.6.1 between 2026-05-11 and now. The window
  is narrow.

---

## [0.6.1] — 2026-05-11 — Fix cloud-only install path (sulci-oss #60)

> Patch release. Closes a v0.6.0 install-path gotcha discovered during the
> v0.6.0 release smoke test: `pip install "sulci[cloud]==0.6.0"` followed by
> `Cache(backend="sulci", api_key=...)` crashed at construction with
> `ImportError: sentence-transformers not found`. The cloud extra correctly
> declares only `httpx>=0.27` (no sentence-transformers, since the cloud
> transport doesn't do local embedding), but `Cache.__init__` eagerly
> loaded a local `MiniLMEmbedder` regardless of which backend was selected.
>
> After this patch, `pip install "sulci[cloud]"` is enough to use
> `Cache(backend="sulci", ...)` end-to-end. Self-hosted backends are
> unaffected — they continue to load their embedder eagerly at construction
> time, identical to v0.6.0 behavior.

### Fixed

- `Cache.__init__` defers the local `Embedder` load when the backend is a
  cloud transport. Construction order is now: (1) load backend, (2) detect
  remote transport via `hasattr(backend, "remote_get")`, (3) skip embedder
  load when the flag is set. `self._embedder` stays `None` on the cloud
  path; every read of it (in `_context_vec`, the self-hosted branches of
  `Cache.get` / `Cache.set`, and the `cached_call` hit-record path) is
  already gated by `self._is_remote_transport` or sits inside the
  self-hosted `else:` branch. Closes sulci-oss
  [#60](https://github.com/sulci-io/sulci-oss/issues/60).

- `cached_call` hit-record session-tracking path now skips when
  `_is_remote_transport` is True. Mirrors the same-pattern guard
  (`raw_vec is not None`) already present in `Cache.set`. Without this
  guard, a cache hit on a session-aware cloud `Cache` (`backend="sulci"` +
  `context_window > 0`) would crash on `None.embed(query)`. Surfaced by
  code-path audit during the #60 fix; no customer report (the combination
  is unusual since cloud-tier session tracking happens on the gateway side).

- Friendlier error when constructing a cloud `Cache` without `httpx`
  installed: `_load_backend("sulci", ...)` now catches the
  `ModuleNotFoundError` from `import httpx` inside
  `sulci/backends/cloud.py` and re-raises with guidance to
  `pip install "sulci[cloud]"`. Pre-v0.6.1 surfaced as a bare
  `ModuleNotFoundError: No module named 'httpx'` — accurate but unhelpful.

### Tests

- New `TestCloudTransportNoLocalEmbedder` class in `tests/test_core.py` —
  4 tests covering: (a) constructing `Cache` with a fake remote-transport
  backend (object with `remote_get` + `remote_set` methods) leaves
  `self._embedder` as `None`; (b) `Cache.get` round-trips through
  `remote_get` without touching the embedder; (c) `Cache.set` round-trips
  through `remote_set` without touching the embedder; (d) `cached_call`
  hit-record session path skips embed call on remote transport. Uses the
  same offline `_FakeBackend` injection pattern as `TestInstanceInjection`
  (added in v0.6.0 PR #64) — no live gateway, no sentence-transformers
  import required.

### Behavior preserved (regression guard)

- Self-hosted `Cache(backend="sqlite", ...)`, `Cache(backend="chroma", ...)`,
  etc. still load `MiniLMEmbedder` eagerly at construction time — no
  behavior change. The pre-existing test suite (469 tests, all green on
  v0.6.0) continues to pass identically — the conditional only fires
  when the backend exposes the `remote_get` / `remote_set` duck-type
  protocol that v0.6.0 introduced.

---

## [0.6.0] — 2026-05-11 — Cloud transport finally works (umbrella #63)

> Brings the cloud backend end-to-end alive for the first time since v0.3.0.
> Three coordinated PRs under sulci-oss umbrella
> [#63](https://github.com/sulci-io/sulci-oss/issues/63):
> [#64](https://github.com/sulci-io/sulci-oss/pull/64) (Embedder + Backend
> instance injection in `Cache.__init__`),
> [#65](https://github.com/sulci-io/sulci-oss/pull/65) (cloud transport
> short-circuits local embedding, sends canonical payload),
> sulci-platform [#106](https://github.com/sulci-io/sulci-platform/pull/106)
> (canonical-architecture-v3 diagram aligned with embedder layer reality).
>
> **Customer-visible:** `Cache(backend="sulci")` now returns real cache hits
> instead of the silent `(None, 0.0)` it had been returning for ~14 months.
> Pre-v0.6.0 the SDK sent a payload the gateway 422-rejected (post-v0.5.7;
> 404'd pre-v0.5.7) and the SDK's outer `except Exception:` swallowed the
> error. v0.6.0 sends the canonical wire payload, the gateway accepts it,
> and the platform-side library does the embedding via `EmbedServiceEmbedder`.
> Self-hosted backends (chroma, qdrant, faiss, redis, sqlite, milvus) are
> completely unaffected.

### Added

- `Cache.__init__` now accepts pre-constructed `Embedder` and `Backend`
  protocol instances on the existing `embedding_model=` and `backend=`
  parameters. Previously these accepted only string identifiers
  (`"minilm"`, `"qdrant"`, etc.); injecting custom or platform-managed
  instances required subclassing `Cache` and overriding
  `_load_embedder` / `_load_backend` — the workaround the platform
  ships today as `LibraryBackedCache(sulci.Cache)`. After this change,
  `Cache(embedding_model=my_embedder, backend=my_backend)` works
  natively, and the subclass workaround can retire. Closes sulci-oss
  #34 sub-issues C1c (Embedder instance injection) and C1d (Backend
  instance injection).

- `SulciCloudBackend` gained `remote_get(query, threshold, ...)` and
  `remote_set(query, response, ...)` methods that send the canonical
  `{query, threshold, user_id, session_id}` and
  `{query, response, user_id, session_id, ttl_seconds}` wire payloads
  matching the gateway's `CacheGetRequest` / `CacheSetRequest` pydantic
  models exactly. `Cache.get` / `Cache.set` detect a cloud transport
  (via `hasattr(backend, "remote_get")` set once at `__init__` as
  `self._is_remote_transport`) and route through these methods directly,
  skipping `self._embedder.embed()` entirely — the gateway-side library
  does the embedding via its injected `EmbedServiceEmbedder`. Closes
  sulci-oss #62 (`SulciCloudBackend` violates ADR 0008).

### Changed

- Type signatures loosened on two `Cache.__init__` parameters:
  `backend: str` → `backend: Union[str, Backend]` and
  `embedding_model: str` → `embedding_model: Union[str, Embedder]`.
  Fully backward-compatible — every existing string-based caller works
  unchanged. The `_load_embedder` / `_load_backend` dispatchers gained
  an `isinstance(x, str)` short-circuit at the top; non-string inputs
  are returned as-is.

- **Behavior change for `Cache(backend="sulci")` users.** Pre-v0.6.0,
  `Cache.get` embedded queries locally and sent the embedding to the
  gateway, which 422-rejected the payload (the SDK silently swallowed
  it and returned `(None, 0.0)` — Issue #62). After v0.6.0, the SDK
  sends the raw query string and the gateway-side library does the
  embedding. **Net effect: cloud-tier customers see actual cache hits
  for the first time since v0.3.0.** Self-hosted backends (chroma,
  qdrant, faiss, redis, sqlite, milvus) are unaffected — they continue
  to receive `embedding` and do local ANN search.

### Removed

- `SulciCloudBackend.search()`, `.store()`, and `.upsert()` methods
  have been removed. These previously implemented the `Backend`
  protocol's vector-search shape, but the cloud backend was never
  actually a backend in that sense — it's a transport for the entire
  `Cache.get/set` call. The methods sent malformed payloads (Issue #62)
  and have never worked end-to-end against the live gateway since
  v0.3.0; any caller using them directly was already getting silent
  failures. Use `remote_get(query, threshold, ...)` and
  `remote_set(query, response, ...)` instead (or call via `Cache.get` /
  `Cache.set`, which now route automatically).

### Tests

- New `TestInstanceInjection` class in `tests/test_core.py` (7 tests)
  covers: instance pass-through identity, mixed string+instance kwargs,
  string-path regression (mocked MiniLM to keep offline-runnable),
  end-to-end `embed()` / `search()` / `store()` round-trips proving
  injected instances are actually used by `Cache.get` / `Cache.set`.

- New `TestRemoteGet` (9 tests) and `TestRemoteSet` (3 tests) in
  `tests/test_cloud_backend.py` replace the pre-v0.6.0 `TestSearch` and
  `TestUpsert` classes — same error-swallow / payload-shape coverage,
  on the new method names + canonical payload contract.

- New `TestCloudTransportShortCircuit` class (8 tests) verifies
  `Cache.get` / `Cache.set` route through `remote_get` / `remote_set`
  when the backend is a cloud transport, never touching the local
  embedder. Uses fake transports + fake embedders so it runs offline.

- `TestCanonicalGatewayPaths` extended (7 tests, up from 4) with
  **payload-contract round-trip assertions** — vendored copies of the
  gateway's `CacheGetRequest` / `CacheSetRequest` pydantic models live
  at `_GatewayContractModels` in the test file, pinned to
  `sulci-platform:shared/models.py` via a sync-comment. Every SDK
  payload is now `model_validate()`-checked against these copies, so
  any future field drift fails CI loudly rather than silently 422'ing
  in production (the failure mode that kept Issue #62 alive since
  v0.3.0). This extends the v0.5.7 URL-pinning lesson — "tests must
  assert what the gateway expects, not what the SDK does" — from URLs
  to JSON payloads.

---

## [0.5.7] — 2026-05-10 — Fix cloud backend URL paths (sulci-oss P0)

Three-string fix to `sulci/backends/cloud.py` aligning the SDK's request
URLs with the gateway's canonical paths. Pre-0.5.7, the cloud backend
POSTed to `/v1/get` and `/v1/set`; the gateway has always exposed
`/v1/cache/get` and `/v1/cache/set`. Every request returned 404, the
SDK's outer `except Exception:` clause swallowed it, and `cache.get()`
returned `(None, 0.0)` — a silent dataplane failure across the entire
managed-cloud tier. Users saw "sulci doesn't seem to be caching anything"
with nothing in their logs to investigate.

### Fixed

- **`SulciCloudBackend.search()`** (`cloud.py:101`) now POSTs to
  `/v1/cache/get` rather than `/v1/get`.

- **`SulciCloudBackend.store()`** (`cloud.py:150`) now POSTs to
  `/v1/cache/set` rather than `/v1/set`.

- **`SulciCloudBackend.upsert()`** (`cloud.py:179`) now POSTs to
  `/v1/cache/set` rather than `/v1/set`. The delete path at `cloud.py:201`
  already used `/v1/cache` and was unaffected.

### Added

- **`TestCanonicalGatewayPaths`** in `tests/test_cloud_backend.py`. Four
  assertions pinning each URL-bearing method (`search`, `store`, `upsert`)
  to the gateway's canonical path, plus a static-source check that catches
  the regression case where a new method is added but the URL prefix is
  forgotten. The class header documents the gateway-side source of truth
  (`gateway/app/main.py` for the prefix, `gateway/app/routes/cache.py` for
  the route decorators) so the contract is auditable from the test file.

### Changed

- **`TestSearch.test_sends_correct_payload`** previously asserted
  `call_args[0][0] == "/v1/get"`, tautologically locking in the bug. Now
  asserts `"/v1/cache/get"`. The stale docstring on
  `TestUpsert.test_sends_correct_payload` was also corrected.

### Why this slipped past CI

The pre-0.5.7 unit test asserted the SDK was POSTing to `/v1/get` and was
passing because the SDK was, in fact, POSTing to `/v1/get`. The test
verified the wrong contract — what the SDK *did*, rather than what the
gateway *expected*. The new `TestCanonicalGatewayPaths` class encodes the
gateway-side contract as a comment block and asserts against it directly,
so a future drift on either side is caught at the test boundary rather
than via production telemetry.

### Compatibility

Strictly a bugfix. No public API changes, no payload shape changes, no
new dependencies. Any caller that was getting silent `(None, 0.0)` cache
misses against the live gateway will now actually hit the cache.

---

## [0.5.6] — 2026-05-08 — `plan` field on `CacheEvent` (sulci-oss #36)

Additive field on the v0.5.0 `CacheEvent` dataclass plus a matching
keyword argument on `Cache.get` / `Cache.set` / `Cache.cached_call`,
so callers who know a tenant's plan tier at emit time can attribute
it onto the event without monkey-patching the dataclass or doing a
join at consume time. Backward-compatible per ADR 0005's
"additive kwarg with default" rule — pre-0.5.6 callers see no
behavior change; emitted events default to `plan=None`.

### Added

- **`CacheEvent.plan: Optional[str] = None`** (#36). New field on the
  privacy-firewalled event surface, sitting alongside `tenant_id`.
  Carries the customer plan tier (`'free' | 'pro' | 'business' |
  'enterprise' | 'oss_connect'`) when the caller knows it. Defaults
  to `None` so users of the OSS library who don't have plan context
  don't have to thread anything through.

- **`plan: Optional[str] = None`** added as a keyword-only argument
  to `Cache.get`, `Cache.set`, and `Cache.cached_call`. When supplied,
  it is forwarded onto the emitted `CacheEvent.plan`. `cached_call`
  threads it through both its internal `.get()` and `.set()` calls so
  the miss-then-set path emits two events that both carry plan.

- **`"plan"` added to `_ALLOWED_FIELDS`** in `sulci/sinks/telemetry.py`
  so it survives the privacy firewall and reaches `TelemetrySink` /
  `RedisStreamSink` consumers. The allowlist's docstring now
  articulates the three-criteria rule for future additions: a candidate
  field must be (a) low-cardinality, (b) already known to the
  recipient via auth context, and (c) explicitly billing- or
  routing-relevant. `plan` satisfies all three.

### Why

The sulci-platform billing pipeline reads cache events from a Redis
stream and routes them by tenant + plan. Pre-0.5.6, `CacheEvent` had
no plan field, so the gateway emitted events with `plan` recoverable
only by joining each event back to Postgres at consume time. That
join was painful enough that two real-world E2E tests in the platform
(`test_09_billing_events_have_correct_tenant_and_plan` and
`test_j09_billing_events_carry_pro_plan`) had been failing for weeks
with `[None, None, None, None, None]`, eating a per-PR bypass-note
tax on every backend-touching change. Carrying plan on the event
closes that gap and lets the gate run clean.

### Tests

- `tests/test_core.py::TestCacheEventPlan` (6 tests). Recording-sink
  fixture verifies `plan` flows from `Cache.get` / `.set` / `.cached_call`
  onto the emitted `CacheEvent`, that the default-`None` path is
  unchanged for pre-0.5.6 callers, and that `plan` is keyword-only
  with default `None` on all three methods (pinning the API shape
  the same way `tenant_id` / `user_id` / `session_id` are pinned).

- `tests/test_sinks.py` — `TestAllowlist::test_allowlist_contents_are_stable`
  extended to include `"plan"`. Two new scrubbing tests verify
  `plan="pro"` and `plan=None` both round-trip through `_scrub`. The
  canonical `sample_event` fixture now sets `plan="pro"` so all
  existing scrub-loop tests cover the new field implicitly.

### Privacy review note

Adding any field to `_ALLOWED_FIELDS` is a privacy-relevant change.
`plan` was reviewed against the rule the docstring now documents:

| Criterion                                     | `plan` satisfies? |
| --------------------------------------------- | ----------------- |
| Low-cardinality (closed enum, ~5 values)      | yes               |
| Already known to recipient via auth context   | yes               |
| Explicitly billing- or routing-relevant       | yes               |

Adding `plan` doesn't expose anything the receiving service didn't
already know; it removes a join. The cardinality is bounded; there
is no PII or free-form content carried.

### Compatibility

- Existing callers (no `plan` kwarg): emit `plan=None`, identical to
  pre-0.5.6 behavior on the wire.
- Older sinks that don't know about the new field: `_scrub` is built
  on `dataclasses.asdict`, so missing the field on an old struct is
  impossible — the field exists on every `CacheEvent` instance from
  this version forward.
- Custom `EventSink` implementations: receive `event.plan` like any
  other field; no breaking change to the sink API.

---

## [0.5.5] — 2026-05-07 — telemetry honors `SULCI_GATEWAY` (PR-D)

One-line behavior fix that unblocks non-production gateway smoke tests for the
sulci-platform Connected-OSS dashboard tier (LAUNCH-PLAN row C2e). No
new public API surface; no changes for users running against the
default `https://api.sulci.io` gateway.

### Fixed

- **`SULCI_GATEWAY` now actually redirects telemetry POSTs** (#51).
  `_TELEMETRY_URL` is now derived from `_GATEWAY_BASE` instead of being
  a separate hardcoded literal. Prior to v0.5.5, setting
  `SULCI_GATEWAY=https://gateway.example.com` redirected the v0.6.0
  device-code flow but silently did NOT redirect the v0.5.x telemetry
  pipeline — the `_post()` helper still went to `api.sulci.io`. The
  module comment claimed a gateway override was supported; the code
  contradicted it. Now they agree:

  ```python
  # before (v0.5.4)
  _TELEMETRY_URL = "https://api.sulci.io/v1/telemetry"   # hardcoded
  _GATEWAY_BASE  = os.environ.get("SULCI_GATEWAY", "https://api.sulci.io").rstrip("/")

  # after (v0.5.5)
  _GATEWAY_BASE  = os.environ.get("SULCI_GATEWAY", "https://api.sulci.io").rstrip("/")
  _TELEMETRY_URL = f"{_GATEWAY_BASE}/v1/telemetry"
  ```

  Backward-compatible: callers who don't set `SULCI_GATEWAY` see no
  change (still resolves to `https://api.sulci.io/v1/telemetry`).

### Tests

- New `tests/test_telemetry_gateway_override.py` (6 tests) covering
  default URL, env override, trailing-slash normalization, localhost
  for local-dev, and end-to-end verification that `_post()` actually
  POSTs to the resolved URL — closing the gap that let v0.5.4 ship
  with a comment that disagreed with the code.

### Out of scope (filed as follow-up)

- `sulci/backends/cloud.py` (the `Cache(backend="sulci")` HTTP backend)
  still hardcodes `CLOUD_URL = "https://api.sulci.io"` and only honors
  a programmatic `gateway_url=` kwarg, not `SULCI_GATEWAY`. This is a
  separate issue and a separate ergonomic gap; tracked as #TBD-2 for a
  future minor.

---

## [0.5.4] — 2026-05-04 — D7 enabler bundle (PR-C)

Five paper-cut fixes that land alongside the platform's D7 dashboard
`/oss-connect` page work. Each one removes friction a freshly OSS-Connect-
funneled user would otherwise hit in the first five minutes — startup
visibility, raw-API stats, examples idempotency, key-rejection clarity,
and PyPI-page metadata. No new public API surface; one observable
behavior change called out under **Changed**.

### Added

- **POST `event='startup'` from `_flush()`** (#41). When `sulci.connect()`
  is called the resulting startup event now reaches `/v1/telemetry`
  instead of being drained on the floor. One POST per flush cycle that
  contains any startup event (multiple buffered startups collapse to a
  single dashboard row — startup is a state, not a counter). Backend
  is sniffed from any non-startup event in the same batch; if the
  startup ships before any cache traffic it goes out with `backend=""`,
  which the gateway accepts and the fingerprint dedupes against later
  rows. Result: a fresh deployment appears on the dashboard before its
  first cache.get / cache.set, which is what D7's ConnectedOssOverview
  needs to render.

- **`pyproject.toml` — `authors` block + `Changelog` URL** (#25).
  `pip show sulci` and the PyPI sidebar now surface
  `Author: Kathiravan Sengodan` and a direct link to `CHANGELOG.md`.
  The other `[project.urls]` entries that were already in place
  (Homepage / Repository / Documentation / Bug Tracker) are unchanged.

### Changed

- **`Cache._stats["hits"]/["misses"]` increment inside `Cache.get()`,
  not inside `Cache.cached_call()`** (#42). Users who use the raw
  `.get()` / `.set()` API previously saw `stats() == {"hits": 0,
  "misses": 0, "total_queries": 0}` regardless of activity, because
  the counters only fired through `cached_call()`. They now reflect
  every `.get()` call. `cached_call()` no longer increments them
  itself — it goes through `.get()` like everyone else, so existing
  hit/miss counts from `cached_call()`-only callers are identical to
  before. `saved_cost` stays a `cached_call()`-only metric, since
  raw `.get()` doesn't know what an LLM call would have cost.

  **Behavior change to flag:** if you have assertions against
  `stats()` that assumed raw `.get()` was a no-op for stats, those
  assertions will need to be updated.

### Fixed

- **`examples/` are now idempotent across re-runs** (#19).
  `basic_usage.py`, `anthropic_example.py`, `context_aware.py`, and
  `context_aware_example.py` each now use a per-run
  `tempfile.mkdtemp(prefix="sulci_<demo>_")` for `db_path` instead of
  inheriting the SQLite backend's default `./sulci_db` (which polluted
  the repo working tree) or hardcoding `/tmp/sulci_ctx_demo*` (which
  carried state across runs). `async_example.py` and
  `llamaindex_example.py` already used this pattern; no change there.

- **`examples/` fail fast with a useful message when an API key is
  rejected** (#20). `anthropic_example.py` and `async_example.py` now
  catch `anthropic.AuthenticationError` and `openai.AuthenticationError`
  on the first real call, print a one-line "key rejected — verify at
  <provider URL>" message, and fall back to the mock LLM for the rest
  of the demo. Previously a stale or wrong key surfaced as a raw
  `HTTPStatusError` traceback mid-output. The integration examples
  (`langchain_example.py`, `llamaindex_example.py`) already cascade
  across providers and survive missing-SDK gracefully; extending the
  same rejection-path coverage to them is a sibling follow-up since
  their provider-detection structure differs.

### Tests

- **+5 unit tests in `tests/test_telemetry.py::TestFlushIntegration`**
  for the new startup-event branch:
  - `test_startup_only_buffer_emits_one_post` — replaces the legacy
    `test_startup_only_buffer_does_not_post`, which encoded the bug.
  - `test_startup_with_cache_get_emits_two_posts_sharing_fingerprint`
    — codifies the dashboard-join invariant (startup + cache.get from
    the same flush share a fingerprint).
  - `test_startup_sniffs_backend_from_non_startup_event` — backend
    propagates from cache.set in the same batch into the startup row.
  - `test_startup_payload_only_contains_wire_fields` — defense against
    leaking SDK-internal keys past the gateway's `extra='forbid'`.
  - `test_multiple_startup_events_collapse_to_one_post` — defensive
    against any future "connect-after-disconnect" flow that buffers
    multiple startups.
- **+4 unit tests in `tests/test_core.py::TestStats`** for the raw
  `.get()` / `.set()` stats path:
  - `test_raw_get_miss_increments_misses`
  - `test_raw_set_then_raw_get_increments_hits`
  - `test_no_double_counting_via_cached_call` — regression guard for
    the increment-moved-into-get refactor.
  - `test_saved_cost_only_from_cached_call` — invariant that raw API
    use must not contribute to the cost-savings metric.

### Closed issues

- sulci-oss #41 — POST startup events from `_flush()`
- sulci-oss #42 — `Cache.stats()` reports 0/0 for raw `.get()`/`.set()` users
- sulci-oss #20 — examples: fail fast on rejected API key with informative message
- sulci-oss #19 — examples: db_path pollution makes demos non-idempotent
- sulci-oss #25 — packaging: add `authors` block + `Changelog` URL to pyproject.toml

### Follow-ups not in scope here

- sulci-oss #48 (pre-commit smoke ~8 min on macOS) — not folded in;
  the fix has design surface of its own (force CPU on macOS vs prewarm
  cache vs mock embedder for smoke tests) that deserves a dedicated
  discussion.
- sulci-platform #55 (un-awaited AsyncMock in `test_oss_connect_authorize`)
  — platform-side fix; lands separately.
- Extending the #20 fail-fast pattern through `langchain_example.py` and
  `llamaindex_example.py`'s multi-provider cascade — kept out of this
  bundle to avoid touching the provider-detection structure.

---

## [0.5.3] — 2026-05-04

OSS-Connect device-code SDK client (D12). Ships **latent**: the code is in
place, but the surrounding pieces of the OSS-Connect funnel — the gateway
endpoints (sulci-platform `/v1/oss-connect/*`) and the dashboard
`/oss-connect` page — may not yet be deployed in your environment.

The default for the new `prompt` parameter is `False` for that reason.
**Setting `prompt=True` against an environment that hasn't announced
OSS-Connect availability is user error** — wait for the Sulci team's
release announcement that the full chain is live (gateway + dashboard)
before flipping it on. v0.6.0 will flip the default to `True` once the
full chain ships end-to-end.

> **Post-hoc note (added in `[Unreleased]` on 2026-07-06):** the flip
> promised in the paragraph above did **not** happen in v0.6.0 or any
> subsequent release. The full OSS-Connect chain _is_ live end-to-end
> (SDK + gateway D4/D4.5/D5 + dashboard `/oss-connect`, cutover
> 2026-05-08), but the default nonetheless remains `prompt=False`. See
> the `## [Unreleased]` → Docs entry at the top of this file for the
> rationale (non-interactive default is safe for LangChain / LlamaIndex /
> FastAPI / CI callers; v0.7.0's `Cache()` auto-connect covers the
> ergonomic path without a blocking browser prompt at import time).
> Passing `prompt=True` explicitly remains fully supported.


### Added

- **`sulci.oss_connect`** — RFC 8628 device-code flow client.
  - `run_device_code_flow(gateway_base, sdk_version, client_name)` — blocks
    until the user authorizes via browser, denies, or the 15-minute
    device_code expires. Polls `/v1/oss-connect/token` at the gateway-
    advertised interval. Honors RFC 8628 `slow_down` (interval += 5s).
  - Lazy-imported from `sulci/__init__.py` only on the no-key-found path,
    so `import sulci` cost is unchanged for users who never trigger it.
  - Module is named `oss_connect` (not `connect`) to avoid shadowing the
    public `sulci.connect()` function. See sulci-platform ADR 0014
    §"Naming" for the full chronology of why the platform's URL prefix
    moved from `cli` → `connect` → `oss-connect`.
- **`sulci.connect(prompt=False)`** — new keyword parameter. When `True`,
  if no api_key is found through args/env/config, runs the browser-based
  device-code flow. Default is `False` in v0.5.3; will flip to `True`
  in v0.6.0 once the full OSS-Connect chain ships end-to-end.
- **Four-step api_key resolution** in `sulci.connect()`:
  1. `api_key=` argument
  2. `SULCI_API_KEY` environment variable
  3. `~/.sulci/config` (persisted from a prior successful connect)
  4. Browser device-code flow (only if `prompt=True`)
  Step 3 is new in v0.5.3 — connect()'s previously documented
  resolution stopped at step 2.
- **`SULCI_GATEWAY` env var** — overrides the gateway base URL for the
  device-code flow (default `https://api.sulci.io`). Used for test /
  local-dev environments. Resolved at module-import time so the same
  value is used by both telemetry and the new device-code flow.

### Changed

- **`sulci.connect()` signature** gains the `prompt: bool = False`
  parameter. Existing callers that pass `api_key=...` are unaffected.
- **`tests/test_connect.py`** — three tests in the new `TestDeviceCodeFlow`
  class that exercise the device-code-fires path now pass `prompt=True`
  explicitly. `test_connect_without_key_does_not_enable_telemetry` and
  `test_connect_does_not_start_thread_without_key` continue to call with
  `prompt=False` to assert the no-op behavior.

### Tests

- **+27 new tests** across two files:
  - `tests/test_oss_connect.py` (new) — 19 tests for the RFC 8628 client
    (httpx mocked; deterministic; covers `slow_down`, denied, expired,
    network-error retry, the `_safe_error_field` helper).
  - `tests/test_connect.py::TestDeviceCodeFlow` — 8 new tests for the
    integration in `connect()` (resolution order, persistence on success,
    `prompt=False` escape hatch, RuntimeError propagation, persist-failure
    non-blocking).
- **Test-gate fix** — `scripts/run_tests_per_file.py::DEFAULT_FILES`
  gains `tests/test_oss_connect.py` so `make checkin` covers the new
  module. Without this addition, the 19 tests would exist but never run
  in the gate (same shape of test-gate omission caught and fixed
  upstream in sulci-platform PR #50). Per-file runner total goes from
  312 to 331.

### Compatibility

- **Backward-compatible against v0.5.2.** Existing `sulci.connect(api_key=...)`,
  `sulci.connect()` with `SULCI_API_KEY` set, and `sulci.connect(telemetry=False)`
  all preserve their v0.5.2 semantics.
- **The new step 3 (`~/.sulci/config` resolution) is observable only when
  the user has previously called `sulci.connect()` and `~/.sulci/config`
  contains an `api_key` field.** v0.5.2 didn't write this field.
  Pre-existing v0.5.2 configs (which only have `machine_id`) read as
  step 3 returning `None`, identical to no config existing.

### Privacy

- **No new wire fields.** The device-code flow is a `POST` to
  `/v1/oss-connect/{device-code,token}` with `{sdk_version, client_name,
  device_code, grant_type}` — no telemetry, no metrics, no user content.
- **The raw `api_key` returned by the flow is persisted to
  `~/.sulci/config` (mode 0600)** — same path / mode the v0.5.2
  `machine_id` already uses. The file is never logged or transmitted.

### Latent feature explainer

In v0.5.3, calling `sulci.connect(prompt=True)` against an environment
where the gateway hasn't deployed `/v1/oss-connect/*` endpoints will:

  1. Hit a 404 on `POST /v1/oss-connect/device-code`
  2. Raise `RuntimeError: sulci.connect() failed: could not request device code (HTTPStatusError: ...)`
  3. Leave `sulci._api_key = None` and telemetry disabled

If the gateway endpoints are deployed BUT the dashboard `/oss-connect`
page isn't:

  1. The SDK gets a `device_code` and prints `Visit {URL} and enter code: WXYZ-2345`
  2. The user follows the URL → 404 from the dashboard
  3. SDK polls for 15 minutes, then raises `RuntimeError: sulci.connect() timed out`

Both failure modes are clearly diagnosable. The default `prompt=False` is
designed to prevent users from discovering them by accident.

### Closed issues

- sulci-oss #35 (improvement 3) — device-code flow client, originally
  bundled with v0.5.2's improvements 1+2 but split out per launch-plan
  Phase Wave 2 sequencing.

### Wave 2 status (updated from v0.5.2 preview)

- ✅ **D12 — sulci-oss device-code client** (this release; latent)
- ✅ **D4 / D4.5 / D5 — gateway endpoints** (sulci-platform PR #51, pending merge + deploy)
- 🔲 **D7 — dashboard `/oss-connect` page** (sulci-platform; not yet started)
- ⏳ **v0.6.0 — promotion to production-ready** (after D7 merges + e2e validated)

### Naming chronology

The flow's URL/file naming went through two rename rounds at design time
in sulci-platform: `cli` → `connect` → `oss-connect`. The end-state
naming (`oss-connect` for URLs, `oss_connect` for Python identifiers)
is what's in this v0.5.3 release. The intermediate names do not appear
anywhere in the shipped code. Full chronology is in
`sulci-platform/docs/architecture/adrs/0014-restore-oss-connect-device-code.md`.

---

## [0.5.2] — 2026-04-30 — Connected-OSS telemetry wave 1: fingerprint + `cache.set` aggregation + opt-in nudge

Connected-OSS telemetry wave 1: per-deployment fingerprinting, `cache.set` aggregation,
opt-in nudge. Pairs with sulci-platform's already-shipped `/v1/telemetry`,
`/v1/analytics/deployments`, and `oss_connect` plan (gateway-side D1/D2/D3/D6/D9).
Wave 2 (`sulci.connect()` device-code flow) follows in v0.6.0 once the gateway's
`/v1/cli/device-code` and `/v1/cli/token` endpoints land.

### Added

- **`sulci.config`** — persistent SDK config at `~/.sulci/config`.
  - `load()` / `save()` / `update()` / `get_machine_id()` helpers.
  - File written with mode `0600`; directory `0700`. Atomic write via tempfile + rename.
  - Silent fallback on corruption — a malformed file never blocks `import sulci` or `Cache(...)`.
  - `get_machine_id()` generates a fresh `uuid4` on first call and persists it; same machine returns the same id forever after. Used as one input to the deployment fingerprint.
- **`sulci.telemetry`** — helpers for the legacy `connect()` emit pipe (distinct from the v0.5.0 `sulci.sinks.telemetry.TelemetrySink`, which is the per-event `EventSink` implementation — see module docstring for the disambiguation).
  - `build_fingerprint(machine_id, backend, embedding_model, threshold, context_window)` — stable, anonymous, config-aware deployment hash. 24 hex chars (12-byte blake2b).
  - `WIRE_FIELDS` — the exact 8-field allowlist accepted by the gateway `TelemetryEvent` schema. Imported into `_post()` as a final safety strip against any future flush() drift.
  - `coerce_to_wire(payload)` — strips non-allowlisted keys.
  - `python_version_str()` — version helper for the wire payload.
- **`fingerprint` field in `/v1/telemetry` payloads.** Resolves the `analytics.py` comment at line 103: *"v0.5.1 sends None"*. Now sends a stable per-deployment hash so the dashboard's "Active deployments" tile dedupes correctly across restarts.
- **`cache.set` events** are now buffered and POSTed as a separate aggregated batch per flush. Convention (documented in `_flush()`): `hits = number of set() calls aggregated`, `misses = 0`, `avg_latency_ms = average set() latency`. The gateway's TelemetryEvent schema already accepts `event='cache.set'`.
- **Passive nudge in `Cache.stats()`** — after 100 raw `.get()` calls on a Cache instance, prints a single stderr line suggesting `sulci.connect()`. One-shot per process; suppressed by `SULCI_QUIET=1` or by `sulci.connect()` already being active.

### Changed

- **`Cache.set()`** now records the per-call latency and emits a `cache.set` telemetry event when the instance has telemetry enabled and `sulci.connect()` has been called. The structured `EventSink` path (added in v0.5.0) is unchanged.
- **`Cache.get()`** emit payload now also carries `embedding_model`, `threshold`, and `context_window` keys so `_flush()` can compute the deployment fingerprint without coupling to a specific event type. These keys never reach the wire — `_post()` strips them via the `WIRE_FIELDS` allowlist.
- **`_flush()` rewritten** to handle multiple event types in one drain: emits up to two HTTP POSTs per flush (one for `cache.get`, one for `cache.set`), each carrying the deployment fingerprint. Empty-bucket short-circuiting preserved.

### Fixed

- None. v0.5.2 is purely additive.

### Privacy

- **No new wire fields beyond `fingerprint`**, which is a one-way hash containing no recoverable PII. Deriving the originating `machine_id` from a fingerprint requires brute-forcing a 96-bit blake2b — computationally infeasible.
- **Five new tests in `test_telemetry.py::TestPrivacyInvariants`** assert that `query`, `response`, and `embedding` fields are never sent on the wire even when poisoned events are placed directly in the buffer. Defense-in-depth against future regressions.
- **`coerce_to_wire()` is invoked in `_post()`** as a final safety strip — even if a future `_flush()` change accidentally constructs a payload with an extra key, the gateway's `extra='forbid'` rejection (HTTP 422) won't drop entire batches.

### Tests

- **+56 new tests** across three new files:
  - `tests/test_config.py` — 20 tests (1 skipped on root)
  - `tests/test_telemetry.py` — 24 tests
  - `tests/test_nudge.py` — 13 tests (covers threshold, one-shot, suppression, return-value invariants)
- **0 regressions** in pre-existing `tests/test_connect.py` (28/28 unit tests; 4 Cache-integration tests require a real embedder and run in CI).

### Compatibility

- **Fully backward-compatible.** Existing `sulci.connect(api_key=...)` flow unchanged. All v0.5.x callers continue to work.
- The `fingerprint` field is `Optional[str]` on the gateway side; older SDK versions sending `None` (or omitting it entirely) continue to be accepted.
- Nudge defaults to ON. Set `SULCI_QUIET=1` to silence; set it in CI before running tests against this version if any test asserts on clean stderr.

### Known limitations (deferred to follow-up issues)

- `_emit("startup", {})` events emitted by `connect()` are drained by `_flush()` but never POSTed — the legacy emit pipe lacks a `startup` HTTP path. The gateway schema already accepts `event='startup'`. Documented in `_flush()`'s docstring.
- `Cache._stats["hits"]/["misses"]` only increment in `cached_call()`, not in raw `.get()`. The new `_query_count` field works around this for the nudge logic, but the underlying `stats()` inconsistency remains.

### Closed issues

- sulci-oss #35 — SDK fingerprint emission.

### Wave 2 preview (v0.6.0)

`sulci.connect()` device-code flow, `sulci/cli.py`, `~/.sulci/config` API-key persistence
end-to-end. Blocked on sulci-platform `/v1/cli/device-code` and `/v1/cli/token` endpoints
(D4/D5) and the dashboard `/cli` authorization page (D7).

---

## [0.5.1] — 2026-04-28

### Added

- `RedisBackend(key_prefix=...)` constructor kwarg.
  - Defaults to `"sulci:"` (matches v0.4.x behavior — no breaking change for existing callers).
  - Replaces three previously-hardcoded `"sulci:*"` literals in `_key()`, the SCAN match pattern in `search()`, and the keys-glob in `clear()`.
  - Production callers can now pick a custom prefix to coexist with other Redis-using processes on a shared daemon (e.g., `RedisBackend(key_prefix="acme:cache:")`).

### Changed

- **CI matrix** — Python 3.10 now tested in `tests.yml` and `publish.yml`. Previously: `[3.9, 3.11, 3.12]`. Now: `[3.9, 3.10, 3.11, 3.12]`. Aligns CI coverage with `pyproject.toml` classifiers (which already claimed 3.10 support).
- `LOCAL_SETUP.md` Python-version hint reflects the new matrix.

### Fixed

- **Test fixtures (`backend_instance` in `tests/compat/conftest.py`)**: now clear state on setup, not just teardown. Defends against state leaked by any test that crashed before reaching teardown. SQLite/Qdrant fixtures get fresh `tmp_path`/collection per call so the setup clear is a no-op for them; matters for Redis where the daemon is shared across tests.
- **Test fixtures (`event_sink` in `sulci/tests/compat/conftest.py`)**: `RedisStreamSink` writes to a persistent Redis stream key that the fixture had no teardown for. Two changes: factory now `DEL`s the test stream key on construction; fixture now has a teardown that `DEL`s the stream when the implementation has a Redis client.
- **Redis test namespacing**: All Redis-backed tests now use a session-scoped key prefix (`sulci:test:<8-char-uuid>:`) instead of the production-default `sulci:`. Tests SCAN/MATCH only their own session's keys; sulci-platform's runtime data on the same Redis daemon is now safe during `make checkin` execution. Two concurrent `make checkin` runs against the same Redis no longer interfere.

### Verified

`make checkin` runs cleanly with sulci-platform Docker Compose stack active. No platform state corruption; no test-result corruption from platform writes.

### Compatibility

- **Fully backward-compatible.** All v0.5.0 code continues to work unchanged.
- The new `RedisBackend(key_prefix=...)` kwarg is purely additive; the default value matches v0.5.0 behavior. Honors the ADR 0005 protocol-stability commitment via additive-extension.
- 390 existing tests pass; no test count change in v0.5.1 (no new test files, only fixture and CI infrastructure changes).

### Closed issues

- #28 — Fixture: clear-on-setup pattern for backend_instance
- #29 — Namespace conformance test runs to prevent cross-project Redis interference
- #30 — Decide on Python 3.10 in CI matrix (Option A — added to both matrices)

### Phase 3 readiness

All four v0.5.1 blockers needed for Phase 3 entry are now closed: three in this release plus sulci-platform#12 (Dependabot triage). See `sulci-platform/docs/roadmap/PHASE-3-WORKSTREAM-C.md` for the gating list.

---

## [0.5.0] — 2026-04-27

### Added

- `sulci.sessions` package — SessionStore protocol and implementations
  - `SessionStore` — public stable protocol
  - `InMemorySessionStore` — default, process-local (extracted from sulci/context.py)
  - `RedisSessionStore` — Redis Lists-backed for horizontal scaling
- `sulci.sinks` package — EventSink protocol and implementations
  - `EventSink` — public stable protocol
  - `CacheEvent` — dataclass representing a cache event
  - `NullSink` — default no-op sink
  - `TelemetrySink` — HTTPS POST with strict field allowlist (never emits query/response/vectors)
  - `RedisStreamSink` — writes scrubbed events to a Redis Stream
- `Cache(session_store=..., event_sink=...)` — two new constructor kwargs
  - Both default to `None`, which uses `InMemorySessionStore()` and `NullSink()` respectively
  - Enables horizontal-scale deployments (via `RedisSessionStore`) and observability/billing (via any EventSink)
- `SyncCache` — alias for `Cache` exported from the top-level `sulci` namespace
  - Naming symmetry with existing `AsyncCache`
  - `sulci.SyncCache is sulci.Cache` returns True
- Conformance suites: `sulci.tests.compat.test_session_store_conformance` + `test_event_sink_conformance`

### Changed

- `sulci/__init__.py` exports `SyncCache` and the new session/sink primitives
- `Cache.__init__` gains `session_store` and `event_sink` kwargs (both `None` by default).
  When `session_store` is injected, Cache uses an internal bridge
  (`_ProtocolAdaptedSessionStore`) to translate between the new
  `sulci.sessions.SessionStore` protocol and the legacy `ContextWindow` surface
  Cache uses internally.
- `sulci/context.py` is **unchanged** — the legacy `SessionStore` class
  (higher-level ContextWindow manager) remains the default when no
  `session_store` kwarg is passed. See ADR 0007.

### Compatibility

- Fully backward-compatible. All v0.4.x code continues to work unchanged.
- 335+ existing tests pass + ~50 new tests added (sessions, sinks, conformance, injection).
- `AsyncCache` behavior unchanged. No async-native refactor.
- Defaults preserve exact v0.4.x behavior if new kwargs are not supplied.
- `from sulci.context import SessionStore` returns the **legacy** higher-level
  manager class (unchanged), not `sulci.sessions.InMemorySessionStore`. The
  bundle originally proposed aliasing them; we kept them separate to preserve
  v0.4.x behavior for direct importers. See ADR 0007 for the full rationale.
  When `Cache(session_store=<sulci.sessions.SessionStore impl>)` is injected,
  Cache adapts via an internal bridge (`_ProtocolAdaptedSessionStore`) that
  rebuilds a transient `ContextWindow` per lookup.

### Privacy

- `TelemetrySink` and `RedisStreamSink` enforce a strict field allowlist (`_ALLOWED_FIELDS` frozenset).
- The `CacheEvent.metadata` dict is NEVER shipped externally.
- Query text, response text, and embedding vectors NEVER leave the process via shipped sinks.

### Related ADRs

- ADR 0004 — SessionStore and EventSink protocols
- ADR 0007 — Preserve the legacy `sulci.context.SessionStore` class (B1 adapter)

### Roadmap

- See `docs/roadmap/FUTURE-DESIGN-OPTIONS.md` — v0.5.0 is additive by design.
  True async-native Cache refactor is deferred as roadmap item R2.

---

## [0.4.0] — 2026-04-26

### Added

- **Public Backend protocol** (`sulci/backends/protocol.py`) — formalizes the
  shape every vector-cache backend must satisfy. `runtime_checkable` Protocol
  with `store()`, `search()`, `clear()` methods. New `tenant_id` keyword-only
  parameter for multi-tenant partition isolation. STABLE API per ADR 0005.
- **Public Embedder protocol** (`sulci/embeddings/protocol.py`) — formalizes
  the shape MiniLMEmbedder and OpenAIEmbedder already had: `dimension`
  property, `embed(text)`, `embed_batch(texts)`. L2-normalization required.
- **`tenant_id` partition isolation** — first-class kwarg on `Cache.get()`,
  `Cache.set()`, and `Cache.cached_call()`. Forwarded to backend's `store`/
  `search` calls. Tenant isolation is a hard boundary — entries from other
  tenants must not be returned even when similarity exceeds threshold.
- **Keyword-only enforcement** (`*,` separator) on `Cache.get()`, `set()`,
  `cached_call()` — locks down `tenant_id`, `user_id`, `session_id`, and
  `metadata` as keyword-only to prevent positional misuse.
- **`ENFORCES_TENANT_ISOLATION` class attribute** on every backend, declaring
  whether `search()` filters by tenant_id. QdrantBackend = True (uses payload
  Filter); other shipped backends accept tenant_id as a label only.
- **Conformance test suite** (`tests/compat/`) — parametrized tests verifying
  that any class claiming to implement Backend or Embedder protocol satisfies
  the contract. Three groups: TestStructural (signature checks, runs always),
  TestRoundTrip (behavioral, runs when backend is constructable),
  TestTenantIsolation (runs only on backends with ENFORCES_TENANT_ISOLATION).
- **Qdrant tenant isolation tests** (`tests/test_qdrant_tenant_isolation.py`)
  — 11 tests across 8 customer-support scenarios (HelpDesk AI / Acme /
  Globex / Initech) verifying isolation guarantees end-to-end against an
  embedded Qdrant. Test names framed as product scenarios so failures
  describe user-impacting breakage.
- **`docs/protocols.md`** — Backend and Embedder protocol reference for
  developers extending sulci with custom backends or embedders.
- **`docs/multi_tenancy_and_isolation.md`** — OSS-layer trust and partition
  model. Generic customer scenarios, what's enforced where, FAQ on hashing,
  rotation, GDPR, encryption-at-rest.
- **`examples/extending_sulci/custom_backend.py`** — InMemoryBackend
  reference implementation. ~150 lines, in-memory dict-based, satisfies the
  full Backend protocol with self-test.
- **Developer tooling** (`scripts/`):
  - `run_tests_per_file.py` — runs pytest test files in fresh subprocesses
    (avoids MPS deadlock on Apple Silicon)
  - `run_examples.py` — runs every example + smoke test with timeout
  - `verify_integration_examples.py` — 8-scenario LLM provider matrix for
    langchain/llamaindex examples
  - `verify_benchmark.py` — runs canonical benchmark and verifies headline
    numbers haven't drifted from `benchmark/baseline.json`
- **`benchmark/baseline.json`** — canonical TF-IDF benchmark numbers from
  pre-v040-baseline. Used by verify_benchmark.py for regression detection.

### Changed

- **`__version__`** is now derived dynamically from `pyproject.toml` via
  `importlib.metadata.version("sulci")`. Previously hardcoded in three
  places (pyproject.toml, \_SDK_VERSION, USER_AGENT) which had drifted.
- **`_SDK_VERSION`** still exists (telemetry payload field name unchanged
  on the wire) but now equals `__version__`. Marked as deprecated alias.
- **`SulciCloudBackend.USER_AGENT`** now `f"sulci/{__version__}"` (was
  hardcoded "sulci/0.3.0", drifted by two minor releases).
- **`SulciCloudBackend.store()`** added (was missing — `cloud.py` only had
  `upsert()` while `core.py` always called `self._backend.store()`. Latent
  AttributeError on `Cache(backend='sulci').set()` is now fixed).

### Fixed

- **qdrant-client 1.x compatibility**: `QdrantBackend.search()` migrated
  from `client.search()` (removed) to `client.query_points()` with
  `.points` iteration. `QdrantBackend.clear()` now deletes points (preserves
  collection schema) instead of `delete_collection()` which broke subsequent
  operations on qdrant-client 1.x.
- **Cross-tenant data leak in `tenant_id=None` read path**: stores wrote
  `tenant_id="global"` for None, but searches with `tenant_id=None` added
  no filter, so unscoped reads silently returned named-tenant entries.
  Fixed by always filtering to "global" when None is passed. Caught by
  `test_named_tenant_entry_does_not_match_global_search`.
- **`examples/anthropic_example.py`** previously hardcoded `backend="chroma"`
  and documented `pip install "sulci[chroma]" anthropic` install line, but
  the README's quickstart recommends `sulci[sqlite]`. Mismatch caused
  ImportError on first run for users following the README. Switched to
  `backend="sqlite"` (functionally equivalent for this demo) and added
  graceful mock-LLM fallback when `ANTHROPIC_API_KEY` is unset.
- **`benchmark/.gitignore`** had a typo (`iresults/*.json`) that left
  benchmark output untracked-but-visible in `git status`. Fixed.

### CI

- `qdrant-client` added to `.github/workflows/tests.yml` install step.
- New CI steps: "Test Qdrant tenant isolation" and "Conformance suite" run
  early in the matrix to fail-fast on isolation regressions.

### Makefile

- New targets: `test-per-file`, `test-per-file-fast`, `examples`,
  `verify-integration-examples`, `benchmark-verify`, `checkin`. The
  `checkin` target chains smoke + tests + examples + benchmark-verify
  as a comprehensive pre-PR check (~7 min wall-clock).

### Notes

- `tenant_id` is honored ungated when passed (no `personalized` flag
  required). `user_id` continues to be gated by `personalized=True` for
  backwards compatibility with v0.3.x users; this asymmetry will be
  reconciled in v0.5.0+.
- After a version bump, run `pip install -e . --no-deps` in editable
  installs to refresh `importlib.metadata`'s cached dist-info.
- Built-in TF-IDF benchmark numbers verified byte-stable across the
  v0.3.x line and pre-v040-baseline (CI runs #26 through #36).
- Verified end-to-end via `make checkin`: 290 pytest tests pass, 12/12
  examples pass (including real OpenAI + Anthropic API calls), all 17
  benchmark metrics within tolerance vs baseline.

---

## [0.3.7] — 2026-04-11

### Added

- `sulci.AsyncCache` — non-blocking async wrapper around `sulci.Cache`.
  Delegates all cache operations to a thread pool via `asyncio.to_thread()`
  so the event loop is never blocked during embedding or vector search.
  Required for FastAPI, LangChain async chains, LlamaIndex async agents,
  and any asyncio-based application.
- `sulci/async_cache.py` — `AsyncCache` implementation
  - Async methods: `aget()`, `aset()`, `acached_call()`, `aget_context()`,
    `aclear_context()`, `acontext_summary()`, `astats()`, `aclear()`
  - Sync passthrough: `get()`, `set()`, `cached_call()`, `stats()`, `clear()`,
    `get_context()`, `clear_context()`, `context_summary()`
  - All constructor parameters identical to `sulci.Cache`
- `sulci/__init__.py` — `AsyncCache` exported, `_SDK_VERSION` bumped to `0.3.7`
- `smoke_test_async.py` — end-to-end async smoke test (24 checks)
- `examples/async_example.py` — AsyncCache demo with FastAPI pattern shown
  Supports OpenAI, Anthropic, or built-in mock LLM fallback

### Tests

- `tests/test_async_cache.py` — 25 tests (212 total, 205 passed, 7 skipped)
  - `TestConstruction` (4) — constructor passthrough, repr, invalid backend
  - `TestAget` (5) — hit, miss, session_id, user_id, 3-tuple return
  - `TestAset` (3) — stores entry, advances context window, session_id
  - `TestAcachedCall` (4) — hit, miss, dict shape, cost_per_call
  - `TestContextMethods` (4) — aget_context, aclear_context, acontext_summary,
    session isolation
  - `TestStats` (3) — astats dict shape, aclear resets stats, repr
  - `TestSyncPassthrough` (2) — sync get/set/stats still work on AsyncCache

### Makefile

- `make smoke-async` — AsyncCache smoke test only
- `make test-async` — `tests/test_async_cache.py` only
- `make smoke` updated — includes `smoke_test_async.py`
- `make test-all` updated — includes `tests/test_async_cache.py`

### Notes

- Zero breaking changes — `sulci.Cache` is unchanged
- Pattern: `asyncio.to_thread()` — idiomatic Python 3.9+, same approach
  used by LangChain `BaseCache.alookup()` and `SulciCacheLLM.acomplete()`
- Future v2: native async backends for Qdrant (`AsyncQdrantClient`) and
  Redis (`redis.asyncio`) when throughput demands justify the rewrite

---

## [0.3.6] — 2026-04-10

### Changed

- Version bump to re-release v0.3.5 content to PyPI — the v0.3.5 wheel was
  published from an earlier tag before examples and doc updates were committed.
  No code changes — library behaviour is identical to v0.3.5.

### Includes (carried from v0.3.5)

- `examples/langchain_example.py` — LangChain stateless + context-aware demo
- `examples/llamaindex_example.py` — LlamaIndex Settings.llm demo
- `LOCAL_SETUP.md` — Step 12, smoke-llamaindex, v0.3.5 references
- `README.md` — examples section, Project Structure updated

---

## [0.3.5] — 2026-04-09

### Added

- Native LlamaIndex LLM wrapper `SulciCacheLLM` — first correct LLM-level
  semantic cache for LlamaIndex. Wraps any `LLM` subclass (OpenAI, Anthropic,
  Ollama, HuggingFaceLLM, etc.). `complete()` and `chat()` are cached;
  streaming passes through uncached; async methods use `run_in_executor`.
- `sulci/integrations/llamaindex.py` — `SulciCacheLLM(LLM)` implementation
- `sulci/integrations/__init__.py` — updated with LlamaIndex entry
- `pyproject.toml` — `llamaindex = ["llama-index-core>=0.10.0"]` extra
- `smoke_test_llamaindex.py` at repo root

### Tests

- `tests/test_integrations_llamaindex.py` — 29 tests (TestConstruction,
  TestComplete, TestChat, TestStreaming, TestAsync, TestStats)

### Examples

- `examples/langchain_example.py` — two demos in one file:
  - Demo 1: stateless `set_llm_cache(SulciCache(...))` — semantic hit/miss
    across 4 rounds showing real API latency vs <10ms cache hits
  - Demo 2: context-aware `ContextAwareSulciCache` subclass using `llm_string`
    as `session_id` — two isolated user sessions (alice/bob), 58% hit rate
  - Supports OpenAI, Anthropic, or built-in mock LLM fallback
  - API key detection logged at startup (`✓ found` / `✗ not set`)

- `examples/llamaindex_example.py` — four rounds:
  - Round 1: fresh questions per session (all misses)
  - Round 2: paraphrases in same sessions (93-96% similarity hits, <7ms)
  - Round 3: context-aware follow-ups in a single topic session
  - Round 4: clearly unrelated question (clean miss)
  - `Settings.llm = SulciCacheLLM(...)` — idiomatic LlamaIndex pattern
  - Supports OpenAI, Anthropic, or built-in mock LLM fallback
  - API key detection logged at startup

### Notes

- GPTCache's claimed LlamaIndex integration was a broken global OpenAI API
  patch. SulciCacheLLM uses the idiomatic `LLM` subclass pattern and works
  with any LlamaIndex-compatible model.

---

## [0.3.4] — 2026-04-08

### Fixed

- `SulciCache`: `namespace_by_llm=True` now logs a warning and is silently
  disabled when `backend="sulci"`. Sulci Cloud handles tenant isolation
  server-side; `db_path`-based partitioning was creating phantom
  `SulciCloudBackend` instances with no effect.

### Added

- `SulciCloudBackend`: new `gateway_url` parameter (default: `https://api.sulci.io`).
  Enterprise VPC customers can point to a self-hosted gateway:
  `Cache(backend="sulci", api_key="...", gateway_url="https://cache.acme.internal")`
- `Cache`: `gateway_url` threaded through `_load_backend()` when `backend="sulci"`.
- `SulciCache` (LangChain): `gateway_url` documented in `**kwargs` table.

### Tests

- `test_cloud_backend.py`: 3 new tests — default gateway URL, custom gateway URL,
  trailing slash stripping
- `test_integrations_langchain.py`: 3 new tests — `TestNamespaceByLLMCloudWarning`

---

## [0.3.3] — 2026-04-08

### Added

**LangChain integration — context-aware semantic cache adapter**

- `sulci/integrations/__init__.py` — new `integrations` sub-package
- `sulci/integrations/langchain.py` — `SulciCache(BaseCache)` for LangChain
  - Positioned as the **context-aware semantic cache** — distinct from stateless
    semantic caches (GPTCache, RedisSemanticCache) already in langchain-community
  - `lookup(prompt, llm_string)` — semantic match via `sulci.Cache.get()`,
    returns `list[Generation]` on hit, `None` on miss
  - `update(prompt, llm_string, return_val)` — stores first `Generation.text`
  - `clear()` — evicts data and resets namespace dict via `finally` block
    (guarantees `_ns_caches` is always cleared even if a data-clear raises)
  - `namespace_by_llm=True` (default) — separate cache partition per LLM config;
    uses MD5-hashed `db_path` suffix for local backends
  - `alookup`, `aupdate`, `aclear` — async overrides via `run_in_executor`
  - Silent failure throughout — cache errors never raise to the caller's app
  - `stats()` — passthrough to `sulci.Cache.stats()`
  - Lazy import of `langchain-core` — raises `ImportError` with install hint
    if not installed; core `sulci` package never depends on LangChain
  - `langchain_core.globals` used (not `langchain.globals`) — only `langchain-core`
    required, not the full `langchain` package

**LangChain integration — tests**

- `tests/test_integrations_langchain.py` — 24 tests, zero LLM API keys required
  - `TestContract` (9) — lookup/update/clear/exact-hit/semantic-miss/list-return
  - `TestNamespacing` (4) — model isolation, shared mode, clear resets dict
  - `TestSilentFailure` (3) — db errors in lookup/update/clear never raise
  - `TestAsync` (4) — alookup/aupdate/aclear/concurrent reads
  - `TestStats` (3) — dict shape, required keys, repr format
  - `TestGlobalRegistration` (1) — `set_llm_cache` / `get_llm_cache` round-trip

**LangChain integration — smoke test**

- `smoke_test_langchain.py` — standalone smoke test at repo root
  - Runs automatically via `setup.sh` after core smoke test
  - Skips gracefully (exit 0) if `langchain-core` is not installed
  - Covers: create → store → exact hit → unrelated miss → stats

**Developer tooling**

- `setup.sh` — updated to install `.[langchain]` extra and run both smoke tests
  sequentially; `Next steps` section updated to list actual `make` targets
- `Makefile` — new targets:
  - `make smoke` — runs `smoke_test.py` + `smoke_test_langchain.py`
  - `make smoke-core` — core smoke test only
  - `make smoke-langchain` — LangChain smoke test only
  - `make test` — core pytest suite
  - `make test-integrations` — LangChain + LlamaIndex integration tests
  - `make test-all` — full suite
  - `make test-cov` — full suite with coverage report
  - `make verify` — `smoke` + `test-all` (pre-commit full check)

**LangChain community PR artifact**

- `langchain_community_pr/sulci_cache_addition.py` — ready-to-paste addition
  for `langchain_community/cache.py` PR to `langchain-ai/langchain`

### Changed

- `pyproject.toml` — version bumped to `0.3.3`
- `pyproject.toml` — added `langchain = ["langchain-core>=0.1.0"]` optional extra
- `pyproject.toml` — added `pytest-asyncio==0.21.1` to `dev` deps
  (pinned — 0.23.x has a package collection bug)
- `pyproject.toml` — added `asyncio_mode = "auto"` to `[tool.pytest.ini_options]`
- `pyproject.toml` — added `"context-aware-semantic-cache"` keyword for PyPI search
- `sulci/__init__.py` — `_SDK_VERSION` bumped from `"0.3.0"` to `"0.3.3"`
  (was already out of sync with pyproject.toml since 0.3.1)

### Fixed (discovered during integration test development)

- `sulci/integrations/langchain.py` `clear()` — moved `_ns_caches.clear()` into
  a `finally` block so namespace dict is always reset even if a backend `clear()`
  raises an exception
- `tests/test_integrations_langchain.py` — assertion order in
  `test_clear_removes_all_partitions` corrected: `len(_ns_caches) == 0` must be
  checked _before_ any `lookup()` call, since `lookup()` calls `_cache_for()`
  which recreates namespace entries for any `llm_string` it encounters
- `tests/test_integrations_langchain.py` — `test_concurrent_lookups_no_crash`
  revised to check no exceptions are raised (not that all 20 concurrent SQLite
  reads return non-None — a single connection under high concurrency may return
  miss on some reads, which is acceptable behaviour)
- `tests/test_integrations_langchain.py` — `TestGlobalRegistration` import changed
  from `langchain.globals` to `langchain_core.globals` — only `langchain-core` is
  required, not the full `langchain` package

### Backward compatibility

- All existing code using local backends (`sqlite`, `chroma`, `faiss`, etc.)
  is completely unaffected — zero breaking changes
- `context_window=0` (default) remains stateless and identical to prior versions
- New `integrations` sub-package is purely additive — not imported unless
  explicitly requested by the caller

### Test count after this release

```
test_core.py                       27 tests
test_context.py                    35 tests
test_backends.py                    9 tests  (skipped if backend dep not installed)
test_connect.py                    32 tests
test_cloud_backend.py              25 tests
test_integrations_langchain.py     24 tests  ← new
────────────────────────────────────────────
Total                             152 tests
```

---

## [0.3.2] — 2026-03-27

### Patent & Legal

- Updated NOTICE file with US Patent Application No. 64/018,452
- Added Patent Pending badge and notice to README
- Updated PyPI description to include Patent Pending

### No code changes — library behaviour is unchanged

---

## [0.3.1] — 2026-03-27

### License

- Changed from MIT License to Apache License 2.0
- Added NOTICE file as required by Apache 2.0
- Updated pyproject.toml classifier to Apache Software License
- Added SPDX identifiers to all Python source files
- Rationale: Apache 2.0 includes patent retaliation clause and explicit
  patent grant; aligns with pending patent application IDF-SULCI-2026-001

### No code changes — library behaviour is unchanged

---

## [0.3.0] — 2026-03-25

### Added

- **Sulci Cloud backend** — `Cache(backend="sulci", api_key="sk-sulci-...")` routes
  cache operations to `api.sulci.io` via HTTPS. Zero infrastructure for the user —
  one parameter change from any self-hosted backend.
- `sulci/backends/cloud.py` — `SulciCloudBackend` via httpx
  - `search()` returns `(None, 0.0)` on timeout or any error — never crashes caller
  - `upsert()` failure is silent — fire and forget
  - `delete_user()` and `clear()` also fail silently
- `sulci.connect(api_key, telemetry=True)` — opt-in gateway to Sulci Cloud
  - Stores API key at module level for all `Cache(backend="sulci")` instances
  - Enables optional usage telemetry — flushed to `api.sulci.io` every 60 seconds
  - Strictly opt-in: `_telemetry_enabled = False` until `connect()` is called
- `Cache` gains two new constructor parameters:
  - `api_key` — API key for `backend="sulci"` (resolution: arg > env > `connect()`)
  - `telemetry` — per-instance opt-out (default `True`)
- `SULCI_API_KEY` environment variable — zero-code alternative to `api_key=`
- `sulci[cloud]` install extra — `pip install "sulci[cloud]"`
- `tests/test_connect.py` — 32 tests covering `sulci.connect()` and telemetry
- `tests/test_cloud_backend.py` — 25 tests covering `SulciCloudBackend` and wiring

### Changed

- Version bumped to `0.3.0`
- `README.md` updated with Sulci Cloud section and `sulci.connect()` docs
- `LOCAL_SETUP.md` updated with Week 2 and Week 3 setup instructions
- `pyproject.toml` — added `cloud = ["httpx>=0.27.0"]` extra

### Backward compatibility

- All existing code using local backends (`sqlite`, `chroma`, `faiss`, etc.) is
  completely unaffected — zero breaking changes
- `connect()` and `api_key=` are purely additive
- Default backend behaviour unchanged

---

## [0.2.5] — 2026-03-17

### Repository & Housekeeping

- Transferred repository from `id4git/sulci` to `sulci-io/sulci-oss` under new GitHub org
- Renamed repo from `sulci` to `sulci-oss` (PyPI package name `sulci-cache` and import `from sulci` unchanged)
- Added `LICENSE` (MIT) and `NOTICE` files to repo root with clear OSS/enterprise demarcation
- Updated `pyproject.toml` repository URLs to reflect new org and repo name

### Docs

- Added `LOCAL_SETUP.md` — full local development guide: venv setup, install, test runs, smoke test, troubleshooting
- Corrected test counts across `README.md` and `LOCAL_SETUP.md`:
  - `test_core.py`: 27 tests (was 26)
  - `test_context.py`: 35 tests (was 27)
  - `test_backends.py`: 9 tests (was unknown)
  - Total: 71 tests (was 53)
- Updated project structure tree in both docs to match actual repo layout (7 directories, 29 files)
- Removed inline changelog table from `README.md` — full history lives in `CHANGELOG.md`
- Fixed `pyproject.toml` comment to correctly distinguish repo root (`sulci-oss/`) from package directory (`sulci/`)

### No code changes — library behaviour is identical to 0.2.4

---

## [0.2.4] — 2026-03-16

- Release v0.2.4 — Developer Edition baseline — pre-enterprise transition

---

## [0.2.3] — 2026-03-16

- Release v0.2.3 — correct test counts, updated docs

---

## [0.2.2] — 2026-03-15

- Packaging fix: re-publish of 0.2.1 (PyPI file conflict resolution)

---

## [0.2.1] — 2026-03-11

- Context-aware benchmark suite: `--context` flag
- 25 session pools, brute-force cosine scan
- Results: +20.8pp resolution accuracy

---

## [0.2.0] — 2026-03-10

### Added

- **Context-aware caching** for multi-turn LLM conversations
- `sulci/context.py` — new module with `ContextWindow` and `SessionStore`
  - `ContextWindow`: sliding window of turns per session with exponential
    decay blending (`lookup_vec = α·query + (1-α)·Σwᵢ·historyᵢ`)
  - `SessionStore`: concurrent session manager with TTL-based eviction
- `Cache` gains four new init parameters:
  - `context_window` — turns to remember per session (0 = stateless, default)
  - `query_weight` — current query weight vs blended history (default: 0.70)
  - `context_decay` — exponential decay per turn (default: 0.50)
  - `session_ttl` — idle session eviction in seconds (default: 3600)
- `cached_call()`, `get()`, `set()` now accept `session_id` parameter
- All results include `context_depth` field (0 = no context used)
- New context management methods: `get_context()`, `clear_context()`,
  `context_summary()`
- `sulci/__init__.py` now exports `ContextWindow` and `SessionStore`
- `examples/context_aware.py` — 4-demo walkthrough, no API key required
- `tests/test_context.py` — 27 tests covering ContextWindow, SessionStore,
  and Cache integration
- Updated `anthropic_example.py` with `session_id` and `Chat` wrapper

### Fixed

- `tests/test_core.py` — all `cache.get()` call sites updated to unpack
  3-tuple `(response, sim, context_depth)` instead of 2-tuple
- CI workflow updated to also run `test_context.py`

### Changed

- Version bumped to `0.2.0`
- `README.md` updated with context-awareness section and full API reference

### Backward compatibility

- `context_window=0` (default) is identical to v0.1.x behaviour
- No breaking changes — existing code requires zero modifications

---

## [0.1.1] — 2026-03-07

### Added

- Full library structure: `sulci/`, `backends/`, `embeddings/`
- Six vector backends: ChromaDB, Qdrant, FAISS, Redis, SQLite, Milvus
- Two embedding providers: MiniLM/MPNet/BGE (local), OpenAI API
- `Cache.cached_call()` — drop-in LLM wrapper
- `Cache.get()` / `set()` — manual cache control
- `Cache.stats()` — hit rate, cost savings tracking
- TTL-based cache expiry
- Per-user personalized caching via `user_id`
- GitHub Actions: auto-publish on tag, test matrix (Python 3.9–3.12, 3 OS)
- pytest suite: 20 core tests + backend contract tests
- Examples: `basic_usage.py`, `anthropic_example.py`

### Fixed

- `pyproject.toml` build backend changed from `setuptools.backends.legacy`
  to correct `setuptools.build_meta`
- Removed mandatory `numpy>=1.24` core dependency (now optional per backend)

---

## [0.1.0] — 2026-03-07

### Added

- Initial release — 6 backends, MiniLM, TTL, personalization, stats
