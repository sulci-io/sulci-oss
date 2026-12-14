# Try Sulci from your editor

Use this to try Sulci on an AI app or agent you're building, without leaving VS Code (or Cursor, Windsurf or
another VS Code-based editor) or a JetBrains IDE.

The safe way to start is **observe mode**. The app runs exactly as it does today: every call goes to your model and
gets your model's answer. Next to each call, Sulci records what it *would* have served from the cache. Afterwards you
review those would-be answers and read a measured report. Your users never see a cached answer until you decide to
serve them.

> **What this is not for:** putting Sulci in front of your editor's own coding assistant (Copilot Chat, Cursor's agent,
> Claude Code, JetBrains AI Assistant). Those tools stream their replies and mostly make tool calls, and Sulci passes
> both through without caching them (see [What gets skipped](#what-gets-skipped)). You would see almost no hits.

## What you need

- Python **3.10 or newer** for the proxy and the MCP server.
- `pip install "sulci[sqlite,proxy]"` (add `mcp` for the MCP server: `"sulci[sqlite,proxy,mcp]"`). The `sqlite` extra
  brings the local embedding model that the default backend uses. Without it the proxy cannot start.
- The first start downloads that embedding model (MiniLM), so the first start is slower than the next ones.
- **VS Code:** Microsoft's Python extension (`ms-python.python`). It brings the Python Debugger (`ms-python.debugpy`),
  which the `debugpy` launch type needs, and it provides `${command:python.interpreterPath}`, which the tasks use.
  Without it, VS Code can't start the `debugpy` launch configuration, and the tasks can't find Python.

## VS Code: the run recipe (no Sulci extension needed)

1. Copy [`vscode/tasks.json`](vscode/tasks.json), [`vscode/launch.json`](vscode/launch.json) and
   [`vscode/extensions.json`](vscode/extensions.json) into your project's `.vscode/` folder. If you already have those
   files, merge in the entries. `extensions.json` makes VS Code offer the Python extensions if they're missing.
2. Put your provider key in a `.env` file at the project root, one line per key (`OPENAI_API_KEY=sk-…` or
   `ANTHROPIC_API_KEY=sk-ant-…`), and add `.env` to your `.gitignore`. The Python launch configuration reads
   `${workspaceFolder}/.env` (the Python Debugger's default). Don't put a `*_BASE_URL` there: the launch configuration
   sets those, and they must point at the proxy. A key set in your shell (`OPENAI_API_KEY=… code .`) reaches VS Code
   only if VS Code wasn't already running; an open window keeps the environment it started with.
3. Select the Python interpreter that has Sulci installed (**Python: Select Interpreter**). The task starts the proxy
   with that interpreter (`python -m sulci.proxy`), so nothing has to be on your `PATH`.
4. Add `.sulci/` to your `.gitignore`. The observe file keeps a sample of questions and answers, in clear text.
5. Open the file that starts your app and run **Run app through Sulci (observe)** from the Run and Debug view.
   The proxy starts first, on `127.0.0.1:8787`. Then your app starts with `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL`
   pointing at it. Your app's code doesn't change, and your API key still goes to your provider. VS Code waits for
   the proxy's `Uvicorn running on …` line before it starts the app. The first start loads (and may download) the
   embedding model, so VS Code can show *Waiting for preLaunchTask* for a while: let it finish.
6. Use the app as you normally would: click through it, run its tests, or replay an eval set.
7. Run the tasks (**Tasks: Run Task**):
   - **Sulci: observe status**: the counts so far. A call your provider rejected (a wrong or missing key gives a
     401) is still counted as a call: the proxy looks a question up before it forwards it. Check that your app's
     calls succeed before you read the counts.
   - **Sulci: rate would-be hits**: for each question you see the answer the cache would have served next to the
     answer your model gave, and you decide in the terminal whether the cached one is acceptable. The similarity
     score is hidden so it doesn't sway you.
   - **Sulci: observe report**: the measured numbers.
   - **Sulci: observe summary (for the dashboard)**: writes `.sulci/observe-summary.json`, with numbers only, no text.
     If you have a Sulci Cloud account, import it under **Savings preview** in the dashboard to see the same run with
     your own prices. The dashboard takes it only from a signed-in session, never with an API key.
   - **Sulci: forget observed questions and answers**: deletes the stored text when you're done. The numbers stay.
8. To serve hits for real, run **Sulci: proxy (serve)** instead, or put Sulci in your code (see the
   [main README](../../README.md)).

The proxy keeps running after your app stops. Stop it with **Tasks: Terminate Task**.

**Node apps:** the second configuration in `launch.json` does the same for a Node program. The proxy still runs on
Python. The Node debugger doesn't read `.env` by itself: once you have a `.env`, add
`"envFile": "${workspaceFolder}/.env"` to that configuration.

### Other VS Code-based editors

Cursor, Windsurf and other VS Code-based editors read the same `.vscode/tasks.json` and `.vscode/launch.json`. The
interpreter variable `${command:python.interpreterPath}` needs a Python extension that provides it. If yours doesn't,
replace it with the path to the Python that has Sulci installed.

## JetBrains IDEs

There's no plugin. Do the same thing with a run configuration:

1. **Run | Edit Configurations | + | Python** (or **Shell Script**) named *Sulci proxy (observe)*: module `sulci.proxy`,
   parameters
   `--observe --host 127.0.0.1 --port 8787 --db-path .sulci/db --observe-path .sulci/observe.db`, working directory
   the project root.
2. In your app's run configuration, add the environment variables `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` and
   `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`, and under **Before launch** add **Run Another Configuration → Sulci
   proxy (observe)**.
3. Run the `python -m sulci.observe …` commands from the tasks above in the terminal.

## The MCP server, for your editor's agent

`sulci-mcp` gives an agent three tools: `cache_lookup`, `cache_store` and `cache_stats`. They're useful for poking at a
cache from chat, or for an agent that answers the same expensive question across runs. The agent decides when to call
them, so the MCP server saves only what the agent chooses to look up.

- **VS Code:** copy [`vscode/mcp.json`](vscode/mcp.json) to `.vscode/mcp.json`.
- **Portable format** (read by VS Code and by other tools that look for a project's `.mcp.json`, such as Claude
  Code): save [`mcp-portable.json`](mcp-portable.json) as `.mcp.json` at the project root.
- **JetBrains AI Assistant:** **Settings | Tools | AI Assistant | Model Context Protocol (MCP)**, add a server and paste
  the `sulci` entry from `mcp-portable.json`.

Both files run `sulci-mcp` from your `PATH`. If it isn't on your `PATH`, give the full path to the `sulci-mcp` inside
your virtual environment, or, if you use [uv](https://docs.astral.sh/uv/), use `"command": "uvx"` with
`"args": ["--from", "sulci[sqlite,mcp]", "sulci-mcp", …]`. To give the agent only the two read tools, add
`"--read-only"` to the arguments.

GitHub's Copilot cloud agent isn't covered here. Each task runs in a fresh environment, so a local cache would start
empty every time. For scheduled agent runs on GitHub, see [`../gh_aw_sulci_mcp.md`](../gh_aw_sulci_mcp.md), which keeps
the cache between runs.

## What gets skipped

The proxy forwards these calls without looking them up. Observe mode records each one as skipped, with the reason:

- **Streamed calls** (`"stream": true`). Most chat UIs stream. If yours does, every call shows as skipped. To try Sulci
  on such an app, use the library around the stream: look up first, show a hit at once, and on a miss stream from
  your model and store the assembled answer.

  ```python
  answer, similarity, depth = cache.get(question)
  if answer is None:
      answer = "".join(stream_from_your_model(question))  # show the chunks as they arrive
      cache.set(question, answer)
  ```

- **Calls that offer tools.** An agent's tool loop isn't cached. Its repeated final answers can be.
- **Follow-ups in a conversation, personal details, and questions about one record or right now.** These are the chat
  rules (`sulci.chat_rules`), so one conversation's or one user's answer is never served to another.

These are forwarded, and the answer is never stored:

- **Replies that are tool calls.** A stale one would send an agent to the wrong place.
- **Answers the model didn't finish** (sulci 1.12.0): cut off by `max_tokens`, stopped by a content filter, or ending
  any other way than OpenAI `stop` / Anthropic `end_turn`. The proxy says `finish_length` (or the reason) in
  `x-sulci-reason`. If your app sets a small `max_tokens`, raise it, or nothing is cached.

And this doesn't work through the proxy at all:

- **OpenAI's Responses API** (`/v1/responses`). The proxy serves `/v1/chat/completions` and `/v1/messages` only. Use
  the library for an app built on the Responses API.

## Keep the proxy on your machine

The proxy listens on `127.0.0.1` and these files keep it there. **A cache hit is answered without checking any API
key**, so anyone who can reach the proxy can read what it has cached. Don't bind it to `0.0.0.0`, and don't forward
its port from a dev container or a Codespace.
