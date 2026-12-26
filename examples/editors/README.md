# Try Sulci from your editor

Use this to try Sulci on an AI app or agent you're building, without leaving your editor.

- **In VS Code, Grok Build (formerly Cursor) or Devin Desktop (formerly Windsurf), use the
  [Sulci Cache extension](#the-sulci-cache-extension).** It sets up your project, starts the proxy, and shows each
  call in a panel. It was walked end to end on 2026-12-16 in all three editors.
- **Without the extension**, the recipes further down do the same with plain tasks and launch configurations, for
  those editors and for PyCharm. There's also an MCP server for your editor's agent. These were walked end to end on
  2026-12-14 in the editors they name.

[Walked with](#walked-with) lists what each walk covered.

The safe way to start is **observe mode**. The app runs exactly as it does today: every call goes to your model and
gets your model's answer. Next to each call, Sulci records what it *would* have served from the cache. Afterwards you
review those would-be answers and read a measured report. Your users never see a cached answer until you decide to
serve them.

> **What this is not for:** putting Sulci in front of your editor's own coding assistant (Copilot Chat, the agents in
> Grok Build and Devin Desktop, Claude Code). Their calls mostly offer tools, and Sulci passes such calls
> through without caching them (see [What gets skipped](#what-gets-skipped)). You would see almost no hits.

## What you need

- Python **3.10 or newer** for the proxy and the MCP server, in a virtual environment in your project (`.venv`).
- `pip install "sulci[sqlite,proxy]"` (add `mcp` for the MCP server: `"sulci[sqlite,proxy,mcp]"`). The `sqlite` extra
  brings the local embedding model that the default backend uses. Without it the proxy cannot start.
- The first start downloads that embedding model (MiniLM, about 90 MB on disk), so the first start is slower than the
  next ones.
- **VS Code and VS Code-based editors:** Microsoft's Python extension (`ms-python.python`). It brings the Python
  Debugger (`ms-python.debugpy`), which the `debugpy` launch type needs, and it provides
  `${command:python.interpreterPath}`, which the tasks use. Without it, the editor can't start the `debugpy` launch
  configuration, and the tasks can't find Python. The Sulci Cache extension uses it too, to find the interpreter
  you selected.

Add these to your `.gitignore`:

```
.env
.sulci/
.claude/settings.local.json
```

`.sulci/` holds the observe file, which keeps a sample of questions and answers in clear text.
`.claude/settings.local.json` is where Claude Code records your own approval of a project's MCP server.

## The Sulci Cache extension

**Sulci Cache** (`sulci-labs.sulci-cache`) is Sulci Labs' extension for VS Code and the editors built on it. It runs
the observe recipe below for you:
- It adds a launch configuration to your project.
- It starts and stops the proxy in a terminal you can see.
- It lists each call in a **Calls** view as it happens.

You still need the Python side from [What you need](#what-you-need) installed in your project's interpreter. The
extension asks for sulci 1.13.0 or later. With 1.14.0 the proxy's log isn't filled with the panel's polls.

### Install it

- **VS Code:** install it from the Marketplace. In the Extensions view, search for `@id:sulci-labs.sulci-cache`.
  Searching for the name alone may list other extensions first. On the first install, VS Code asks whether you trust
  the publisher Sulci Labs and notes that it isn't verified. Choose **Trust Publisher & Install**.
- **Grok Build and Devin Desktop** install extensions from Open VSX, where Sulci Cache isn't listed yet. Install it
  from the release file instead. Download it and check it:

  ```
  curl -LO https://github.com/sulci-io/sulci-devtools/releases/download/vscode-v0.1.0/sulci-cache.vsix
  curl -LO https://github.com/sulci-io/sulci-devtools/releases/download/vscode-v0.1.0/sulci-cache.vsix.sha256
  shasum -a 256 -c sulci-cache.vsix.sha256
  ```

  The last line should print `sulci-cache.vsix: OK`. Then run **Extensions: Install from VSIX…** from the Command
  Palette and pick the file. The editor lists the publisher as `sulci-labs`.
- **The folder must be trusted.** The extension runs Python from your project, so it is off in Restricted Mode. If
  the editor opened your app's folder in Restricted Mode, trust the folder. Devin Desktop asks while it installs.
  Choose **Trust Workspace & Install**.

### Try it on your app

1. **Open your app's own folder**, the one with your app's code and its `.venv`. Select that `.venv`'s interpreter
   (**Python: Select Interpreter**).
2. **Click the Sulci icon (≋).** It's in the activity bar. In Grok Build it sits at the top of the side bar.
3. **Set up this project.** The extension reads your app's source on your machine and reports how it calls a model,
   for example `OpenAI SDK found (app.py:14)`. It then shows a diff that adds a **Run app through Sulci (observe)**
   configuration to `.vscode/launch.json`. Nothing is written until you click **Add**. A second run says there is
   nothing to change.
4. **Start (observe).** The proxy starts in a task terminal whose first line shows the Python it runs, for example
   `…/your-app/.venv/bin/python -m sulci.proxy … --observe`. The first start loads (and may download) the embedding
   model. Wait for `Uvicorn running on http://127.0.0.1:8787`. The Calls view then says *Observing on port 8787: run
   your app*. The extension puts its files in `.sulci/`, which ignores itself in git.
5. **Run your app** through the proxy: from a terminal with the base URL set, or with the launch configuration Set up
   added. For example:

   ```
   OPENAI_BASE_URL=http://127.0.0.1:8787/v1 .venv/bin/python app.py
   ```

   Each call shows up as a row in the Calls view: would-hit (with its similarity), would-miss or skipped, the model,
   and your model's time. The status bar counts this window's calls. If a row ends with a reason, the cache would
   have treated that call differently. For example, `identifier_guard` means the answer wasn't stored (see
   [What gets skipped](#what-gets-skipped)). If the panel is narrow, the reason is cut off: hover over the row to see
   the proxy's headers and the reason in words.
6. **Summary** (the Calls view's `…` menu) writes `.sulci/observe-summary.json`, with numbers only. It then offers to
   open **Savings preview** in the Sulci dashboard, where you can import the file to see the run priced (you sign in
   there).
   - The file counts every observed run kept in this folder's `.sulci/`, from any editor. The status bar counts only
     this window's calls, so the two numbers can differ.
   - In the macOS file dialog, `.sulci` is hidden. Press **⌘⇧.** to show hidden files, or **⌘⇧G** and type the path.
7. **Stop** (■) stops the proxy. The rows stay, marked *earlier run*.

The same menu has **Rate**, **Report**, **Status** and **Forget**, which run the `python -m sulci.observe` tools
described in the recipe below. **⚡** switches the proxy to serving from the cache, after asking.

### Good to know

- **Which Python.** The extension runs the interpreter your Python extension has selected. The `sulciCache.pythonPath`
  setting, if you set it, comes first, even when you've selected another interpreter. Without either, it runs
  `python3`. The task terminal's first line shows which one it used.
- **A small run says little.** A few calls let you see the extension work. A report worth reading needs your app's
  real traffic.
- **Removing it.** In Grok Build, after **Uninstall**, the extension stays in the list until you run **Developer:
  Reload Window**.
- **Not through the extension yet:** the OpenAI Responses API and Gemini. **Set up this project** warns about both.
- **Streamed calls** are answered from the cache like any other call from sulci 1.17.0, as a stream. Sulci Cache 0.1.2
  still says they aren't: it was written for sulci 1.16.0.

## Without the extension: the VS Code run recipe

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
4. Open the file that starts your app and run **Run app through Sulci (observe)** from the Run and Debug view.
   The proxy starts first, on `127.0.0.1:8787`. Then your app starts with `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL`
   pointing at it. Your app's code doesn't change, and your API key still goes to your provider. VS Code waits for
   the proxy's `Uvicorn running on …` line before it starts the app. The first start loads (and may download) the
   embedding model, so VS Code can show *Waiting for preLaunchTask* for a while: let it finish.
5. Use the app as you normally would: click through it, run its tests, or replay an eval set.
6. Run the tasks (**Tasks: Run Task**):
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
   - To see what each call did as it happens, open `http://localhost:8787/calls` (sulci 1.13.0): the proxy's last
     calls with their labels and reasons, and no question or answer text.
7. To serve hits for real, run **Sulci: proxy (serve)** instead, or put Sulci in your code (see the
   [main README](../../README.md)).

The proxy keeps running after your app stops. Stop it with **Tasks: Terminate Task**.

To start an observe run over, stop the proxy and delete `.sulci/observe.db*` and `.sulci/db`. Don't delete
`.sulci/mcp_db` while an editor's MCP server is running (see [the MCP server](#the-mcp-server-for-your-editors-agent)).

**Node apps:** the second configuration in `launch.json` does the same for a Node program. The proxy still runs on
Python. The Node debugger doesn't read `.env` by itself: once you have a `.env`, add
`"envFile": "${workspaceFolder}/.env"` to that configuration. (The Node configuration was not part of the
2026-12-14 walks.)

## Without the extension: Grok Build (formerly Cursor) and Devin Desktop (formerly Windsurf)

Both read the same `.vscode/tasks.json`, `.vscode/launch.json` and `.vscode/extensions.json`, and both install
Microsoft's Python extensions from the Open VSX registry. Follow the VS Code recipe above, with these differences:

- **Open the editor, not the agent view.** Both apps start on their agent view. In Grok Build, click **IDE ↗**. In
  Devin Desktop, choose **IDE** from the **Agents** menu at the top left. Then **File › Open Folder**.
- **Devin Desktop opens a new folder in Restricted Mode.** Trust the folder (the banner's **Manage**): tasks and
  debugging stay off until you do. It also offers the recommended extensions: accept them.
- **Grok Build doesn't offer the recommended extensions by itself.** Open Extensions and search `@recommended`: the
  **Workspace Recommendations** list shows Python and Python Debugger. Install the two published by `ms-python`.
- **Start the run from the run menu** at the top right of the editor: **Python Debugger: Debug using launch.json →
  Run app through Sulci (observe)**. (Run and Debug works too. Grok Build's side bar hides its icon; **Cmd-Shift-D**
  opens it.)

## JetBrains IDEs (PyCharm)

There's no plugin. Do the same thing with two run configurations. Start the proxy first, then your app.

1. **Select the interpreter.** PyCharm may not pick up your `.venv` by itself: **Settings | Project | Python
   Interpreter**, then choose `.venv/bin/python`.
2. **Run | Edit Configurations | + | Python**, named *Sulci proxy (observe)*: switch **script** to **module**,
   module `sulci.proxy`, parameters
   `--observe --host 127.0.0.1 --port 8787 --db-path .sulci/db --observe-path .sulci/observe.db`, working directory
   the project root. It needs no API key.
3. In your app's run configuration, add the environment variables `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` and
   `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`. Put your provider key in a `.env` file and name that file (not the
   `.venv` folder) under **Paths to ".env" files**.
4. **Run *Sulci proxy (observe)* first** and wait for `Uvicorn running on http://127.0.0.1:8787`. PyCharm shows
   uvicorn's log in red because it goes to stderr; red here isn't an error. Then run your app's configuration.
5. Run the `python -m sulci.observe …` commands from the tasks above in the terminal, for example
   `.venv/bin/python -m sulci.observe status .sulci/observe.db`.

**Don't** add the proxy under your app's **Before launch → Run Another Configuration.** PyCharm waits for a
before-launch configuration to finish, and the proxy never finishes, so your app never starts. A Compound
configuration would start both at once, before the proxy is ready (not walked).

## The MCP server, for your editor's agent

`sulci-mcp` gives an agent three tools: `cache_lookup`, `cache_store` and `cache_stats`. They're useful for poking at a
cache from chat, or for an agent that answers the same expensive question across runs. The agent decides when to call
them, so the MCP server saves only what the agent chooses to look up.

### The config files

Each editor reads its own file. Copy the one for your editor:

| Editor | File in your project | Copy from |
|---|---|---|
| VS Code (Copilot Chat) | `.vscode/mcp.json` | [`vscode/mcp.json`](vscode/mcp.json) |
| Claude Code (in a terminal, or inside JetBrains Air) | `.mcp.json` | [`mcp-portable.json`](mcp-portable.json) |
| Devin Desktop | `.mcp.json` | [`mcp-portable.json`](mcp-portable.json) |
| Grok Build | `.cursor/mcp.json` | [`mcp-portable.json`](mcp-portable.json) |

**Fill in the path.** Editors launched from the Dock or Start menu don't have your virtual environment on their
`PATH`, so a bare `"command": "sulci-mcp"` fails ("No such file or directory"). The files ship with the placeholder
`/ABSOLUTE/PATH/TO/your-project`. From your project root, replace it with the real path (macOS and Linux):

```
sed -i.bak "s|/ABSOLUTE/PATH/TO/your-project|$PWD|g" .vscode/mcp.json .mcp.json .cursor/mcp.json && rm -f .vscode/mcp.json.bak .mcp.json.bak .cursor/mcp.json.bak
```

Name only the files you copied. If your virtual environment isn't `.venv`, fix the `command` by hand. On Windows the
command is `.venv\Scripts\sulci-mcp.exe` (not walked). The filled-in files hold a path on your machine. Either keep
them out of git, or commit the placeholder versions and have each developer run the line above.

To give the agent only the two read tools, add `"--read-only"` to the arguments.

### Starting it in each editor

- **VS Code:** open Copilot Chat in **Agent** mode and ask it to use the tool, for example *"Use the sulci
  cache_stats tool."* VS Code starts the server when the chat needs it. Click **Allow** on each tool's first call.
  Don't use the **Start** link above the server in `mcp.json` before you've sent a chat message: it fails with
  "Cannot start an MCP server before the session runtime has been created".
- **Claude Code:** start a new session in the project. It asks once whether to use the project's MCP server
  `sulci`. Choose **Use this MCP server** (the default choice is to continue without it). `/mcp` should then list
  `sulci` under **Project MCPs**. Each tool's first call asks; choose **Yes**. Inside **JetBrains Air**, add the server
  through `.mcp.json` as here. A server added only under Air's **Settings | AI | Air | MCP Servers** did not reach
  Claude Code's sessions in our walk.
- **Devin Desktop:** open the agent (**Cmd-L**, set to Local) and ask for the tool. Devin asks **Allow / Reject**
  before each call.
- **Grok Build:** open **Customize** and choose **MCPs**. The server appears under **Disabled**, tagged with your project's name.
  Click it and switch it on; it moves to **Connected** with 3 tools. Grok Build groups the tools into **Reads**
  (`cache_lookup`, `cache_stats`) and **Writes** (`cache_store`), and both default to **Allow all**: the agent
  writes to the cache without asking. Set **Writes** to ask if you want a prompt.

### When something looks wrong

- **Read each Allow prompt.** If the server isn't loaded, an agent may improvise instead: shell commands that call
  `sulci-mcp` or a made-up `sulci` command, or scripts that download things. Reject those and fix the config. In our
  walks, Grok Build's agent ran such commands without asking before the server was switched on.
- **The MCP cache is separate.** `sulci-mcp` keeps its own cache in `.sulci/mcp_db`, apart from the proxy's
  `.sulci/db` and the observe file, so `cache_stats` doesn't show your app's calls. Its hit and miss counts are kept
  per server process and start at zero each time the editor starts the server. The stored entries stay.
- **Don't delete `.sulci/mcp_db` while a server is running.** The running server keeps the deleted database open, and
  every store fails with `attempt to write a readonly database` until the editor restarts the server (quit the
  editor, or end its agent session).

GitHub's Copilot cloud agent isn't covered here. Each task runs in a fresh environment, so a local cache would start
empty every time. For scheduled agent runs on GitHub, see [`../gh_aw_sulci_mcp.md`](../gh_aw_sulci_mcp.md), which keeps
the cache between runs.

## What gets skipped

The proxy forwards these calls without looking them up. Observe mode records each one as skipped, with the reason:

- **Calls that offer tools.** An agent's tool loop isn't cached. Its repeated final answers can be.
- **Follow-ups in a conversation, personal details, and questions about one record or right now.** These are the chat
  rules (`sulci.chat_rules`), so one conversation's or one user's answer is never served to another.

Streaming is not a reason to skip a call. A streamed call (`"stream": true`) is looked up under the same rules, and
observe mode gives it a verdict. From sulci 1.17.0 a hit is answered as a stream, in OpenAI's or Anthropic's format. On
a miss the model's stream reaches your app unchanged, and its answer is stored when the stream ends cleanly (sulci
1.17.1; 1.16.0 and 1.17.0 usually missed answers streamed to the OpenAI SDK).

These are forwarded, and the answer is never stored:

- **Replies that are tool calls.** A stale one would send an agent to the wrong place.
- **Answers the model didn't finish** (sulci 1.12.0): cut off by `max_tokens`, stopped by a content filter, or ending
  any other way than OpenAI `stop` / Anthropic `end_turn`. The proxy says `finish_length` (or the reason) in
  `x-sulci-reason`. If your app sets a small `max_tokens`, raise it, or nothing is cached.
- **Answers that name a code or number the question doesn't** (`identifier_guard`). An answer about error E42 must
  never answer a question about E24, so an answer whose codes differ from the question's is not stored. Abbreviations
  with a digit count as codes too, so an `IPv4` answer never answers an `IPv6` question. Up to sulci 1.14.0 that
  included `2FA`: an answer that mentions it to a question that doesn't isn't stored. From sulci 1.15.0, `2FA` is
  read as a term, as Sulci Cloud already reads it.
- **Answers that don't give the question's quantity** (`identifier_guard` too, from sulci 1.17.2). A
  question about `50 mg`, `$1,200` or `30 days` is only answered from the cache by an answer with exactly that number
  for the unit, so one about 1,000 mg never answers one about 2,000 mg. An answer that leaves the number out isn't
  stored. From sulci 1.17.3 clock times count too (`9 am` is not `11 am`), and `5 business days` is not `5 days`.

  From sulci 1.18.0, an answer that fails only on an amount or a clock time is kept for the same question. A bread recipe
  that says `450°F` is stored, and served when someone asks that question again, but never to another question. The README lists where this
  doesn't apply.

- **Calls that search the web** (`web_search`, from sulci 1.18.1). The answer is about that moment, so it always comes from
  the model: `web_search_options`, a search model such as `gpt-4o-search-preview` or `sonar`, and the like.

And this doesn't work through the proxy at all:

- **OpenAI's Responses API** (`/v1/responses`). The proxy serves `/v1/chat/completions` and `/v1/messages` only. Use
  the library for an app built on the Responses API.

## Keep the proxy on your machine

The proxy listens on `127.0.0.1` and these files keep it there. **A cache hit is answered without checking any API
key**, so anyone who can reach the proxy can read what it has cached. Don't bind it to `0.0.0.0`, and don't forward
its port from a dev container or a Codespace.

## Walked with

### The extension

Sulci Cache 0.1.0 was walked end to end on 2026-12-16, on macOS (Apple silicon), with sulci 1.14.0 and Python 3.15.2
in the app's `.venv`. In each editor, a walk covered these steps:
1. install the extension;
2. **Set up this project** found the OpenAI SDK;
3. **Start (observe)** ran the proxy with the selected interpreter;
4. the app, run from a terminal with `OPENAI_BASE_URL` set, asked one question in two wordings, and the Calls view
   showed the second as a would-hit;
5. **Summary** wrote the file;
6. **Stop** stopped the proxy.

Running the app with the launch configuration that Set up adds was not part of these walks. Importing the summary
into Savings preview was walked once, from VS Code.

| Editor | Installed from | Asked on install | Versions |
|---|---|---|---|
| VS Code | the Marketplace (`@id:sulci-labs.sulci-cache`) | trust the publisher | |
| Grok Build (formerly Cursor) | `sulci-cache.vsix` | nothing | 3.34.23 |
| Devin Desktop (formerly Windsurf) | `sulci-cache.vsix` | trust the folder | 3.17.19 |

### The recipes and the MCP server

Each recipe was run end to end on 2026-12-14, on macOS (Apple silicon), with sulci 1.12.0 and Python 3.12. A walk
means: the run recipe printed the app's answers and `Sulci: observe status` showed one would-miss and one would-hit
for a question asked twice in different words; the MCP server answered `cache_stats`, stored an answer, and returned
it for a reworded question.

| Editor | Run recipe | MCP server | Versions |
|---|---|---|---|
| VS Code with Copilot Chat | ✅ | ✅ `.vscode/mcp.json` | |
| Grok Build (formerly Cursor) | ✅ | ✅ `.cursor/mcp.json` | 3.34.14; `ms-python.python` 2025.6.2, `ms-python.debugpy` 2026.6.1 |
| Devin Desktop (formerly Windsurf) | ✅ | ✅ `.mcp.json` | `ms-python.python` 2026.14.0, `ms-python.debugpy` 2026.6.0 |
| PyCharm | ✅ | n/a | 2026.3.1 |
| Claude Code in JetBrains Air (PyCharm) | n/a | ✅ `.mcp.json` | Claude Code 2.1.346 |

Not walked, with or without the extension: the Node launch configuration, Windows and Linux, other JetBrains IDEs, and
other VS Code-based editors.
If you try one of them, the files should work the same way, but we haven't checked.
