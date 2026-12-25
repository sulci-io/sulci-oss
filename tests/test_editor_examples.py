# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_editor_examples.py — examples/editors/ stays runnable (oss-0089).

The editor recipes are config files, so nothing else runs them. Without this suite, a renamed flag, a moved module
or a reworded uvicorn log line would break them quietly. Each test reads the shipped files and checks them against
the code they call:

* every file is strict JSON (VS Code accepts comments; other tools do not);
* every ``sulci.proxy`` and ``sulci-mcp`` invocation is accepted by the real argument parser;
* every ``sulci.observe`` task runs, against a real observe file written by ``Cache(observe=True)``;
* the launch configurations point at the port the proxy task opens, and name tasks that exist;
* the background task's begin/end patterns are lines uvicorn still prints, under the keys VS Code reads (oss-0091);
* VS Code is offered the extensions the files need, and no API key is written into a launch configuration (oss-0091);
* the MCP files run ``sulci-mcp`` from the project's venv by a full path the guide fills in, and the guide names only
  the editors that were walked, each with the config file it reads (oss-0093, the 2026-12-14 walks);
* the proxy stays on 127.0.0.1 (a hit is served without checking any key: app.py, design decision 4);
* the install line names the ``sqlite`` extra, which the default backend needs.

The parser checks need fastapi / mcp (Python 3.10+) and skip without them. The rest runs on every Python.
"""
from __future__ import annotations

import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

import sulci
from sulci import Cache
from sulci import observe

ROOT = Path(__file__).resolve().parent.parent
EDITORS = ROOT / "examples" / "editors"
TASKS = EDITORS / "vscode" / "tasks.json"
LAUNCH = EDITORS / "vscode" / "launch.json"
MCP_VSCODE = EDITORS / "vscode" / "mcp.json"
MCP_PORTABLE = EDITORS / "mcp-portable.json"
EXTENSIONS = EDITORS / "vscode" / "extensions.json"
GUIDE = EDITORS / "README.md"

WS = "/ws"  # stands in for ${workspaceFolder}
# oss-0093: editors started from the Dock don't have the venv on PATH, so a bare "sulci-mcp" fails ("No such file or
# directory", the 2026-12-14 VS Code walk). The files ship this placeholder; the guide's sed line fills it in.
PLACEHOLDER = "/ABSOLUTE/PATH/TO/your-project"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _subst(args, ws: str = WS) -> list:
    return [a.replace("${workspaceFolder}", ws).replace(PLACEHOLDER, ws) for a in args]


def _tasks() -> list:
    return _load(TASKS)["tasks"]


def _module_tasks(module: str) -> list:
    """Tasks that run ``python -m <module>``, as (label, args after the module)."""
    out = []
    for t in _tasks():
        args = t.get("args", [])
        if args[:2] == ["-m", module]:
            out.append((t["label"], args[2:]))
    return out


def _mcp_entries() -> list:
    return [("vscode", _load(MCP_VSCODE)["servers"]["sulci"]),
            ("portable", _load(MCP_PORTABLE)["mcpServers"]["sulci"])]


# ── the files themselves ──────────────────────────────────────────────────────────────────────────────────────────

def test_every_file_is_strict_json():
    files = sorted(EDITORS.rglob("*.json"))
    assert {f.name for f in files} == {"tasks.json", "launch.json", "mcp.json", "mcp-portable.json", "extensions.json"}
    for f in files:
        _load(f)  # raises on comments or trailing commas


def test_tasks_run_through_the_selected_interpreter():
    for t in _tasks():
        assert t["command"] == "${command:python.interpreterPath}", t["label"]
        assert t["type"] == "process", t["label"]


def test_the_modules_the_tasks_run_exist():
    assert (ROOT / "sulci" / "proxy" / "__main__.py").is_file()
    assert 'if __name__ == "__main__":' in (ROOT / "sulci" / "observe.py").read_text(encoding="utf-8")
    assert importlib.util.find_spec("sulci.observe") is not None


def test_mcp_entries_run_the_console_script_that_exists():
    scripts = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^sulci-mcp\s*=\s*"sulci\.integrations\.mcp_server:main"', scripts, re.M)
    for name, entry in _mcp_entries():
        assert entry["command"] == f"{PLACEHOLDER}/.venv/bin/sulci-mcp", name
    assert _load(MCP_VSCODE)["servers"]["sulci"]["type"] == "stdio"


# ── the proxy stays local, and the app finds it ───────────────────────────────────────────────────────────────────

def _flag(args: list, name: str):
    return args[args.index(name) + 1] if name in args else None


def test_the_proxy_tasks_bind_loopback_only():
    proxy = _module_tasks("sulci.proxy")
    assert {label for label, _ in proxy} == {"Sulci: proxy (observe)", "Sulci: proxy (serve)"}
    for label, args in proxy:
        assert _flag(args, "--host") == "127.0.0.1", label
    for f in EDITORS.rglob("*"):
        if f.is_file():
            assert "0.0.0.0" not in f.read_text(encoding="utf-8").replace("`0.0.0.0`", ""), f


def test_only_the_observe_task_observes():
    proxy = dict(_module_tasks("sulci.proxy"))
    assert "--observe" in proxy["Sulci: proxy (observe)"]
    assert "--observe" not in proxy["Sulci: proxy (serve)"]
    assert "--observe-path" not in proxy["Sulci: proxy (serve)"]


def test_launch_configurations_point_at_the_proxy_and_its_task():
    labels = {t["label"] for t in _tasks()}
    port = _flag(dict(_module_tasks("sulci.proxy"))["Sulci: proxy (observe)"], "--port")
    configs = _load(LAUNCH)["configurations"]
    assert configs
    for c in configs:
        assert c["preLaunchTask"] == "Sulci: proxy (observe)", c["name"]
        assert c["preLaunchTask"] in labels
        assert c["env"]["OPENAI_BASE_URL"] == f"http://127.0.0.1:{port}/v1", c["name"]
        assert c["env"]["ANTHROPIC_BASE_URL"] == f"http://127.0.0.1:{port}", c["name"]


def test_background_patterns_are_lines_uvicorn_prints():
    pytest.importorskip("uvicorn")
    import uvicorn.config
    import uvicorn.server
    source = Path(uvicorn.server.__file__).read_text(encoding="utf-8") + Path(
        uvicorn.config.__file__).read_text(encoding="utf-8")
    for label, _ in _module_tasks("sulci.proxy"):
        bg = next(t for t in _tasks() if t["label"] == label)["problemMatcher"]["background"]
        assert bg["beginsPattern"] in source, label
        assert bg["endsPattern"] in source, label


# oss-0091: the keys VS Code's task parser reads (src/vs/workbench/contrib/tasks/common/problemMatcher.ts). It
# ignores any other key without a word. oss-0089 shipped "activeBegins", which VS Code never read: the task became
# active only when "Started server process" appeared, after the embedder had loaded, and the debugger gave up after
# 5 s with "has not exited and doesn't have a 'problemMatcher' defined" (the owner's walk, 2026-12-13).
_BACKGROUND_KEYS = {"activeOnStart", "beginsPattern", "endsPattern"}
_MATCHER_KEYS = {"owner", "source", "severity", "fileLocation", "pattern", "background", "watching", "applyTo",
                 "base", "label"}


def test_background_matchers_use_the_keys_vscode_reads():
    for label, _ in _module_tasks("sulci.proxy"):
        t = next(t for t in _tasks() if t["label"] == label)
        assert t["isBackground"] is True, label
        matcher = t["problemMatcher"]
        assert set(matcher) <= _MATCHER_KEYS, (label, set(matcher) - _MATCHER_KEYS)
        bg = matcher["background"]
        assert set(bg) == _BACKGROUND_KEYS, (label, set(bg) ^ _BACKGROUND_KEYS)
        # Active from the first moment, so the debugger tracks the task at once and waits for the end pattern
        # however long the embedder takes to load.
        assert bg["activeOnStart"] is True, label


# ── what the editor needs, and where the keys go ────────────────────────────────────────────────────────────────

def test_vscode_is_offered_the_extensions_the_files_need():
    wanted = set(_load(EXTENSIONS)["recommendations"])
    # ${command:python.interpreterPath} comes from the Python extension; the "debugpy" launch type from the
    # Python Debugger, which the Python extension installs.
    assert any("${command:python.interpreterPath}" == t["command"] for t in _tasks())
    assert "ms-python.python" in wanted
    if any(c["type"] == "debugpy" for c in _load(LAUNCH)["configurations"]):
        assert "ms-python.debugpy" in wanted
    guide = GUIDE.read_text(encoding="utf-8")
    assert "`ms-python.python`" in guide and "extensions.json" in guide


def test_keys_stay_out_of_the_launch_configurations():
    for c in _load(LAUNCH)["configurations"]:
        assert set(c["env"]) == {"OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"}, c["name"]
        assert not re.search(r"sk-|API_KEY", json.dumps(c)), c["name"]
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert "Put your provider key in a `.env` file at the project root" in guide
    assert "add `.env` to your `.gitignore`" in guide


# ── the real parsers accept every invocation ──────────────────────────────────────────────────────────────────────

def _exact(parser):
    """argparse accepts an unambiguous prefix (`--db` for `--db-path`), so a flag renamed to something its old name
    abbreviates would still parse. The examples spell every flag in full; hold them to it."""
    parser.allow_abbrev = False
    return parser


def test_proxy_parser_accepts_every_task():
    pytest.importorskip("fastapi")
    from sulci.proxy.__main__ import _parser
    for label, args in _module_tasks("sulci.proxy"):
        ns = _exact(_parser()).parse_args(_subst(args))
        assert ns.host == "127.0.0.1", label
        assert ns.db_path == f"{WS}/.sulci/db", label
        if ns.observe:
            assert ns.observe_path == f"{WS}/.sulci/observe.db", label


def test_mcp_parser_accepts_every_entry():
    pytest.importorskip("mcp")
    from sulci.integrations.mcp_server import _build_arg_parser
    for name, entry in _mcp_entries():
        ns = _exact(_build_arg_parser()).parse_args(_subst(entry["args"]))
        assert ns.backend == "sqlite", name
        assert ns.transport == "stdio", name


# ── the observe tasks run, on a real observe file ────────────────────────────────────────────────────────────────

def _observed_file(tmp_path, fake_embedder) -> Path:
    obs = tmp_path / ".sulci" / "observe.db"
    cache = Cache(backend="sqlite", db_path=str(tmp_path / ".sulci" / "db"), embedding_model=fake_embedder,
                  telemetry=False, threshold=0.85, observe=True, observe_path=str(obs))

    def llm(q):
        return sulci.with_usage("ANSWER: " + q, {"input_tokens": 100, "output_tokens": 40})

    for q in ("how do I reset my password", "how do i reset my password please", "what is the refund policy"):
        cache.cached_call(q, llm)
    assert obs.is_file()
    return obs


def test_every_observe_task_runs(tmp_path, fake_embedder, monkeypatch, capsys):
    _observed_file(tmp_path, fake_embedder)
    monkeypatch.setattr("sys.stdin", io.StringIO("q\n"))  # `rate` is interactive: quit at the first pair
    tasks = _module_tasks("sulci.observe")
    assert {args[0] for _, args in tasks} == {"status", "rate", "report", "summary", "forget"}
    # forget last: it deletes the text the others read.
    for label, args in sorted(tasks, key=lambda t: t[1][0] == "forget"):
        rc = observe.main(_subst(args, str(tmp_path)))
        assert rc in (0, None), label
    summary = tmp_path / ".sulci" / "observe-summary.json"
    assert summary.is_file()
    json.loads(summary.read_text(encoding="utf-8"))


# ── the install line ─────────────────────────────────────────────────────────────────────────────────────────────

def test_install_lines_name_the_sqlite_extra():
    guide = GUIDE.read_text(encoding="utf-8")
    assert 'pip install "sulci[sqlite,proxy]"' in guide
    for f in ("sulci/proxy/app.py", "sulci/proxy/__init__.py", "sulci/integrations/mcp_server.py",
              "examples/editors/README.md"):
        text = (ROOT / f).read_text(encoding="utf-8")
        # The bare extras cannot start with the default backend (no local embedder). An ImportError message
        # that names the missing package for its own import is fine; the docstring install line is not.
        bare = [ln for ln in text.splitlines()
                if re.search(r'^\s*pip install "sulci\[(proxy|mcp)\]"', ln)]
        assert not bare, (f, bare)


# ── oss-0093: the MCP path, and the editors the guide names (the 2026-12-14 walks) ─────────────────────────────────

def _guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def test_the_guide_fills_in_every_placeholder_it_ships():
    guide = _guide()
    line = next(ln for ln in guide.splitlines() if ln.startswith("sed -i.bak"))
    assert f's|{PLACEHOLDER}|$PWD|g' in line
    shipped = [f for f in EDITORS.rglob("*.json") if PLACEHOLDER in f.read_text(encoding="utf-8")]
    assert {f.name for f in shipped} == {"mcp.json", "mcp-portable.json"}
    # each place the guide tells you to copy them, the sed line edits
    for dest in (".vscode/mcp.json", ".mcp.json", ".cursor/mcp.json"):
        assert f" {dest}" in line, dest
        assert f"`{dest}`" in guide, dest


def test_each_walked_editor_has_its_mcp_file():
    flat = " ".join(_guide().split())
    for row in ("| VS Code (Copilot Chat) | `.vscode/mcp.json` |",
                "| Devin Desktop | `.mcp.json` |",
                "| Grok Build | `.cursor/mcp.json` |"):
        assert row in flat, row
    assert "Claude Code (in a terminal, or inside JetBrains Air) | `.mcp.json` |" in flat


def test_the_guide_names_only_walked_editors():
    guide = " ".join(_guide().split())
    # dropped by the owner 2026-12-14: not walked, and out of support from 2027-01-08
    assert "AI Assistant" not in guide
    # renamed editors appear only with their current name
    for old, new in (("Cursor", "Grok Build"), ("Windsurf", "Devin Desktop")):
        for m in re.finditer(old, guide):
            before = guide[max(0, m.start() - 40):m.start()]
            assert f"{new} (formerly " in before, (old, before)
    assert "## Walked with" in guide


def test_the_jetbrains_recipe_starts_the_proxy_first():
    flat = " ".join(_guide().split())
    assert "**Run *Sulci proxy (observe)* first**" in flat
    # PyCharm waits for a before-launch configuration to finish; the proxy never does (the 2026-12-14 walk)
    assert "**Don't** add the proxy under your app's **Before launch → Run Another Configuration.**" in flat
    assert flat.count("Run Another Configuration") == 1


def test_the_guide_keeps_personal_files_out_of_git():
    guide = _guide()
    block = guide.split("Add these to your `.gitignore`:", 1)[1].split("```")[1]
    assert {ln.strip() for ln in block.splitlines() if ln.strip()} == {".env", ".sulci/", ".claude/settings.local.json"}


# ── oss-0100: the Sulci Cache extension leads (the 2026-12-16 walks) ──────────────────────────────────────────────────

EXTENSION_ID = "sulci-labs.sulci-cache"
RELEASE = "https://github.com/sulci-io/sulci-devtools/releases/download/vscode-v0.1.0/"


def test_the_guide_leads_with_the_extension():
    guide = _guide()
    ext = guide.index("## The Sulci Cache extension")
    assert ext < guide.index("## Without the extension: the VS Code run recipe")
    assert ext < guide.index("## Without the extension: Grok Build (formerly Cursor) and Devin Desktop (formerly ")
    # the intro points at it before anything else
    assert guide.index("](#the-sulci-cache-extension)") < guide.index("## What you need")
    # the old heading said no extension was needed; it is gone
    assert "no Sulci extension needed" not in guide


def test_the_extension_is_installed_as_walked():
    flat = " ".join(_guide().split())
    # VS Code: by ID, because a search for the name did not list it (W1)
    assert f"`@id:{EXTENSION_ID}`" in flat
    assert "**Trust Publisher & Install**" in flat
    # Grok Build and Devin Desktop: the release's .vsix, checked against its sha256 (W2, W3)
    for name in ("sulci-cache.vsix", "sulci-cache.vsix.sha256"):
        assert f"curl -LO {RELEASE}{name}" in _guide()
    assert "shasum -a 256 -c sulci-cache.vsix.sha256" in flat
    assert "**Extensions: Install from VSIX…**" in flat
    # the extension needs a trusted folder; Devin Desktop asks on install (W3)
    assert "**Trust Workspace & Install**" in flat


def test_the_extension_steps_say_which_python_wins():
    flat = " ".join(_guide().split())
    # W1: the setting won over the selected interpreter
    assert "The `sulciCache.pythonPath` setting, if you set it, comes first" in flat
    for step in ("**Set up this project.**", "**Start (observe).**", "**Summary**", "**Stop** (■)"):
        assert step in flat, step


def test_the_walked_table_covers_each_extension_install():
    flat = " ".join(_guide().split())
    assert "### The extension" in flat and "### The recipes and the MCP server" in flat
    for row in (f"| VS Code | the Marketplace (`@id:{EXTENSION_ID}`) | trust the publisher |",
                "| Grok Build (formerly Cursor) | `sulci-cache.vsix` | nothing | 3.34.23 |",
                "| Devin Desktop (formerly Windsurf) | `sulci-cache.vsix` | trust the folder | 3.17.19 |"):
        assert row in flat, row


def test_the_guide_names_identifier_guard():
    # W2: an answer mentioning "(2FA)" was not stored; the Calls row said identifier_guard
    flat = " ".join(_guide().split())
    assert "(`identifier_guard`)" in flat
    assert "`2FA`" in flat
    # oss-0101: 2FA is a term from the next release; digit-only siblings stay codes
    assert "an answer that leaves the number out isn't stored" in flat.lower()   # oss-0110
    assert "Up to sulci 1.14.0" in flat and "`IPv4` answer never answers an `IPv6` question" in flat
