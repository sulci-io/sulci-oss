# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_howto_examples.py — examples/how-to/ keeps doing what the videos show (oss-0117).

Each how-to video shows a demo's output on screen, and the demo's folder is linked from the video, the article and
sulci.io. If a library change moved a log line or a chat rule, the demo would print something else, or nothing, and no
other test would notice. So each demo runs here as a user runs it: its own process, its own folder, no API key, the
stand-in model it falls back to, and the real MiniLM embedder (the labels show similarities, and the LangGraph part is
only honest if the threshold keeps the two nodes apart).

What is checked is the label the demo prints for each model call, in order:
* chain: the first wording goes to the model and is stored; the reworded question is answered from the cache;
* graph: run 1 goes to the model at both nodes; run 2, on the reworded topic, is answered from the cache at both
  (needs langgraph, Python 3.10+; skipped without it);
* followup: the third message of a conversation is not cached (not_first_turn);
* tools without a key: says it needs a real model, and exits 0.

Similarities are checked against the demo's threshold, not pinned: they are the embedder's, not this suite's.

**The demo runs on the CPU here.** On the macOS CI runners torch reports MPS available, and MiniLM on that MPS gave
"What is semantic caching?" / "Can you explain what semantic caching is?" a similarity of 0.9169, against 0.9730 on the
CPU (Linux) and on an M-series laptop's MPS (PR #261, 2027-01-01; the graph's "benefits" pair also fell below 0.95 there
while "uses" stayed at 0.956). A miss at the demo's 0.95 is then the runner's GPU, not the demo, so each demo process
is started with ``torch.backends.mps.is_available`` returning False, which makes sentence-transformers pick the CPU.
The demo's own code is untouched.

When a part that should be answered from the cache is not, the failure message carries the demo's whole output and a
diagnosis measured in a separate process: MiniLM's similarity for the two wordings on the default device and on the
CPU, and a plain ``Cache.get`` at the demo's threshold on the CPU.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")

ROOT = Path(__file__).resolve().parent.parent
HOWTO = ROOT / "examples" / "how-to"
LC_DEMO = HOWTO / "langchain-langgraph" / "lc_demo.py"
LABEL = re.compile(r"^\s+\[(model|cache)\] (.+)$")


_ENV = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
_OUT: dict = {}   # part -> (stdout, stderr), for the failure message

# Runs a script on the CPU: see the module docstring (the macOS runners' MPS).
# functools.wraps keeps __wrapped__, which transformers reads off torch.backends.mps.is_available.
_ON_CPU = ("import sys, runpy, functools, torch; m = torch.backends.mps; "
           "m.is_available = functools.wraps(m.is_available)(lambda: False); "
           "script = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(script, run_name='__main__')")

_DIAGNOSE = r"""
import sys, torch
from sentence_transformers import SentenceTransformer
a, b, th, db = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
for device in dict.fromkeys([None, "cpu"]):
    m = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    va, vb = m.encode([a, b], normalize_embeddings=True)
    print(f"torch {torch.__version__}, device {m.device}: MiniLM similarity {float((va * vb).sum()):.4f}")
import functools
torch.backends.mps.is_available = functools.wraps(torch.backends.mps.is_available)(lambda: False)
from sulci import Cache
c = Cache(backend="sqlite", db_path=db, threshold=th)
c.set(a, "stored")
print(f"Cache.get at threshold {th} (CPU): {c.get(b)!r}")
"""


def _run(script: Path, part: str, cwd: Path) -> list[str]:
    r = subprocess.run([sys.executable, "-c", _ON_CPU, str(script), part], cwd=cwd, env=_ENV, capture_output=True,
                       text=True, timeout=600)
    _OUT[part] = (r.stdout, r.stderr)
    assert r.returncode == 0, f"{script.name} {part} exited {r.returncode}\n{r.stdout}\n{r.stderr}"
    return r.stdout.splitlines()


def _diagnose(part: str, a: str, b: str, tmp_path: Path) -> str:
    d = subprocess.run([sys.executable, "-c", _DIAGNOSE, a, b, str(_threshold()), str(tmp_path / "diag")],
                       env=_ENV, capture_output=True, text=True, timeout=600)
    out, err = _OUT.get(part, ("", ""))
    return (f"\n--- demo stdout ({part}) ---\n{out}\n--- demo stderr (last 3000 chars) ---\n{err[-3000:]}"
            f"\n--- diagnosis ---\n{d.stdout}{d.stderr[-2000:]}")


def _labels(lines: list[str]) -> list[tuple[str, str]]:
    return [m.groups() for m in map(LABEL.match, lines) if m]


def _threshold() -> float:
    m = re.search(r"set_llm_cache\(SulciCache\(.*threshold=([0-9.]+)\)\)", LC_DEMO.read_text(encoding="utf-8"))
    assert m, "the one line is no longer in lc_demo.py"
    return float(m.group(1))


def _hit(label: tuple[str, str]) -> float:
    kind, text = label
    assert kind == "cache", f"expected an answer from the cache, got [{kind}] {text}"
    return float(text.split()[-1])


def test_every_howto_folder_has_a_readme_and_is_listed():
    folders = sorted(p for p in HOWTO.iterdir() if p.is_dir())
    assert folders, "examples/how-to/ has no demo folders"
    index = (HOWTO / "README.md").read_text(encoding="utf-8")
    for f in folders:
        assert (f / "README.md").is_file(), f"{f.name}/ has no README.md"
        assert f"({f.name}/)" in index, f"{f.name}/ is not listed in examples/how-to/README.md"


def test_no_key_or_figure_in_the_howto_texts():
    for p in HOWTO.rglob("*"):
        if p.suffix not in (".md", ".py"):
            continue
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{8,}", t), f"{p}: looks like a key"
        assert not re.search(r"\d+(\.\d+)?\s*[x×]\s*(faster|cheaper|speed)|\d+\s*% (cheaper|saved|savings)", t), \
            f"{p}: a savings or speed figure"


def test_langchain_chain_part(tmp_path):
    labels = _labels(_run(LC_DEMO, "chain", tmp_path))
    why = lambda: _diagnose("chain", "What is semantic caching?", "Can you explain what semantic caching is?", tmp_path)
    assert len(labels) == 2, f"{labels}{why()}"
    assert labels[0] == ("model", "answer stored"), f"{labels}{why()}"
    assert labels[1][0] == "cache" and _hit(labels[1]) >= _threshold(), f"{labels}{why()}"


@pytest.mark.skipif(importlib.util.find_spec("langgraph") is None, reason="langgraph not installed (Python 3.10+)")
def test_langchain_graph_part(tmp_path):
    labels = _labels(_run(LC_DEMO, "graph", tmp_path))
    why = lambda: _diagnose("graph", "List three use cases for semantic caching for LLM apps.",
                            "List three use cases for semantic caching for LLM applications.", tmp_path)
    assert len(labels) == 4, f"{labels}{why()}"
    assert labels[:2] == [("model", "answer stored")] * 2, f"run 1 should go to the model at both nodes: {labels}{why()}"
    assert all(l[0] == "cache" and _hit(l) >= _threshold() for l in labels[2:]), \
        f"run 2 should be answered from the cache at both nodes: {labels}{why()}"


def test_langchain_followup_part(tmp_path):
    assert _labels(_run(LC_DEMO, "followup", tmp_path)) == [("model", "not cached: not_first_turn")]


def test_langchain_tools_part_without_a_key(tmp_path):
    out = _run(LC_DEMO, "tools", tmp_path)
    assert not _labels(out)
    assert any("needs a real model" in line for line in out)


def test_the_one_line_in_the_readme_is_the_demo_s():
    one = re.search(r"^set_llm_cache\(.*\)$", LC_DEMO.read_text(encoding="utf-8"), re.M).group(0)
    assert one in (LC_DEMO.parent / "README.md").read_text(encoding="utf-8")
