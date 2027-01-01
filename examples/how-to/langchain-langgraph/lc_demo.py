# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""Sulci Cache with LangChain and LangGraph: a small demo for the how-to.

    pip install "sulci[sqlite,langchain]" langchain-openai langgraph
    read -rs OPENAI_API_KEY && export OPENAI_API_KEY     # optional; paste the key, nothing is echoed
    python lc_demo.py

Run one part at a time: python lc_demo.py chain | graph | followup | tools
Each model call prints one label: [model] when the model answered, [cache] when Sulci Cache did.
Without OPENAI_API_KEY it uses a stand-in model, so you can try it without a key (the tools part needs a real model).
The cache is kept in ./.sulci_lc*; delete those folders to start again.

This is the demo from the how-to video "Sulci Cache with LangChain and LangGraph": see README.md in this folder.
"""
import logging, os, sys
os.environ.setdefault("TQDM_DISABLE", "1")                 # no "Loading weights" bars on screen
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from typing import TypedDict

from langchain_core.globals import set_llm_cache
from sulci.integrations.langchain import SulciCache

# ── The one line: every LangChain model call now goes through Sulci Cache ──────────────
# threshold 0.95: stricter than the 0.85 default, because this graph's two nodes ask
# different questions about the same topic, and at 0.85 those can look alike.
set_llm_cache(SulciCache(backend="sqlite", db_path="./.sulci_lc", threshold=0.95))

# ── Labels: read Sulci Cache's own log lines and print them short ──────────────────────
class Labels(logging.Handler):
    def emit(self, r):
        m = r.getMessage()
        if m.startswith("sulci HIT"):
            print(f"   [cache] similarity {r.args[0]:.2f}")
        elif m.startswith("sulci SET"):
            print("   [model] answer stored")
        elif m.startswith("sulci lookup: not cached"):
            print(f"   [model] not cached: {r.args[0]}")
        elif r.levelno >= logging.WARNING:                     # a lookup or store that failed: say so
            print(f"   [sulci] {m}" + (f": {r.exc_info[1]!r}" if r.exc_info else ""))
log = logging.getLogger("sulci.integrations.langchain")
log.setLevel(logging.DEBUG); log.addHandler(Labels()); log.propagate = False

if os.environ.get("OPENAI_API_KEY"):
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini")
else:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    llm = FakeListChatModel(responses=["(stand-in answer)"] * 50)
    print("(no OPENAI_API_KEY: using a stand-in model)")

def ask(q):
    print(f"\n> {q}")
    print("  ", llm.invoke(q).content[:90])

part = sys.argv[1] if len(sys.argv) > 1 else "all"

if part in ("chain", "all"):
    print("\n=== 1. One question, two wordings ===")
    ask("What is semantic caching?")
    ask("Can you explain what semantic caching is?")

if part in ("graph", "all"):
    print("\n=== 2. A LangGraph graph: two nodes, two runs ===")
    from langgraph.graph import StateGraph, START, END
    class State(TypedDict):
        topic: str
        benefits: str
        uses: str
    def benefits(s):
        print("  node: benefits"); return {"benefits": llm.invoke(f"What are the main benefits of {s['topic']}?").content}
    def uses(s):
        print("  node: uses");     return {"uses": llm.invoke(f"List three use cases for {s['topic']}.").content}
    g = StateGraph(State)
    g.add_node("benefits", benefits); g.add_node("uses", uses)
    g.add_edge(START, "benefits"); g.add_edge("benefits", "uses"); g.add_edge("uses", END)
    graph = g.compile()
    for topic in ["semantic caching for LLM apps", "semantic caching for LLM applications"]:
        print(f"\n> run the graph on: {topic}")
        graph.invoke({"topic": topic})

if part in ("tools", "all") and os.environ.get("OPENAI_API_KEY"):
    print("\n=== 4. A model with a tool attached ===")
    from langchain_core.tools import tool
    @tool
    def order_status(order_id: str) -> str:
        """Look up an order's status."""
        return "shipped"
    print("\n> What is semantic caching?   (model with a tool attached)")
    print("  ", str(llm.bind_tools([order_status]).invoke("What is semantic caching?").content)[:90])
elif part == "tools":
    print("\n(the tools part needs a real model: set OPENAI_API_KEY)")

if part in ("followup", "all"):
    print("\n=== 3. A follow-up inside a conversation ===")
    from langchain_core.messages import HumanMessage, AIMessage
    convo = [HumanMessage("What is semantic caching?"),
             AIMessage("It reuses stored answers for questions with the same meaning."),
             HumanMessage("How do I turn it on?")]
    print("\n> How do I turn it on?   (third message of a conversation)")
    print("  ", llm.invoke(convo).content[:90])
