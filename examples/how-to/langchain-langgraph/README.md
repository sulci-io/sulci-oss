# Sulci Cache with LangChain and LangGraph

The demo from the how-to video **"Sulci Cache with LangChain and LangGraph: one line"** (Ways in, episode 2).

- Video: https://youtu.be/lyEyVkjBxxM
- Article: https://dev.to/sulci_cache/cache-every-langchain-and-langgraph-model-call-with-one-line-8c3

One line sets LangChain's cache to Sulci Cache. From then on every LangChain model call goes through it, including the
calls made inside LangGraph nodes. The graph's code doesn't change.

```python
from langchain_core.globals import set_llm_cache
from sulci.integrations.langchain import SulciCache

set_llm_cache(SulciCache(backend="sqlite", db_path="./.sulci_lc", threshold=0.95))
```

## Run it

```bash
pip install "sulci[sqlite,langchain]" langchain-openai langgraph
cd examples/how-to/langchain-langgraph
python lc_demo.py                 # all parts; or: chain | graph | followup | tools
```

With `OPENAI_API_KEY` set it calls `gpt-4o-mini`. Without it, a stand-in model answers, so you can try every part except
`tools` with no key. To set the key without it showing on screen or in your shell history:

```bash
read -rs OPENAI_API_KEY && export OPENAI_API_KEY
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`). The cache is kept in `./.sulci_lc*`: delete those
folders to start again, or a second run answers the first question from the cache too.

## What each part shows

Every model call prints one label, read from Sulci Cache's own log lines: `[model] answer stored`, `[cache] similarity
0.97`, or `[model] not cached: <reason>`.

| Part | What happens |
|---|---|
| `chain` | "What is semantic caching?" goes to the model and the answer is stored. "Can you explain what semantic caching is?" is answered from the cache. |
| `graph` | A LangGraph graph with two nodes, `benefits` and `uses`, runs on "semantic caching for LLM apps": both nodes go to the model. It runs again on "…for LLM applications": both nodes are answered from the cache. |
| `followup` | "How do I turn it on?" as the third message of a conversation: not cached (`not_first_turn`). |
| `tools` | The same question to a model with a tool attached: not cached (`tools`). Needs a real model. |

The similarities you see are from your run, not a benchmark.

## Why the threshold is 0.95

The threshold is how alike two questions must be to share an answer; the default is 0.85. This graph's two nodes ask
different questions about the same topic ("What are the main benefits of {topic}?" and "List three use cases for
{topic}."), and at 0.85 those can look alike, so one node could be served the other's answer. Measure on your own
traffic before you pick a threshold.

## What always goes to the model

This LangChain path is **stateless**: LangChain hands the cache one prompt and the model's settings, never the
conversation. So only a conversation's first question is cached, and a follow-up always goes to the model. Nobody is
served another conversation's answer. A model with tools attached, a call that searches the web, and an answer that was
cut off are never cached either.
