# How-to demos: the code

The code behind the Sulci Cache how-to videos, one folder per video. Each folder's README says how to run it, with or
without a model API key, and what you should see.

## Ways in

| # | How-to | Code | Video | Article |
|---|---|---|---|---|
| 1 | Measure a semantic cache on your own AI app, inside VS Code | [`../editors/`](../editors/) (the Sulci Cache extension) | [YouTube](https://youtu.be/fMPjuUdHRJE) | [Dev.to](https://dev.to/sulci_cache/measure-a-semantic-cache-on-your-own-ai-app-inside-vs-code-1ge0) |
| 2 | Sulci Cache with LangChain and LangGraph: one line | [`langchain-langgraph/`](langchain-langgraph/) | [YouTube](https://youtu.be/JEBUEf7-NsE) | [Dev.to](https://dev.to/sulci_cache/cache-every-langchain-and-langgraph-model-call-with-one-line-8c3) |

`tests/test_howto_examples.py` runs each demo with its stand-in model, so the code here keeps doing what the video shows.
