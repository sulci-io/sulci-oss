# Sulci Cache with Sulci Proxy

The demo from the how-to video **"Sulci Cache with Sulci Proxy: no code change"** (Ways in, episode 3).

- Video: https://youtu.be/fIA-SX26sVg
- Article: https://dev.to/sulci_cache/cache-openai-calls-without-changing-your-code-sulci-proxy-3nem

`app.py` is a small support app that uses the OpenAI Python SDK and never imports Sulci Cache. Start Sulci Proxy on
your machine, set one environment variable, `OPENAI_BASE_URL`, and the same app's calls are checked against the cache.
The app's code doesn't change.

## Run it

Three terminals, all in this folder (Python 3.10 or newer):

```bash
# terminal 1: install and start the proxy
pip install "sulci[sqlite,proxy]" openai
sulci-proxy --port 8787 --db-path ./.sulci_proxy_db
```

Wait for `Uvicorn running on http://127.0.0.1:8787`. The first start downloads the embedding model
(`all-MiniLM-L6-v2`).

```bash
# terminal 2: the proxy's feed of calls
python calls.py
```

```bash
# terminal 3: the app, first straight to OpenAI, then through the proxy
read -rs OPENAI_API_KEY && export OPENAI_API_KEY      # the key doesn't show on screen or in your shell history
python app.py
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 python app.py
```

The app needs an OpenAI key: it calls `gpt-4o-mini`. The cache is kept in `./.sulci_proxy_db`: stop the proxy and
delete that folder to start again.

## What you should see

Terminal 2 prints one label per call that went through the proxy (the first run, straight to OpenAI, sends nothing
through it):

```
  [model] answer stored
  [cache] similarity 0.97
  [model] not cached: not_first_turn
```

| Call | What happens |
|---|---|
| "How do I reset my password?" | Goes to the model; the answer is stored. |
| "What's the way to reset my password?" | Reworded, and answered from the cache: the app prints the stored answer. |
| "And if I don't get the email?", the third message of a conversation | Goes to the model, not cached (`not_first_turn`). The proxy sees the whole conversation the app sends, and a follow-up is never answered from another conversation. |

Every response also carries headers, for example:

```bash
curl -si http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"How can I reset my password?"}]}' | grep -i x-sulci
```

```
x-sulci-cache: hit
x-sulci-similarity: 0.99…
```

The feed (`GET /calls`) holds labels and numbers only, never a question or an answer. The similarities you see are
from your run, not a benchmark.

## Before you switch it on

1. **Measure first.** `sulci-proxy --observe` serves nothing from the cache and records what it would have served,
   so you can see how often your own users repeat themselves ([`docs/observe.md`](../../../docs/observe.md)).
2. **Keep it on localhost or a trusted network.** A cache hit is served without checking the caller's key; the key
   goes to the model only on a miss. Don't put the proxy on the open internet.
3. **Anthropic's SDK works the same way**, through `ANTHROPIC_BASE_URL`. Streamed answers are the next how-to.

`tests/test_howto_proxy.py` runs this demo against the real proxy and a stand-in model, so the code here keeps doing
what the video shows.
