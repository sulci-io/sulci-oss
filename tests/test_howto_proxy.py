# SPDX-License-Identifier: Apache-2.0
# Copyright 2027 Sulci Labs Inc.
"""
tests/test_howto_proxy.py — examples/how-to/proxy/ keeps doing what the video shows (oss-0118).

The Ways in episode 3 video shows ``app.py`` (an OpenAI SDK app that never imports Sulci Cache) run through a real
``sulci-proxy`` by setting ``OPENAI_BASE_URL``, with ``calls.py`` printing the proxy's feed. This suite runs exactly
that, as a user would: the real proxy in its own process (``python -m sulci.proxy``) with the real MiniLM embedder, the
demo's ``app.py`` and ``calls.py`` unchanged in their own processes, and a stand-in OpenAI server in place of the model
(``--openai-upstream``), so no key is needed.

What is checked:
* the feed, as ``calls.py --once`` prints it: answer stored; the reworded question answered from the cache, at a
  similarity at or above the proxy's default threshold; the third message of a conversation not cached
  (``not_first_turn``);
* the app's own output: the reworded question gets the stored answer word for word;
* the stand-in model is called twice, not three times, and the second call carries the whole conversation;
* one more question, sent as the video's ``curl`` does, comes back with ``x-sulci-cache: hit`` and
  ``x-sulci-similarity``, and the feed gains a fourth line.

Similarities are checked against the threshold, not pinned: they are the embedder's, not this suite's.

The proxy runs on the CPU here, as the LangChain how-to test's demos do (tests/test_howto_examples.py explains why: on
the macOS CI runners torch reports MPS available and MiniLM on that MPS scores pairs lower than on a CPU or an
M-series laptop). The proxy's process starts with ``torch.backends.mps.is_available`` returning False.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
pytest.importorskip("openai", reason="the demo app uses the OpenAI SDK")

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "examples" / "how-to" / "proxy"
THRESHOLD = 0.85   # the proxy's default; the demo doesn't change it

ANSWERS = ["Use the Forgot password link on the sign-in page.",
           "Check your spam folder, then ask for a new reset link."]

# Starts sulci-proxy on the CPU (see the module docstring). functools.wraps keeps __wrapped__, which transformers reads.
_PROXY_ON_CPU = ("import sys, runpy, functools, torch; m = torch.backends.mps; "
                 "m.is_available = functools.wraps(m.is_available)(lambda: False); "
                 "sys.argv = ['sulci-proxy'] + sys.argv[1:]; runpy.run_module('sulci.proxy', run_name='__main__')")


class _Model:
    """A stand-in OpenAI chat completions endpoint: answers in order, records what it was sent."""

    def __init__(self):
        self.requests: list = []
        model = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                model.requests.append({"path": self.path, "body": body})
                text = ANSWERS[min(len(model.requests), len(ANSWERS)) - 1]
                out = json.dumps({"id": "chatcmpl-stand-in", "object": "chat.completion", "created": 0,
                                  "model": body.get("model", "gpt-4o-mini"),
                                  "choices": [{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": text}}],
                                  "usage": {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    model = _Model()
    port = _free_port()
    proxy_url = f"http://127.0.0.1:{port}"
    work = tmp_path_factory.mktemp("howto-proxy")
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY")}
    log = open(work / "proxy.log", "w+")
    proxy = subprocess.Popen([sys.executable, "-c", _PROXY_ON_CPU, "--port", str(port),
                              "--db-path", str(work / ".sulci_proxy_db"), "--openai-upstream", model.url],
                             cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 600   # the first start may download MiniLM
        while True:
            if proxy.poll() is not None:
                log.seek(0)
                pytest.fail(f"sulci-proxy exited {proxy.returncode}:\n{log.read()}")
            try:
                urllib.request.urlopen(f"{proxy_url}/healthz", timeout=2)
                break
            except OSError:
                if time.time() > deadline:
                    log.seek(0)
                    pytest.fail(f"sulci-proxy did not answer /healthz:\n{log.read()}")
                time.sleep(0.5)

        app_env = dict(env, OPENAI_BASE_URL=f"{proxy_url}/v1", OPENAI_API_KEY="sk-stand-in-not-a-key")
        app = subprocess.run([sys.executable, str(DEMO / "app.py")], cwd=DEMO, env=app_env, capture_output=True,
                             text=True, timeout=300)
        feed = subprocess.run([sys.executable, str(DEMO / "calls.py"), "--once"], cwd=DEMO,
                              env=dict(env, SULCI_PROXY=proxy_url), capture_output=True, text=True, timeout=60)
        yield {"model": model, "proxy_url": proxy_url, "app": app, "feed": feed, "env": env, "log": log}
    finally:
        proxy.terminate()
        try:
            proxy.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proxy.kill()
        model.server.shutdown()
        log.close()


def _why(d) -> str:
    d["log"].seek(0)
    return (f"\n--- app.py stdout ---\n{d['app'].stdout}\n--- app.py stderr ---\n{d['app'].stderr}"
            f"\n--- calls.py --once ---\n{d['feed'].stdout}{d['feed'].stderr}\n--- proxy log ---\n{d['log'].read()}")


def _labels(text: str) -> list:
    return [line.strip() for line in text.splitlines() if line.strip().startswith(("[model]", "[cache]"))]


def test_the_app_and_the_feed_exit_cleanly(demo):
    assert demo["app"].returncode == 0, _why(demo)
    assert demo["feed"].returncode == 0, _why(demo)


def test_the_feed_shows_stored_then_cache_then_not_cached(demo):
    labels = _labels(demo["feed"].stdout)
    assert len(labels) == 3, _why(demo)
    assert labels[0] == "[model] answer stored", _why(demo)
    assert labels[1].startswith("[cache] similarity "), _why(demo)
    assert float(labels[1].rsplit(" ", 1)[1]) >= THRESHOLD, _why(demo)
    assert labels[2] == "[model] not cached: not_first_turn", _why(demo)


def test_the_reworded_question_gets_the_stored_answer(demo):
    out = demo["app"].stdout
    assert out.count(ANSWERS[0]) == 2, _why(demo)   # asked, then reworded: the same answer both times
    assert ANSWERS[1] in out, _why(demo)            # the follow-up got the model's own answer


def test_the_model_is_called_twice_and_sees_the_whole_conversation(demo):
    reqs = demo["model"].requests
    assert len(reqs) == 2, _why(demo)
    assert [m["role"] for m in reqs[1]["body"]["messages"]] == ["user", "assistant", "user"], _why(demo)


def test_a_response_carries_the_cache_headers(demo):
    body = json.dumps({"model": "gpt-4o-mini",
                       "messages": [{"role": "user", "content": "How can I reset my password?"}]}).encode()
    req = urllib.request.Request(f"{demo['proxy_url']}/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer sk-stand-in-not-a-key"})
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.headers["x-sulci-cache"] == "hit", _why(demo)
        assert float(r.headers["x-sulci-similarity"]) >= THRESHOLD, _why(demo)
        assert json.load(r)["choices"][0]["message"]["content"] == ANSWERS[0]
    feed = subprocess.run([sys.executable, str(DEMO / "calls.py"), "--once"], cwd=DEMO,
                          env=dict(demo["env"], SULCI_PROXY=demo["proxy_url"]), capture_output=True, text=True,
                          timeout=60)
    labels = _labels(feed.stdout)
    assert len(labels) == 4 and labels[3].startswith("[cache] similarity "), feed.stdout + feed.stderr
    assert len(demo["model"].requests) == 2   # still two: the hit never reached the model
