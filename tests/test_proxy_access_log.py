# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_proxy_access_log.py — the polled routes stay out of sulci-proxy's access log (oss-0096).

An editor panel polls ``GET /calls`` and ``GET /stats`` every second; a health check polls ``GET /healthz``. Their
successful answers are no longer logged, so the proxy's terminal shows its real traffic and its errors. A failed poll is
still logged, every other request is too, and ``--log-polls`` keeps every line.
"""
from __future__ import annotations

import logging
import socket
import threading
import time

import pytest

from sulci import Cache

pytest.importorskip("fastapi", reason='pip install "sulci[proxy]"')
uvicorn = pytest.importorskip("uvicorn", reason='pip install "sulci[proxy]"')
import httpx  # noqa: E402

from sulci.proxy import __main__ as cli  # noqa: E402
from sulci.proxy.access_log import ACCESS_LOGGER, QUIET_PATHS, QuietPolls, log_config, quiet_polls  # noqa: E402
from sulci.proxy.app import build_app  # noqa: E402


def _record(method, path, status):
    return logging.LogRecord(ACCESS_LOGGER, logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                             ("127.0.0.1:50000", method, path, "1.1", status), None)


@pytest.fixture(autouse=True)
def _clean_access_logger():
    logger = logging.getLogger(ACCESS_LOGGER)
    saved = list(logger.filters)
    for f in saved:
        logger.removeFilter(f)
    yield
    for f in list(logger.filters):
        logger.removeFilter(f)
    for f in saved:
        logger.addFilter(f)


def test_the_quiet_routes_are_the_polled_ones():
    assert QUIET_PATHS == {"/calls", "/stats", "/healthz"}


@pytest.mark.parametrize("method,path,status", [
    ("GET", "/calls", 200), ("GET", "/calls?since=4&limit=200", 200), ("GET", "/stats", 200),
    ("GET", "/healthz", 200), ("HEAD", "/healthz", 200),
])
def test_a_successful_poll_is_not_logged(method, path, status):
    assert QuietPolls().filter(_record(method, path, status)) is False


@pytest.mark.parametrize("method,path,status", [
    ("POST", "/v1/chat/completions", 200),     # real traffic
    ("POST", "/v1/messages", 502),
    ("GET", "/calls", 404),                    # the feed is off (--calls 0): a failed poll says so
    ("GET", "/calls?since=x", 422),
    ("GET", "/stats", 500),
    ("POST", "/calls", 405),
    ("GET", "/calls/extra", 404),              # only the exact paths
    ("GET", "/v1/stats", 200),
    ("GET", "/", 404),
])
def test_everything_else_is_logged(method, path, status):
    assert QuietPolls().filter(_record(method, path, status)) is True


def test_a_record_it_does_not_recognise_is_logged():
    odd = logging.LogRecord(ACCESS_LOGGER, logging.INFO, __file__, 1, "something else %s", ("x",), None)
    assert QuietPolls().filter(odd) is True
    bad_status = _record("GET", "/calls", 200)
    bad_status.args = ("127.0.0.1:1", "GET", "/calls", "1.1", "not-a-number")
    assert QuietPolls().filter(bad_status) is True


def test_attaching_twice_adds_one_filter():
    a, b = quiet_polls(), quiet_polls()
    assert a is b
    assert sum(isinstance(f, QuietPolls) for f in logging.getLogger(ACCESS_LOGGER).filters) == 1


def _run_main(monkeypatch, argv):
    """Run sulci-proxy's main() without serving: the app is a stand-in and uvicorn.run records its arguments."""
    from fastapi import FastAPI
    import sulci.proxy.app as app_module
    monkeypatch.setattr(app_module, "build_app", lambda **kw: FastAPI())
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    cli.main(argv)
    assert len(calls) == 1
    return calls[0]


def test_sulci_proxy_leaves_polls_out_by_default(monkeypatch):
    monkeypatch.delenv("SULCI_PROXY_LOG_POLLS", raising=False)
    kw = _run_main(monkeypatch, ["--port", "8799"])
    assert (kw["host"], kw["port"]) == ("127.0.0.1", 8799)
    cfg = kw["log_config"]
    assert cfg["filters"]["sulci_quiet_polls"]["()"] is QuietPolls
    assert "sulci_quiet_polls" in cfg["loggers"][ACCESS_LOGGER]["filters"]


@pytest.mark.parametrize("argv,env", [(["--log-polls"], None), ([], "1")])
def test_log_polls_keeps_every_line(monkeypatch, argv, env):
    if env is None:
        monkeypatch.delenv("SULCI_PROXY_LOG_POLLS", raising=False)
    else:
        monkeypatch.setenv("SULCI_PROXY_LOG_POLLS", env)
    kw = _run_main(monkeypatch, argv)
    assert "log_config" not in kw            # uvicorn's own logging, unchanged


def test_the_config_is_uvicorns_own_plus_the_filter():
    from uvicorn.config import LOGGING_CONFIG
    cfg = log_config()
    assert cfg["formatters"] == LOGGING_CONFIG["formatters"]
    assert cfg["handlers"] == LOGGING_CONFIG["handlers"]
    assert "filters" not in LOGGING_CONFIG["loggers"][ACCESS_LOGGER]       # uvicorn's dict is not changed


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_real_proxy_logs_its_traffic_and_not_its_polls(tmp_path, fake_embedder):
    def upstream(request):
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "It caches by meaning."},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}})

    cache = Cache(backend="sqlite", db_path=str(tmp_path / "px"), embedding_model=fake_embedder, threshold=0.85,
                  telemetry=False)
    app = build_app(cache, client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=log_config())   # as sulci-proxy runs it
    capture = _Capture()
    logger = logging.getLogger(ACCESS_LOGGER)
    logger.addHandler(capture)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        with httpx.Client(base_url=base) as c:
            for _ in range(3):
                assert c.get("/calls", params={"since": 0}).status_code == 200
                assert c.get("/stats").status_code == 200
                assert c.get("/healthz").status_code == 200
            r = c.post("/v1/chat/completions", headers={"authorization": "Bearer sk-test"},
                       json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "What is caching?"}]})
            assert r.status_code == 200
            assert c.get("/calls", params={"since": "x"}).status_code == 422
            assert c.get("/nope").status_code == 404
        for _ in range(50):          # the access line is written after the response is sent
            if len(capture.lines) >= 3:
                break
            time.sleep(0.05)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        logger.removeHandler(capture)
    joined = "\n".join(capture.lines)
    assert "POST /v1/chat/completions" in joined
    assert "/calls?since=x" in joined and "422" in joined
    assert "GET /nope" in joined
    assert len(capture.lines) == 3, capture.lines     # nine successful polls, none logged
    assert any(isinstance(f, QuietPolls) for f in logger.filters)
