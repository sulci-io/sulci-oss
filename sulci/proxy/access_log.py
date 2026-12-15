# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci/proxy/access_log.py — keep the proxy's polled routes out of its access log (oss-0096).

An editor panel or a dashboard reads ``GET /calls`` and ``GET /stats`` every second or so, and a health check reads
``GET /healthz``. Each read printed one access-log line, so the proxy's terminal filled with polls and its real
traffic and errors scrolled away. ``sulci-proxy`` now drops those lines when the answer is a success (below 400).
Every other request is logged as before, and so is a poll that fails. ``--log-polls`` keeps every line.
"""
from __future__ import annotations

import copy
import logging
from typing import Optional
from urllib.parse import urlsplit

QUIET_PATHS = frozenset({"/calls", "/stats", "/healthz"})
ACCESS_LOGGER = "uvicorn.access"


class QuietPolls(logging.Filter):
    """Drop uvicorn access-log records for successful GETs of ``QUIET_PATHS``; let everything else through."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # uvicorn's access record: (client_addr, method, full_path, http_version, status_code).
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        _, method, full_path, _, status = args
        try:
            path = urlsplit(str(full_path)).path
            code = int(status)
        except (TypeError, ValueError):
            return True
        return not (method in ("GET", "HEAD") and path in QUIET_PATHS and code < 400)


def log_config() -> Optional[dict]:
    """uvicorn's own logging configuration, with ``QuietPolls`` on its access logger; None if uvicorn's is not found.

    Passed as ``uvicorn.run(..., log_config=log_config())``: uvicorn applies it when it starts, so the lines look as
    they always did and only the polls are missing.
    """
    try:
        from uvicorn.config import LOGGING_CONFIG
    except ImportError:
        return None
    config = copy.deepcopy(LOGGING_CONFIG)
    config.setdefault("filters", {})["sulci_quiet_polls"] = {"()": QuietPolls}
    access = config.get("loggers", {}).get(ACCESS_LOGGER)
    if access is None:
        return None
    access["filters"] = list(access.get("filters", [])) + ["sulci_quiet_polls"]
    return config


def quiet_polls(logger_name: str = ACCESS_LOGGER) -> QuietPolls:
    """Attach the filter to uvicorn's access logger, once. Call it after uvicorn has configured logging."""
    logger = logging.getLogger(logger_name)
    for f in logger.filters:
        if isinstance(f, QuietPolls):
            return f
    f = QuietPolls()
    logger.addFilter(f)
    return f
