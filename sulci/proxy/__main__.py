# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""Console-script entry point for ``sulci-proxy``."""
from __future__ import annotations

import argparse
import os
from typing import Optional


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sulci-proxy",
        description=(
            "OpenAI/Anthropic-compatible caching proxy. Point OPENAI_BASE_URL "
            "or ANTHROPIC_BASE_URL at it and every call is cached."
        ),
    )
    p.add_argument("--host", default=os.environ.get("SULCI_PROXY_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SULCI_PROXY_PORT", "8787")))
    p.add_argument("--backend", default=os.environ.get("SULCI_BACKEND", "sqlite"))
    p.add_argument("--db-path", default=os.environ.get("SULCI_DB_PATH", "./sulci_db"))
    # 0.10.1: no default here — unset is 0.85 on a local backend and the tenant's setting on backend="sulci".
    p.add_argument("--threshold", type=float, default=None)
    # 0.10.2: no default here either — unset is 4 on a local backend (as before) and, on backend="sulci", the
    # tenant's Context window setting: a default of 4 would be sent with every managed lookup and override it.
    p.add_argument("--context-window", type=int, default=None)
    p.add_argument("--ttl-seconds", type=int, default=None)
    p.add_argument("--openai-upstream", default=None)
    p.add_argument("--anthropic-upstream", default=None)
    # oss-0095: an OpenAI SDK base_url, for any OpenAI-compatible provider (Gemini's included). Not with --openai-upstream.
    p.add_argument("--openai-base-url", default=None,
                   help="Forward misses to <URL>/chat/completions, as an OpenAI SDK's base_url does "
                        "(e.g. Gemini's https://generativelanguage.googleapis.com/v1beta/openai/). Not with --openai-upstream.")
    # 1.5.0 (oss-0070): observe mode. Every call goes upstream and gets the upstream answer; what the cache would
    # have served is recorded locally (python -m sulci.observe). Refused with --backend sulci.
    p.add_argument("--observe", action="store_true",
                   help="Serve nothing from the cache; record what it would have served (docs/observe.md).")
    p.add_argument("--observe-path", default=os.environ.get("SULCI_OBSERVE_PATH") or None,
                   help="The observe file (default ./sulci_observe.db). Only with --observe.")
    # 1.13.0 (oss-0092): GET /calls keeps the last N calls' labels in memory, no text; 0 turns it off.
    p.add_argument("--calls", type=int, default=int(os.environ.get("SULCI_PROXY_CALLS", "200")),
                   help="How many recent calls GET /calls keeps (labels only, no text; 0 = off). Default 200.")
    # oss-0096: the polled routes (/calls, /stats, /healthz) are left out of the access log unless they fail.
    p.add_argument("--log-polls", action="store_true",
                   default=os.environ.get("SULCI_PROXY_LOG_POLLS", "") not in ("", "0", "false", "no"),
                   help="Also log successful GET /calls, /stats and /healthz (left out by default: they are polled).")
    p.add_argument(
        "--share-across-models",
        action="store_true",
        help="Serve a response cached for one model to another. Cheaper, "
             "occasionally wrong.",
    )
    return p


def main(argv: Optional[list] = None) -> None:
    args = _parser().parse_args(argv)
    import uvicorn
    from sulci.proxy.app import build_app

    kwargs: dict = {
        "backend": args.backend,
        "db_path": args.db_path,
        "threshold": args.threshold,
        "context_window": (args.context_window if args.context_window is not None
                           else (None if args.backend == "sulci" else 4)),
    }
    if args.ttl_seconds is not None:
        kwargs["ttl_seconds"] = args.ttl_seconds
    if args.observe:
        kwargs["observe"] = True
        if args.observe_path:
            kwargs["observe_path"] = args.observe_path
    elif args.observe_path:
        raise SystemExit("sulci-proxy: --observe-path is used only with --observe")

    try:
        app = build_app(
            openai_upstream=args.openai_upstream,
            openai_base_url=args.openai_base_url,
            anthropic_upstream=args.anthropic_upstream,
            share_across_models=args.share_across_models,
            calls=args.calls,
            **kwargs,
        )
    except ValueError as exc:
        if str(exc).startswith("sulci-proxy:"):
            raise SystemExit(str(exc)) from None
        raise
    # oss-0096: uvicorn's logging, with the successful polls of /calls, /stats and /healthz left out.
    extra: dict = {}
    if not args.log_polls:
        from sulci.proxy.access_log import log_config
        quiet = log_config()
        if quiet is not None:
            extra["log_config"] = quiet
    uvicorn.run(app, host=args.host, port=args.port, **extra)


if __name__ == "__main__":
    main()
