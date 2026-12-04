# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
tests/test_dependency_caps.py — the caps pyproject.toml puts on other projects' releases (oss-0082).

Each cap answers an upstream break, is written in TWO places (its own extra and `all`) and is lifted in both together.
A cap that drifts out of one place is a broken install that nothing reports, so this file checks both, and checks that
the environment CI installed actually honours the OpenTelemetry cap (the resolver, not just the text).

  * litellm <1.97.0          -- 1.97.0 breaks `Message` forward refs on 3.10 (BerriAI/litellm#36384).
  * opentelemetry-api <1.46.0 -- 1.46.0 breaks FastAPI 0.165's request telemetry: every sulci-proxy request raised
                                 TypeError from `get_logger()` (oss-0082, 2026-12-04).

Reads pyproject.toml as text: tomllib is 3.11+ and this file runs on 3.10.
"""
from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

import pytest

PYPROJECT = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")


# Comments first: those inside `all` mention "sulci[all]", whose bracket would end the list early.
_UNCOMMENTED = "\n".join(line.split("#", 1)[0] for line in PYPROJECT.splitlines())


def _extra(name: str) -> str:
    """The text of one `[project.optional-dependencies]` entry, `name = [ ... ]`."""
    m = re.search(rf"^{re.escape(name)}\s*=\s*\[(.*?)\]", _UNCOMMENTED, re.M | re.S)
    assert m, f"extra {name!r} not found in pyproject.toml"
    return m.group(1)


@pytest.mark.parametrize("extra", ["proxy", "all"])
def test_opentelemetry_is_capped_below_1_46_in_proxy_and_all(extra):
    assert re.search(r'"opentelemetry-api<1\.46\.0[;"]', _extra(extra)), \
        f"the {extra!r} extra lost opentelemetry-api<1.46.0 (oss-0082): lift it in proxy and all together"


@pytest.mark.parametrize("extra", ["litellm", "all"])
def test_litellm_is_capped_below_1_97_in_litellm_and_all(extra):
    assert "litellm>=1.90.0,<1.97.0" in _extra(extra), \
        f"the {extra!r} extra lost litellm<1.97.0: lift it in litellm and all together"


def test_the_installed_opentelemetry_honours_the_cap():
    """Where FastAPI is installed (CI installs `.[proxy]` on 3.10+), the resolver must have kept OpenTelemetry below
    1.46.0; otherwise sulci-proxy raises on every request."""
    try:
        metadata.version("fastapi")
    except metadata.PackageNotFoundError:
        pytest.skip("FastAPI not installed (the proxy extra is 3.10+)")
    try:
        otel = metadata.version("opentelemetry-api")
    except metadata.PackageNotFoundError:
        pytest.skip("opentelemetry-api not installed (a FastAPI older than 0.165 does not need it)")
    major_minor = tuple(int(p) for p in re.findall(r"\d+", otel)[:2])
    assert major_minor < (1, 46), f"opentelemetry-api {otel} is installed beside FastAPI: sulci-proxy will raise"
