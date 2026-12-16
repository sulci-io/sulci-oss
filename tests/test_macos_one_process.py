# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0099: tests/conftest.py lets `pytest tests/ sulci/tests/` run in one process on macOS.

The settings themselves were measured on a Mac (see tests/_macos_process.py); these tests hold what they do
with them: macOS only, before the libraries load, without overriding a value already set, and the open-file limit
raised only upwards. They run on every OS, with a stand-in for the platform and the resource module.
"""
from __future__ import annotations

import sys
import warnings

import pytest

import _macos_process as root  # tests/ is on sys.path (tests/conftest.py)


class FakeResource:
    RLIMIT_NOFILE = 8
    RLIM_INFINITY = -1

    def __init__(self, soft, hard):
        self.limits = (soft, hard)
        self.set_calls = []

    def getrlimit(self, which):
        assert which == self.RLIMIT_NOFILE
        return self.limits

    def setrlimit(self, which, limits):
        self.set_calls.append(limits)
        self.limits = limits


def apply(platform, environ=None, soft=256, hard=-1, modules=None):
    env = {} if environ is None else environ
    res = FakeResource(soft, hard)
    changed = root.macos_process_settings(env, platform, res, {} if modules is None else modules)
    return env, res, changed


def test_on_macos_the_three_settings_are_set():
    env, _, changed = apply("darwin")
    assert env == {"KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1", "GRPC_ENABLE_FORK_SUPPORT": "0"}
    assert set(changed) >= set(env)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_elsewhere_nothing_changes(platform):
    env, res, changed = apply(platform)
    assert env == {} and changed == {} and res.set_calls == []


def test_a_value_already_set_is_kept():
    env, _, changed = apply("darwin", environ={"OMP_NUM_THREADS": "4", "GRPC_ENABLE_FORK_SUPPORT": "1"})
    assert env["OMP_NUM_THREADS"] == "4" and env["GRPC_ENABLE_FORK_SUPPORT"] == "1"
    assert "OMP_NUM_THREADS" not in changed and env["KMP_DUPLICATE_LIB_OK"] == "TRUE"


def test_the_open_file_limit_is_raised_to_10240_under_an_unlimited_hard_limit():
    _, res, changed = apply("darwin", soft=256, hard=-1)
    assert res.set_calls == [(10240, -1)] and changed["RLIMIT_NOFILE"] == (256, 10240)


def test_the_open_file_limit_stops_at_a_lower_hard_limit():
    _, res, _ = apply("darwin", soft=256, hard=4096)
    assert res.set_calls == [(4096, 4096)]


def test_a_hard_limit_too_low_to_raise_is_reported():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, res, changed = apply("darwin", soft=256, hard=256)
    assert res.set_calls == [] and "RLIMIT_NOFILE" not in changed
    assert any("the open-file limit is 256 (hard limit 256)" in str(x.message) for x in w)


@pytest.mark.parametrize("soft", [10240, 65536, -1])
def test_a_limit_already_high_enough_is_not_lowered(soft):
    _, res, changed = apply("darwin", soft=soft, hard=-1)
    assert res.set_calls == [] and "RLIMIT_NOFILE" not in changed


def test_it_warns_if_a_library_loaded_first():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        apply("darwin", modules={"torch": object()})
    assert any("torch imported before the macOS settings" in str(x.message) for x in w)


@pytest.mark.skipif(sys.platform != "darwin", reason="what this process got: macOS only")
def test_this_macos_process_got_the_settings():
    import os
    import resource
    for key in root.MACOS_ENV:
        assert key in os.environ
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert soft == resource.RLIM_INFINITY or soft >= 4096


def test_conftest_applies_them_at_load_time():
    from pathlib import Path
    text = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")
    assert "MACOS_CHANGED = _macos_process_settings()" in text
    i = text.index("MACOS_CHANGED = _macos_process_settings()")
    assert i < text.index("from _fake_embedder import"), "apply the settings before importing anything else"


def test_there_is_no_conftest_at_the_repository_root():
    from pathlib import Path
    assert not (Path(__file__).resolve().parent.parent / "conftest.py").exists(), \
        "a root conftest.py puts the checkout on sys.path, so tests would import it instead of the installed sulci"
