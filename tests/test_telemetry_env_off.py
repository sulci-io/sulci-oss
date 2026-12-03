"""
oss-0077: SULCI_TELEMETRY=0 turns telemetry off; off always wins.

The only off switch used to be in code (``telemetry=False``); the variable was
read nowhere. Now SULCI_TELEMETRY set to 0 / false / off / no (trimmed, any
case) turns telemetry off for the process, whatever the code passes, and the
variable never turns telemetry on. The key is still resolved and kept, so the
managed cache keeps working.
"""
from __future__ import annotations

import importlib
import logging
import sys

import pytest

KEY = "sk-sulci-TESTKEY-000000000000"


@pytest.fixture
def sulci(monkeypatch, tmp_path):
    monkeypatch.delenv("SULCI_TELEMETRY", raising=False)
    monkeypatch.delenv("SULCI_API_KEY", raising=False)
    monkeypatch.delenv("SULCI_GATEWAY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))          # no ~/.sulci/config from the machine running the tests
    for name in list(sys.modules):
        if name == "sulci" or name.startswith("sulci."):
            del sys.modules[name]
    mod = importlib.import_module("sulci")
    # Never start the flush thread or post for real.
    monkeypatch.setattr(mod, "_start_flush_thread", lambda: None)
    monkeypatch.setattr(mod, "_post", lambda payload: None)
    return mod


class TestOffValues:
    @pytest.mark.parametrize("value", ["0", "false", "FALSE", "off", "Off", "no", " 0 ", "\tfalse\n"])
    def test_turns_telemetry_off(self, sulci, monkeypatch, value):
        monkeypatch.setenv("SULCI_TELEMETRY", value)
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is False
        assert sulci._api_key == KEY                    # the key is still kept for the managed cache

    @pytest.mark.parametrize("value", ["", "  ", "1", "true", "on", "yes", "anything"])
    def test_other_values_leave_the_code_alone(self, sulci, monkeypatch, value):
        monkeypatch.setenv("SULCI_TELEMETRY", value)
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is True

    def test_unset_leaves_the_code_alone(self, sulci):
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is True


class TestOffAlwaysWins:
    def test_code_false_and_env_on_is_off(self, sulci, monkeypatch):
        """The variable never turns telemetry on."""
        monkeypatch.setenv("SULCI_TELEMETRY", "1")
        sulci.connect(api_key=KEY, prompt=False, telemetry=False)
        assert sulci._telemetry_enabled is False

    def test_code_true_and_env_off_is_off(self, sulci, monkeypatch):
        monkeypatch.setenv("SULCI_TELEMETRY", "0")
        sulci.connect(api_key=KEY, prompt=False, telemetry=True)
        assert sulci._telemetry_enabled is False

    def test_no_key_is_off_either_way(self, sulci, monkeypatch):
        monkeypatch.setenv("SULCI_TELEMETRY", "1")
        sulci.connect(prompt=False)
        assert sulci._telemetry_enabled is False


class TestNothingLeaves:
    def test_no_startup_event_and_no_buffered_events(self, sulci, monkeypatch):
        monkeypatch.setenv("SULCI_TELEMETRY", "0")
        emitted = []
        real_emit = sulci._emit
        monkeypatch.setattr(sulci, "_emit", lambda e, d: (emitted.append(e), real_emit(e, d)))
        sulci.connect(api_key=KEY, prompt=False)
        assert emitted == []                            # connect() emits "startup" only when telemetry is on
        real_emit("cache.get", {"hits": 1})            # the Cache hot path's call
        assert not getattr(sulci, "_event_buffer", [])

    def test_read_at_each_connect_not_at_import(self, sulci, monkeypatch):
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is True
        monkeypatch.setenv("SULCI_TELEMETRY", "off")
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is False
        monkeypatch.delenv("SULCI_TELEMETRY")
        sulci.connect(api_key=KEY, prompt=False)
        assert sulci._telemetry_enabled is True


class TestCacheAutoConnect:
    def test_cache_with_a_key_is_still_off(self, sulci, monkeypatch):
        """Cache(backend="sulci", api_key=...) auto-connects with telemetry=True; the variable still wins."""
        monkeypatch.setenv("SULCI_TELEMETRY", "0")
        from sulci import Cache
        Cache(backend="sulci", api_key=KEY)
        assert sulci._api_key == KEY                    # auto-connect ran and kept the key
        assert sulci._telemetry_enabled is False

    def test_cache_without_the_variable_is_on(self, sulci):
        from sulci import Cache
        Cache(backend="sulci", api_key=KEY)
        assert sulci._telemetry_enabled is True


class TestLogLine:
    def test_info_says_why(self, sulci, monkeypatch, caplog):
        caplog.set_level(logging.INFO, logger="sulci")
        monkeypatch.setenv("SULCI_TELEMETRY", "off")
        sulci.connect(api_key=KEY, prompt=False)
        lines = [r.getMessage() for r in caplog.records if "SULCI_TELEMETRY" in r.getMessage()]
        assert lines and "telemetry off" in lines[0]
        assert KEY not in " ".join(r.getMessage() for r in caplog.records)

    def test_no_line_when_the_code_already_said_no(self, sulci, monkeypatch, caplog):
        caplog.set_level(logging.INFO, logger="sulci")
        monkeypatch.setenv("SULCI_TELEMETRY", "off")
        sulci.connect(api_key=KEY, prompt=False, telemetry=False)
        assert not [r for r in caplog.records if "SULCI_TELEMETRY" in r.getMessage()]
