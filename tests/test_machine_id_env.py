"""
oss-0084: SULCI_MACHINE_ID, and one machine id per process when the config
can't be written.

A container whose home directory doesn't survive a restart made a new
``machine_id`` (so a new fingerprint, a new row on the Deployments page) at
every start; with a read-only home, at every 30-second flush. Now:

- ``SULCI_MACHINE_ID``, when set and valid, is the machine id, used verbatim
  where the uuid would be. ``~/.sulci/config`` is then neither read nor written
  for it. Setting it to the uuid already in the config keeps that fingerprint.
- Trimmed; blank counts as unset; 1-128 characters of ``A-Z a-z 0-9 . _ : -``.
  An invalid value logs one WARNING per process (reason and length, never the
  value) and is ignored.
- The value is never logged. Only the 24-hex fingerprint leaves the machine,
  in the same 8-field payload as before.
- Without the variable, a process whose config can't be written keeps one
  generated id for its life, and retries the write.
"""
from __future__ import annotations

import importlib
import logging
import time
from unittest.mock import patch

import pytest

ENV = "SULCI_MACHINE_ID"
SECRETISH = "checkout-api-prod.eu:01"          # a valid value we look for in every log record
FILE_UUID = "0123456789abcdef0123456789abcdef"  # the shape get_machine_id() writes (uuid4().hex)


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Whatever sulci.config is in sys.modules now (other suites re-import sulci).
    return importlib.import_module("sulci.config")


@pytest.fixture
def sulci_mod():
    mod = importlib.import_module("sulci")
    saved = (mod._api_key, mod._telemetry_enabled, mod._event_buffer, mod._flush_thread_started)
    yield mod
    mod._api_key, mod._telemetry_enabled, mod._event_buffer, mod._flush_thread_started = saved


def _config_file(home):
    return home / ".sulci" / "config"


def _fingerprint_via_flush(sulci_mod):
    """The fingerprint the library would send for one cache.get, from _flush()."""
    sulci_mod._api_key = "sk-sulci-test"
    sulci_mod._telemetry_enabled = True
    sulci_mod._event_buffer = [
        {"event": "cache.get", "hits": 1, "misses": 0, "latency_ms": 10.0,
         "backend": "sqlite", "embedding_model": "minilm", "threshold": 0.85,
         "context_window": 4, "ts": time.time()},
    ]
    with patch("httpx.post") as mock_post:
        sulci_mod._flush()
    assert mock_post.call_count == 1
    return mock_post.call_args.kwargs["json"]


def _expected(machine_id):
    tel = importlib.import_module("sulci.telemetry")
    return tel.build_fingerprint(machine_id=machine_id, backend="sqlite",
                                 embedding_model="minilm", threshold=0.85, context_window=4)


# ── Precedence ────────────────────────────────────────────────────────────────

class TestPrecedence:
    def test_unset_uses_the_config_file_as_before(self, cfg, tmp_path):
        cfg.save({"machine_id": FILE_UUID})
        assert cfg.get_machine_id() == FILE_UUID

    def test_set_wins_over_the_config_file(self, cfg, monkeypatch):
        cfg.save({"machine_id": FILE_UUID})
        monkeypatch.setenv(ENV, SECRETISH)
        assert cfg.get_machine_id() == SECRETISH

    def test_value_is_used_verbatim_no_case_folding(self, cfg, monkeypatch):
        monkeypatch.setenv(ENV, "Checkout-API")
        assert cfg.get_machine_id() == "Checkout-API"

    @pytest.mark.parametrize("raw", ["  api-1  ", "\tapi-1\n", "api-1 "])
    def test_value_is_trimmed(self, cfg, monkeypatch, raw):
        monkeypatch.setenv(ENV, raw)
        assert cfg.get_machine_id() == "api-1"

    @pytest.mark.parametrize("raw", ["", " ", "\t\n"])
    def test_blank_counts_as_unset(self, cfg, monkeypatch, raw, caplog):
        cfg.save({"machine_id": FILE_UUID})
        monkeypatch.setenv(ENV, raw)
        with caplog.at_level(logging.WARNING, logger="sulci"):
            assert cfg.get_machine_id() == FILE_UUID
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_read_at_each_call_not_at_import(self, cfg, monkeypatch):
        cfg.save({"machine_id": FILE_UUID})
        assert cfg.get_machine_id() == FILE_UUID
        monkeypatch.setenv(ENV, "later")
        assert cfg.get_machine_id() == "later"
        monkeypatch.delenv(ENV)
        assert cfg.get_machine_id() == FILE_UUID


# ── The config file is left alone when the variable is set ───────────────────

class TestFileUntouched:
    def test_no_file_is_created(self, cfg, monkeypatch, tmp_path):
        monkeypatch.setenv(ENV, SECRETISH)
        cfg.get_machine_id()
        assert not _config_file(tmp_path).exists()
        assert not (tmp_path / ".sulci").exists()

    def test_the_file_is_not_read_or_written(self, cfg, monkeypatch):
        monkeypatch.setenv(ENV, SECRETISH)
        def boom(*a, **kw):
            raise AssertionError("config touched")
        monkeypatch.setattr(cfg, "load", boom)
        monkeypatch.setattr(cfg, "save", boom)
        monkeypatch.setattr(cfg, "update", boom)
        assert cfg.get_machine_id() == SECRETISH

    def test_an_existing_file_is_unchanged(self, cfg, monkeypatch, tmp_path):
        cfg.save({"machine_id": FILE_UUID, "api_key": "sk-sulci-kept"})
        before = _config_file(tmp_path).read_bytes()
        monkeypatch.setenv(ENV, SECRETISH)
        cfg.get_machine_id()
        assert _config_file(tmp_path).read_bytes() == before


# ── Validation ────────────────────────────────────────────────────────────────

class TestValidation:
    @pytest.mark.parametrize("value", ["a", "A" * 128, "web-1", "svc_2.prod:eu", FILE_UUID,
                                       "550e8400-e29b-41d4-a716-446655440000"])
    def test_valid_values(self, cfg, monkeypatch, value):
        monkeypatch.setenv(ENV, value)
        assert cfg.get_machine_id() == value

    @pytest.mark.parametrize("value, reason", [
        ("a" * 129, "longer than 128 characters"),
        ("x" * 1000, "longer than 128 characters"),
        ("a|b", "characters other than"),          # build_fingerprint's separator
        ("two words", "characters other than"),
        ("a/b", "characters other than"),
        ("café", "characters other than"),
        ("line\nbreak", "characters other than"),
        ("${POD_NAME}", "characters other than"),  # an unexpanded template
    ])
    def test_invalid_is_ignored_with_one_warning(self, cfg, monkeypatch, caplog, value, reason):
        cfg.save({"machine_id": FILE_UUID})
        monkeypatch.setenv(ENV, value)
        with caplog.at_level(logging.DEBUG, logger="sulci"):
            assert cfg.get_machine_id() == FILE_UUID
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        msg = warnings[0].getMessage()
        assert ENV in msg and reason in msg
        assert "(%d characters)" % len(value.strip()) in msg
        for r in caplog.records:
            assert value.strip() not in r.getMessage()

    def test_warns_once_per_process(self, cfg, monkeypatch, caplog):
        monkeypatch.setenv(ENV, "not valid")
        with caplog.at_level(logging.WARNING, logger="sulci"):
            for _ in range(5):
                cfg.get_machine_id()
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    def test_never_raises(self, cfg, monkeypatch):
        def broken_get(*a, **kw):
            raise RuntimeError("environment unreadable")
        monkeypatch.setattr(cfg.os.environ, "get", broken_get)
        assert isinstance(cfg.get_machine_id(), str)


# ── Never logged ──────────────────────────────────────────────────────────────

class TestNeverLogged:
    def test_valid_value_is_in_no_log_record(self, cfg, sulci_mod, monkeypatch, caplog):
        monkeypatch.setenv(ENV, SECRETISH)
        with caplog.at_level(logging.DEBUG):
            cfg.get_machine_id()
            _fingerprint_via_flush(sulci_mod)
        assert caplog.records, "expected at least the DEBUG source line"
        for r in caplog.records:
            assert SECRETISH not in r.getMessage()

    def test_debug_line_names_the_source_once(self, cfg, monkeypatch, caplog):
        monkeypatch.setenv(ENV, SECRETISH)
        with caplog.at_level(logging.DEBUG, logger="sulci"):
            for _ in range(3):
                cfg.get_machine_id()
        lines = [r.getMessage() for r in caplog.records if "machine id from" in r.getMessage()]
        assert lines == ["sulci: telemetry machine id from SULCI_MACHINE_ID"]


# ── The fingerprint ───────────────────────────────────────────────────────────

class TestFingerprint:
    def test_same_value_in_two_fresh_homes_gives_one_fingerprint(self, cfg, sulci_mod, monkeypatch, tmp_path):
        """Two container starts: a new, empty home each time, the same variable."""
        monkeypatch.setenv(ENV, SECRETISH)
        fps = []
        for n in (1, 2):
            home = tmp_path / ("start%d" % n)
            home.mkdir()
            monkeypatch.setenv("HOME", str(home))
            monkeypatch.setenv("USERPROFILE", str(home))
            fps.append(_fingerprint_via_flush(sulci_mod)["fingerprint"])
        assert fps[0] == fps[1] == _expected(SECRETISH)

    def test_without_it_two_fresh_homes_give_two_fingerprints(self, cfg, sulci_mod, monkeypatch, tmp_path):
        """The 1.8.0 behaviour this fixes (a fresh process per start)."""
        fps = []
        for n in (1, 2):
            home = tmp_path / ("start%d" % n)
            home.mkdir()
            monkeypatch.setenv("HOME", str(home))
            monkeypatch.setenv("USERPROFILE", str(home))
            cfg._process_machine_id = None          # a new process
            fps.append(_fingerprint_via_flush(sulci_mod)["fingerprint"])
        assert fps[0] != fps[1]

    def test_the_file_uuid_as_the_value_keeps_todays_fingerprint(self, cfg, sulci_mod, monkeypatch):
        cfg.save({"machine_id": FILE_UUID})
        before = _fingerprint_via_flush(sulci_mod)["fingerprint"]
        monkeypatch.setenv(ENV, FILE_UUID)
        after = _fingerprint_via_flush(sulci_mod)["fingerprint"]
        assert before == after == _expected(FILE_UUID)

    def test_different_values_give_different_fingerprints(self, cfg, sulci_mod, monkeypatch):
        monkeypatch.setenv(ENV, "svc-a")
        a = _fingerprint_via_flush(sulci_mod)["fingerprint"]
        monkeypatch.setenv(ENV, "svc-b")
        b = _fingerprint_via_flush(sulci_mod)["fingerprint"]
        assert a != b

    def test_payload_shape_is_unchanged(self, cfg, sulci_mod, monkeypatch):
        tel = importlib.import_module("sulci.telemetry")
        monkeypatch.setenv(ENV, SECRETISH)
        payload = _fingerprint_via_flush(sulci_mod)
        assert set(payload) <= set(tel.WIRE_FIELDS)
        assert len(tel.WIRE_FIELDS) == 8
        fp = payload["fingerprint"]
        assert len(fp) == 24 and int(fp, 16) >= 0
        assert SECRETISH not in repr(payload)


# ── A config that can't be written ────────────────────────────────────────────

class TestUnwritableConfig:
    def test_one_id_for_the_life_of_the_process(self, cfg, monkeypatch):
        monkeypatch.setattr(cfg, "save", lambda *a, **kw: False)
        ids = {cfg.get_machine_id() for _ in range(5)}
        assert len(ids) == 1
        (mid,) = ids
        assert len(mid) == 32 and int(mid, 16) >= 0

    def test_one_fingerprint_across_flushes(self, cfg, sulci_mod, monkeypatch):
        monkeypatch.setattr(cfg, "save", lambda *a, **kw: False)
        fps = {_fingerprint_via_flush(sulci_mod)["fingerprint"] for _ in range(3)}
        assert len(fps) == 1

    def test_the_write_is_retried_and_the_same_id_lands(self, cfg, monkeypatch, tmp_path):
        real_save = cfg.save
        monkeypatch.setattr(cfg, "save", lambda *a, **kw: False)
        mid = cfg.get_machine_id()
        assert not _config_file(tmp_path).exists()
        monkeypatch.setattr(cfg, "save", real_save)
        assert cfg.get_machine_id() == mid
        assert cfg.load()["machine_id"] == mid

    def test_a_file_written_by_another_process_wins(self, cfg, monkeypatch):
        real_save = cfg.save
        monkeypatch.setattr(cfg, "save", lambda *a, **kw: False)
        mine = cfg.get_machine_id()
        assert real_save({"machine_id": FILE_UUID})  # another process wrote the config
        assert mine != FILE_UUID
        assert cfg.get_machine_id() == FILE_UUID

    def test_writable_home_persists_and_rereads(self, cfg, tmp_path):
        mid = cfg.get_machine_id()
        assert cfg.load()["machine_id"] == mid
        cfg._process_machine_id = None              # a new process on the same home
        assert cfg.get_machine_id() == mid


# ── Telemetry off ─────────────────────────────────────────────────────────────

class TestTelemetryOffWins:
    def test_variable_does_not_turn_telemetry_on(self, cfg, monkeypatch):
        import sys
        monkeypatch.setenv(ENV, SECRETISH)
        monkeypatch.setenv("SULCI_TELEMETRY", "0")
        monkeypatch.delenv("SULCI_API_KEY", raising=False)
        mod = importlib.import_module("sulci")
        monkeypatch.setattr(mod, "_start_flush_thread", lambda: None)
        monkeypatch.setattr(mod, "_post", lambda payload: None)
        saved = (mod._api_key, mod._telemetry_enabled, list(mod._event_buffer))
        try:
            mod.connect(api_key="sk-sulci-TESTKEY-000000000000", prompt=False)
            assert mod._telemetry_enabled is False
            mod.connect(prompt=False)
            assert mod._telemetry_enabled is False
        finally:
            mod._api_key, mod._telemetry_enabled, mod._event_buffer = saved
