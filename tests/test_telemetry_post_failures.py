"""
oss-0076: an empty SULCI_GATEWAY counts as unset; a failed telemetry post is
logged once.

Demo 4B's finding D1 (2026-11-28): a CI job exported ``SULCI_GATEWAY=""`` (an
undefined repository variable), so ``_TELEMETRY_URL`` became the relative
``"/v1/telemetry"``. Every post raised and was swallowed, while the cache
calls (the cloud backend, which already treats ``""`` as unset) went to
api.sulci.io. The dashboard's Audit feed stayed empty and nothing said why.
"""
from __future__ import annotations

import importlib
import logging
import sys
from unittest.mock import MagicMock, patch

import pytest


def _reimport_sulci(monkeypatch, gateway_value):
    if gateway_value is None:
        monkeypatch.delenv("SULCI_GATEWAY", raising=False)
    else:
        monkeypatch.setenv("SULCI_GATEWAY", gateway_value)
    for name in list(sys.modules):
        if name == "sulci" or name.startswith("sulci."):
            del sys.modules[name]
    return importlib.import_module("sulci")


class TestEmptyGatewayIsUnset:
    @pytest.mark.parametrize("value", ["", " ", "   \t"])
    def test_blank_falls_back_to_the_default(self, monkeypatch, value):
        sulci = _reimport_sulci(monkeypatch, gateway_value=value)
        assert sulci._GATEWAY_BASE == "https://api.sulci.io"
        assert sulci._TELEMETRY_URL == "https://api.sulci.io/v1/telemetry"

    def test_padded_value_is_trimmed(self, monkeypatch):
        sulci = _reimport_sulci(monkeypatch, gateway_value="  https://gateway.example.com/  ")
        assert sulci._TELEMETRY_URL == "https://gateway.example.com/v1/telemetry"

    def test_telemetry_and_the_cloud_backend_agree_on_blank(self, monkeypatch):
        """Both read "" as unset, so telemetry goes where the cache calls go."""
        sulci = _reimport_sulci(monkeypatch, gateway_value="")
        from sulci.backends.cloud import SulciCloudBackend
        backend = SulciCloudBackend(api_key="sk-sulci-test")
        assert sulci._GATEWAY_BASE == backend._base_url


@pytest.fixture
def fresh(monkeypatch):
    sulci = _reimport_sulci(monkeypatch, gateway_value=None)
    monkeypatch.setattr(sulci, "_api_key", "sk-sulci-SECRETKEY-0000000000", raising=False)
    sulci._post_failure_logged = False
    return sulci


def _warnings(caplog):
    return [r for r in caplog.records if r.name == "sulci" and r.levelno == logging.WARNING]


class TestFailedPostLoggedOnce:
    def test_an_exception_is_logged_once(self, fresh, caplog):
        caplog.set_level(logging.DEBUG, logger="sulci")
        with patch("httpx.post", side_effect=ConnectionError("down")):
            for _ in range(5):
                fresh._post({"event": "cache.get"})
        warns = _warnings(caplog)
        assert len(warns) == 1
        msg = warns[0].getMessage()
        assert "https://api.sulci.io/v1/telemetry" in msg
        assert "ConnectionError" in msg
        assert "telemetry=False" in msg

    def test_an_http_error_status_is_a_failure(self, fresh, caplog):
        caplog.set_level(logging.WARNING, logger="sulci")
        with patch("httpx.post", return_value=MagicMock(status_code=422)):
            fresh._post({"event": "cache.get"})
            fresh._post({"event": "cache.get"})
        warns = _warnings(caplog)
        assert len(warns) == 1
        assert "HTTP 422" in warns[0].getMessage()

    def test_a_success_logs_nothing(self, fresh, caplog):
        caplog.set_level(logging.DEBUG, logger="sulci")
        with patch("httpx.post", return_value=MagicMock(status_code=200)):
            fresh._post({"event": "cache.get"})
        assert _warnings(caplog) == []

    def test_after_a_success_the_next_failure_is_logged_again(self, fresh, caplog):
        caplog.set_level(logging.WARNING, logger="sulci")
        with patch("httpx.post", side_effect=OSError("x")):
            fresh._post({})
        with patch("httpx.post", return_value=MagicMock(status_code=200)):
            fresh._post({})
        with patch("httpx.post", side_effect=OSError("x")):
            fresh._post({})
            fresh._post({})
        assert len(_warnings(caplog)) == 2

    def test_never_logs_the_key_or_the_payload(self, fresh, caplog):
        caplog.set_level(logging.DEBUG, logger="sulci")
        with patch("httpx.post", side_effect=ConnectionError("down")):
            fresh._post({"event": "cache.get", "fingerprint": "PAYLOAD-MARKER"})
            fresh._post({"event": "cache.get", "fingerprint": "PAYLOAD-MARKER"})
        text = "\n".join(r.getMessage() for r in caplog.records)
        assert "SECRETKEY" not in text
        assert "PAYLOAD-MARKER" not in text

    def test_still_never_raises(self, fresh):
        with patch("httpx.post", side_effect=RuntimeError("boom")):
            fresh._post({"event": "cache.get"})
        broken = MagicMock()
        type(broken).status_code = property(lambda self: (_ for _ in ()).throw(RuntimeError("bad")))
        with patch("httpx.post", return_value=broken):
            fresh._post({"event": "cache.get"})

    def test_a_blank_gateway_now_posts_to_the_real_url(self, monkeypatch):
        """D1's case end to end: SULCI_GATEWAY="" → the post goes to api.sulci.io."""
        sulci = _reimport_sulci(monkeypatch, gateway_value="")
        monkeypatch.setattr(sulci, "_api_key", "sk-sulci-test", raising=False)
        with patch("httpx.post", return_value=MagicMock(status_code=200)) as post:
            sulci._post({"event": "cache.get"})
        assert post.call_args[0][0] == "https://api.sulci.io/v1/telemetry"
