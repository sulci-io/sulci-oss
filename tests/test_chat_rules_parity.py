# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0086: sulci.chat_rules decides exactly as Sulci Cloud's hosted chat route does.

tests/fixtures/chat_rules_parity.json holds the gateway's own answers (sulci-platform
gateway/app/services/chat_rules.py at 9a89268b, 0748) for every string of the comparison corpus the Salesforce package
is already held to (salesforce/sulci-for-salesforce/rules-check: corpus.json, Blueprint B13's 06_test.sql and the
line-end cases), and for 6,533 question-answer pairs. oss-0101 regenerated it: the same method, run at 744cbb43,
gives the previous fixture byte for byte. A change to a rule on either side shows up here as a list of the strings
whose answer moved. Regenerate the fixture from the gateway only on purpose, after the gateway's own change is reviewed.
"""
import json
from pathlib import Path

import pytest

from sulci import chat_rules as r

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "chat_rules_parity.json").read_text(encoding="utf-8"))


def _diff(fn, key):
    return [c["s"] for c in FIXTURE["strings"] if fn(c["s"]) != c[key]]


def test_the_fixture_is_the_full_corpus():
    assert len(FIXTURE["strings"]) > 6000 and len(FIXTURE["pairs"]) > 6000


@pytest.mark.parametrize("fn,key", [(r.router_blocks, "router"), (r.followup_words, "followup"),
                                    (r.is_refusal, "refusal")])
def test_each_rule_matches_the_gateway_string_for_string(fn, key):
    assert _diff(fn, key) == []


def test_identifiers_match_the_gateway():
    assert [c["s"] for c in FIXTURE["strings"] if sorted(r.ids(c["s"])) != c["ids"]] == []


def test_the_identifier_guard_matches_the_gateway_pair_for_pair():
    assert [(p["q"], p["a"]) for p in FIXTURE["pairs"] if r.answer_allowed(p["q"], p["a"]) != p["allowed"]] == []


def test_2fa_is_not_an_identifier_and_other_codes_still_are():
    """oss-0101 (the gateway's 0748): the term 2FA, both ways; codes beside it and digit-only siblings stay identifiers."""
    for s in ("Turn on 2FA first.", "turn on 2fa", "(2FA)", "Reset your 2FAs"):
        assert r.ids(s) == frozenset(), s
    assert r.answer_allowed("How do I turn on two-factor authentication?",
                            "Open Settings, then Security, and turn on two-factor authentication (2FA).")
    for q, a in (("error E24 after 2FA", "With 2FA on, E42 means the code expired."),
                 ("How do I enable IPv6?", "IPv4 is enabled in the adapter settings."),
                 ("Does it work on 5G?", "It works on 4G and Wi-Fi."),
                 ("My U2F key is lost", "Order a new 2FA token.")):
        assert not r.answer_allowed(q, a), (q, a)
    # the fixture carries these cases, so a library that kept 2FA as a code disagrees with the gateway
    assert any(c["s"] == "(2FA)" and c["ids"] == [] for c in FIXTURE["strings"])


def test_a_rule_change_would_be_caught():
    """Control: the comparison is not vacuous. A router that lets everything through disagrees with the gateway."""
    assert len(_diff(lambda s: None, "router")) > 100
    assert len(_diff(lambda s: False, "followup")) > 100


# oss-0090 (1.12.0): how an answer ended. tests/fixtures/finish_reason_parity.json is read from the gateway's source
# (chat_providers.py _STOP_REASONS / _UNKNOWN_STOP, routes/chat.py _not_storable) at the sulci-platform commit it
# names; only "stop" is stored there, and here.
FINISH = json.loads((Path(__file__).parent / "fixtures" / "finish_reason_parity.json").read_text(encoding="utf-8"))


def test_the_anthropic_stop_reasons_are_the_gateways():
    assert r.ANTHROPIC_STOP_REASONS == FINISH["anthropic_stop_reasons"]
    assert r.ANTHROPIC_UNKNOWN_STOP == FINISH["anthropic_unknown"]
    assert r.STORED_FINISH == FINISH["stored_only"]


def test_finish_of_translates_every_gateway_reason_as_the_gateway_does():
    for reason, finish in FINISH["anthropic_stop_reasons"].items():
        assert r.finish_of({"stop_reason": reason}, "anthropic") == finish
        assert (r.finish_blocks(finish) is None) == (finish == FINISH["stored_only"])
    for unknown in ("pause_turn", "a_reason_added_later", None):
        assert r.finish_of({"stop_reason": unknown}, "anthropic") == FINISH["anthropic_unknown"]
