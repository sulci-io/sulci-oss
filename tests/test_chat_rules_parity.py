# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""oss-0086: sulci.chat_rules decides exactly as Sulci Cloud's hosted chat route does.

tests/fixtures/chat_rules_parity.json holds the gateway's own answers (sulci-platform
gateway/app/services/chat_rules.py at a5888bb6, 0783) for every string of the comparison corpus the Salesforce package
is already held to (salesforce/sulci-for-salesforce/rules-check: corpus.json, Blueprint B13's 06_test.sql and the
line-end cases), and for 13,745 question-answer pairs, with every tenth of the 70,000 quantity pairs the ports are held
to there. oss-0112 regenerated it: the same method, run at d152f2ed's rules, gives the previous fixture byte for byte.
A change to a rule on either side shows up here as a list of the strings
whose answer moved. Regenerate the fixture from the gateway only on purpose, after the gateway's own change is reviewed.
"""
import json
import time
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


def test_an_answer_gives_the_questions_quantities():
    """oss-0110 (the gateway's 0782): 1.17.1 let a 1,000 mg answer through for a 2,000 mg question."""
    for q, a in (("Is 2,000 mg safe for an adult?", "Yes, 1,000 mg is a usual dose."),
                 ("Is 50 mg a normal dose?", "Yes, 25 mg is common."), ("Is 2.5mg a normal dose?", "Yes, 0.5mg is low."),
                 ("Can I return shoes after 90 days?", "Yes, within 30 days."),
                 ("Is a $5,200 laptop covered?", "A $1,200 laptop is covered."), ("Is 50 mg a normal dose?", "Yes.")):
        assert r.ids(q) == r.ids(a) and not r.answer_allowed(q, a), (q, a)
    for q, a in (("Can I upload a 5 GB file?", "Yes, a 5GB file is fine."), ("How do I claim?", "Report it within 7 days."),
                 ("How long do I bake at 90 \u00b0C?", "Bake for 45 minutes at 90\u00b0C.")):
        assert r.answer_allowed(q, a), (q, a)
    # the fixture carries these cases: the rule without quantities disagrees with the gateway
    assert sum((r.ids(p["q"]) == r.ids(p["a"])) != p["allowed"] for p in FIXTURE["pairs"]) > 1000


def test_clock_times_and_business_days_are_quantities():
    """oss-0112 (the gateway's 0783): 1.17.2 let an 11 am answer through for a 9 am question."""
    for q, a in (("Are you open at 9 am?", "We open at 11 am."), ("Is there a 9:30 train?", "Yes, at 10:30."),
                 ("Is it nine thirty am?", "It is nine fifteen am."), ("Does it take 5 business days?", "It takes 5 days."),
                 ("Does it take 5 days?", "Yes, 5 work days."), ("Are you open at 9 am?", "Yes.")):
        assert r.ids(q) == r.ids(a) and not r.answer_allowed(q, a), (q, a)
    for q, a in (("Are you open at 9 am?", "Yes, from 9:00 a.m. to 5 p.m."), ("Is chat open 9-11 am?", "Yes, 9 am to 11 am."),
                 ("Does it take 5 business days?", "Yes, five working days."), ("When do you open?", "We open at 9 am."),
                 ("I'm 17 am I allowed to drive?", "Yes, at 17 you can.")):
        assert r.answer_allowed(q, a), (q, a)


def test_a_sign_a_rate_and_a_currency_are_read_whole():
    """oss-0115: nothing failed when one of these conditions in quantities() was changed."""
    for text, want in (("-5 \u00b0C", {"C": {"-5"}}), ("5 \u00b0C", {"C": {"5"}}), ("10%-20%", {"%": {"10", "20"}}),
                       ("$500 am I taxed", {"$": {"500"}}), ("$5k", {"$": {"5k"}}), ("17:00:00", {"clock": {"17"}})):
        assert r.quantities(text) == want, text
    assert r.quantities("5 mg/widget") != r.quantities("5 mg/gadget")
    assert r.quantities("5 mg per kilogram") == r.quantities("5 mg/kg") != r.quantities("5 mg")


def test_a_long_answer_is_read_quickly():
    for piece in ("9 am ", "9:30-", "5 business ", "5 ", "five ", "5,", "a", " ", "5 GB ", "half a ", "a.5"):
        t = time.perf_counter()
        r.quantities(piece * (100_000 // len(piece)))
        assert time.perf_counter() - t < 5, piece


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
