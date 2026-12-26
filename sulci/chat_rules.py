# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sulci Labs Inc.
"""
sulci.chat_rules
================
oss-0086 — which chat requests a cache in front of a model may look up and store. The rules Sulci Cloud's hosted chat
completions route applies on the server (sulci-platform ``gateway/app/services/chat_rules.py``, D6 design §6), here so
that ``sulci-proxy`` and the LlamaIndex chat adapter apply the same ones on the user's machine. They are public already:
the chat completions API page lists them, and the Salesforce blueprint B8 ships them as Apex.

  classify()        which requests may be looked up and stored at all, and the label and reason for the rest
  router_blocks()   one person's record, right now, or personal details: answered by the model, never cached
  ids() / answer_allowed()
                    B8's identifier guard: an answer may answer a question only if it names exactly its identifiers
                    and gives its quantities ("50 mg", "$1,200", "30 days", "9 am"), unit by unit (oss-0110)
  followup_words()  B8's follow-up words, with the "In one sentence, what is a …" allow-list (F19)
  is_refusal()      refusals are never stored
  searches_the_web()
                    oss-0114 (1.18.1): a call whose provider looks things up on the web is never cached (the hosted
                    route's ``web_search``; wider here, because the library serves any provider)
  scope_fingerprint()
                    everything an answer depends on besides the question and the conversation: the system prompt and
                    the answer-shaping settings (F2 of 2026-10-30)
  finish_of() / finish_blocks()
                    oss-0090 (1.12.0): only an answer the model finished normally is stored; one cut off by a token
                    limit, a content filter or anything unknown is answered and not stored (the hosted route's
                    ``_not_storable``, with its Anthropic table)

The patterns are the gateway's, unchanged; ``tests/test_chat_rules_parity.py`` runs the gateway's own corpus through
this module, so the two cannot drift. What differs is what this module adds for the library's callers:

  - ``request_shape()`` reads an Anthropic Messages body as well as an OpenAI Chat Completions one (the proxy serves
    both); Anthropic's top-level ``system`` becomes a leading system message.
  - ``classify(..., in_session=True)`` (oss-0086 D3): a client that sends a conversation id keeps the library's session
    behaviour (sulci 1.1.1: lookups blended with the conversation, follow-ups not stored), so the first-turn-by-structure
    rule is not applied; every other rule is.
  - ``scope_fingerprint()`` covers the system prompt and the request's other answer-shaping fields, not the conversation
    (a later turn in a session must find the entries its conversation's first turn could), and not ``max_tokens``
    (every Anthropic request carries one). It is empty when there is nothing to cover, so such a request keeps the
    scope it had in 1.9.0.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

#: The gateway's limit on a query (shared.constants.MAX_QUERY_CHARS).
MAX_QUERY_CHARS = 8_192

_F = re.IGNORECASE | re.ASCII

# ── B8, verbatim (SulciAnswerService.cls) ────────────────────────────────────────────────────────────────────────

#: One person's record, or right now. B8's example list.
RECORD_OR_NOW = re.compile(
    r"\b(my|our)\s+([\w'’-]+\s+){0,2}(orders?|cases?|tickets?|accounts?|laptops?|requests?|claims?|invoices?"
    r"|refunds?|deliver(y|ies)|parcels?|packages?|shipments?|subscriptions?|bookings?|appointments?)\b"
    r"|\b(i|we)\s+(ordered|bought|booked|requested|returned)\b|\b(mine|ours)\b"
    r"|\b(shipped|arrived|delivered)\b|\byet\b|\bstatus of\b"
    r"|\b(right now|now|today|tonight|currently|at the moment|yesterday|this (morning|afternoon|evening|week))\b"
    r"|\boutages?\b|\bis\b.{0,40}\b(down|up|working|slow)\b"
    r"|#\s?\d+|\b\d{5,}\b"
    r"|\b(order|case|ticket|invoice|claim|request|incident|po|rma)\s*(no\.?|number|#)?\s*[a-z]{0,4}\d{3,}",
    _F)

#: Identifiers: "E 24" (capitals, a space, digits) — case-SENSITIVE in B8 — and any word with a digit in it.
SPACED_CODE = re.compile(r"\b([A-Z]{1,3}) (\d+)\b", re.ASCII)
DIGIT_WORD = re.compile(r"\b([a-z]*)[_-]?(\d+)([a-z0-9]*)\b", _F)
NOT_IDS = frozenset({"AM", "PM", "H", "HR", "HRS", "ST", "ND", "RD", "TH", "S", "X", "K", "M", "GB", "MB", "KG",
                     "CM", "MM"})
#: 0533 (F8, item 3 and B10's live check, 2026-11-13): product names that carry a number are not identifiers.
#: "Microsoft 365" made every answer that mentioned it name the identifier 365, so the answer could never answer a
#: question that did not say 365 (`identifier_guard`, never stored): much of a help desk's traffic. Only these whole
#: names, removed before identifiers are read on BOTH sides; a bare number ("error 404", "room 301") stays an
#: identifier, and so does any other code. Reviewed independently before merge (owner, 11-15 22:12).
#: oss-0101 (the gateway's 0748, the 12-16 extension walk, W2): "2FA" (two-factor authentication) is a term, not a
#: code. An answer that said "(2FA)" for a question that did not was never stored. Only 2FA: 3D/2D, 4G/5G, IPv4/IPv6
#: and 720p/1080p stay identifiers, because there the digit is the meaning and an embedding barely sees it.
PRODUCT_NAMES = re.compile(r"\b(?:microsoft|office|windows|dynamics)[ -]?365\b|\b[mo]365\b|\b2fas?\b", _F)

#: oss-0110 (the gateway's 0782): quantities, a number with a unit or a currency sign. ids() skips a bare number under
#: three digits and breaks numbers at commas and points, so "50 mg" named nothing, "1,000 mg" and "2,000 mg" both "0", and
#: "0.5mg" and "2.5mg" both "5MG": a 1,000 mg answer could be served to a 2,000 mg question (0.986 with MiniLM).
#: The pattern reads _tidy() text from left to right: either a number phrase (digits, fractions and number words, with what
#: joins them: "1,000", "20 to 25", "1 1/2", "five hundred") with what follows it, or a whole word, which is skipped, so a
#: number inside a word ("E42", "v1.5") is never a quantity. Groups: minus, currency, minus, number, the next word,
#: "/kg/day". No lookbehind (ServiceNow's JavaScript, B9, has none), and every repeated group is bounded: Java, so Apex,
#: recurses on one, and a long column of numbers overflowed its stack (review, 12-24). The ports carry this pattern and
#: UNITS character for character.
QUANTITY = re.compile(
    r"(-|(?:minus|negative)[ \u00a0])?"
    r"(?:([$€£¥₹]|(?:usd|eur|gbp|cad|aud)(?![a-z0-9_]))[ \u00a0]?)?"
    r"(-|(?:minus|negative)[ \u00a0])?"
    r"("
    r"(?:\d+(?:(?:[.,':]|\u00a0(?=\d{3}(?!\d)))\d+){0,8}[¼½¾⅓⅔⅛⅜⅝⅞]?\+?|\.\d+|[¼½¾⅓⅔⅛⅜⅝⅞]|(?:zero|one|two"
    r"|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
    r"|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million"
    r"|billion|trillion|dozen|half(?: of an?| of| an?)?|quarters?(?: of an?| of)?|thirds(?: of an?| of)?"
    r"|third of(?: an?)?)(?![a-z0-9_]))"
    r"(?:(?:[ \u00a0]{1,3}(?:[-~/x*±,]|(?:to|up to|through|thru|by|and a|and|or)(?=[ \u00a0]))?|[-~/x*±]|,(?=[ \u00a0]))"
    r"[ \u00a0]{0,3}(?:-|(?:minus|negative)[ \u00a0])?"
    r"(?:\d+(?:(?:[.,':]|\u00a0(?=\d{3}(?!\d)))\d+){0,8}[¼½¾⅓⅔⅛⅜⅝⅞]?\+?|\.\d+|[¼½¾⅓⅔⅛⅜⅝⅞]|(?:zero|one|two"
    r"|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
    r"|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million"
    r"|billion|trillion|dozen|half(?: of an?| of| an?)?|quarters?(?: of an?| of)?|thirds(?: of an?| of)?"
    r"|third(?: of an?| of)?)(?![a-z0-9_]))"
    r"){0,8})"
    r"(?:[ \u00a0)-]{0,3}(?:(?!(?:business|working|work)[ \u00a0-]{1,3}(?:days?|hours?|hrs?|weeks?|wks?|months?|mos?|minutes?|mins?)(?![a-z0-9_]))"
    r"(?:or more|or less|or fewer|more|plus|extra|additional|consecutive|whole|metric|heaped|level|imperial|business|working|calendar|full|us)[ -])?"
    r"(%|\x22|[$€£¥₹](?![ \u00a0]?\d)|per[ \u00a0]cent(?![a-z0-9_])"
    r"|°(?:[ \u00a0]{0,2}[cf](?![a-z0-9_]))?|deg(?:rees?)?\.?[ \u00a0]{1,2}(?:celsius|centigrade|fahrenheit|c|f)(?![a-z0-9_])"
    r"|(?:business|working|work)[ \u00a0-]{1,3}(?:days?|hours?|hrs?|weeks?|wks?|months?|mos?|minutes?|mins?)(?![a-z0-9_])|[ap]\.[ \u00a0]?m\.?(?![a-z0-9_])"
    r"|o'?[ \u00a0]?clock(?![a-z0-9_])|fl(?:uid)?\.?[ \u00a0]?(?:oz|ounces?)(?![a-z0-9_])|(?:sq\.?|square|cu\.?|cubic)[ \u00a0][a-z]+(?![a-z0-9_])"
    r"|(?!(?:per|an?|each|every)[ \u00a0])[a-z]+[²³23]?(?![a-z0-9_])))?"
    r"((?:(?:[ \u00a0]?/[ \u00a0]?|[ \u00a0]per[ \u00a0]|[ \u00a0](?:an?|each|every)[ \u00a0](?=(?:minute|min|hour|day|night|week|month|year)(?![a-z0-9_])))"
    r"(?:(?:sq\.?|square|cubic)[ \u00a0])?[a-z]+[²³]?){0,4})"
    r"|[a-z_]+(?![a-z0-9_])|[a-z_][a-z0-9_]*(?:\.\d[a-z0-9_]*){0,8}",
    _F)
#: The words that make the number before them a quantity, and the one name each is compared under: "|word:name|…".
UNITS = (
    '|mg:mg|mgs:mg|milligram:mg|milligrams:mg|mcg:mcg|ug:mcg|microgram:mcg|micrograms:mcg|g:g|gm:g|gram:g'
    '|grams:g|gramme:g|grammes:g|kg:kg|kgs:kg|kilo:kg|kilos:kg|kilogram:kg|kilograms:kg|oz:oz|ounce:oz'
    '|ounces:oz|lb:lb|lbs:lb|pound:lb|pounds:lb|stone:stone|ton:ton|tons:ton|tonne:tonne|tonnes:tonne|ml:ml'
    '|cc:ml|millilitre:ml|millilitres:ml|milliliter:ml|milliliters:ml|cl:cl|dl:dl|l:l|litre:l|litres:l'
    '|liter:l|liters:l|floz:floz|flounce:floz|flounces:floz|fluidoz:floz|fluidounce:floz|fluidounces:floz'
    '|cup:cup|cups:cup|tbsp:tbsp|tablespoon:tbsp|tablespoons:tbsp|tsp:tsp|teaspoon:tsp|teaspoons:tsp'
    '|pint:pint|pints:pint|quart:quart|quarts:quart|gal:gal|gallon:gal|gallons:gal|iu:iu|unit:unit'
    '|units:unit|mmol:mmol|dose:dose|doses:dose|tablet:tablet|tablets:tablet|pill:pill|pills:pill'
    '|capsule:capsule|capsules:capsule|drop:drop|drops:drop|puff:puff|puffs:puff|sachet:sachet'
    '|sachets:sachet|°:deg|deg:deg|degree:deg|degrees:deg|°c:C|c:C|degc:C|degreec:C|degreesc:C|celsius:C'
    '|degcelsius:C|degreecelsius:C|degreescelsius:C|degreecentigrade:C|degreescentigrade:C|°f:F|f:F|degf:F'
    '|degreef:F|degreesf:F|fahrenheit:F|degfahrenheit:F|degreefahrenheit:F|degreesfahrenheit:F|ms:ms'
    '|millisecond:ms|milliseconds:ms|s:s|sec:s|secs:s|second:s|seconds:s|min:min|mins:min|minute:min'
    '|minutes:min|h:h|hr:h|hrs:h|hour:h|hours:h|day:day|days:day|night:night|nights:night|week:week'
    '|weeks:week|wk:week|wks:week|month:month|months:month|mo:month|mos:month|year:year|years:year|yr:year'
    '|yrs:year|time:time|times:time|x:time|mm:mm|millimetre:mm|millimetres:mm|millimeter:mm|millimeters:mm'
    '|cm:cm|centimetre:cm|centimetres:cm|centimeter:cm|centimeters:cm|m:m|metre:m|metres:m|meter:m|meters:m'
    '|km:km|kms:km|kilometre:km|kilometres:km|kilometer:km|kilometers:km|inch:inch|inches:inch|":inch|ft:ft'
    '|foot:ft|feet:ft|yard:yard|yards:yard|mile:mile|miles:mile|mi:mile|acre:acre|acres:acre|mph:mph|kph:kph'
    '|kmh:kph|nm:nm|kb:kb|kilobyte:kb|kilobytes:kb|mb:mb|megabyte:mb|megabytes:mb|gb:gb|gig:gb|gigs:gb'
    '|gigabyte:gb|gigabytes:gb|tb:tb|terabyte:tb|terabytes:tb|pb:pb|mib:mib|gib:gib|tib:tib|mbit:mbit'
    '|gbit:gbit|kbps:kbps|mbps:mbps|gbps:gbps|fps:fps|hz:hz|khz:khz|mhz:mhz|ghz:ghz|rpm:rpm|v:v|volt:v'
    '|volts:v|w:w|watt:w|watts:w|kw:kw|mw:mw|kwh:kwh|amp:amp|amps:amp|ma:ma|mah:mah|ohm:ohm|ohms:ohm|hp:hp'
    '|db:db|lumen:lumen|lumens:lumen|psi:psi|kpa:kpa|bar:bar|cal:cal|cals:cal|calorie:cal|calories:cal'
    '|kcal:kcal|%:%|percent:%|k:k|bn:bn|$:$|usd:$|dollar:$|dollars:$|€:€|eur:€|euro:€|euros:€|£:£|gbp:£|¥:¥'
    '|jpy:¥|yen:¥|₹:₹|inr:₹|rupee:₹|rupees:₹|cad:cad|aud:aud|nzd:nzd|chf:chf|cent:cent|cents:cent|am:am|pm:pm|oclock:oclock'
    '|businessday:bday|businessdays:bday|workingday:bday|workingdays:bday|workday:bday|workdays:bday'
    '|businesshour:bh|businesshours:bh|workinghour:bh|workinghours:bh|workhour:bh|workhours:bh|businesshr:bh'
    '|businesshrs:bh|workinghr:bh|workinghrs:bh|workhr:bh|workhrs:bh|businessweek:bweek|businessweeks:bweek'
    '|workingweek:bweek|workingweeks:bweek|workweek:bweek|workweeks:bweek|businesswk:bweek|businesswks:bweek'
    '|workingwk:bweek|workingwks:bweek|workwk:bweek|workwks:bweek|businessmonth:bmonth|businessmonths:bmonth'
    '|workingmonth:bmonth|workingmonths:bmonth|workmonth:bmonth|workmonths:bmonth|businessmo:bmonth'
    '|businessmos:bmonth|workingmo:bmonth|workingmos:bmonth|workmo:bmonth|workmos:bmonth|businessminute:bmin'
    '|businessminutes:bmin|workingminute:bmin|workingminutes:bmin|workminute:bmin|workminutes:bmin'
    '|businessmin:bmin|businessmins:bmin|workingmin:bmin|workingmins:bmin|workmin:bmin|workmins:bmin|')
#: oss-0112 (the gateway's 0783): clock times are compared too. "9 am" and "9:30 p.m." have the units am and pm; "9 o'clock" and a
#: time with neither ("09:30", "17:00:00") have units of their own. "5 pm" and "17:00" are not matched: they only miss.
#: This finds a bare time in a QUANTITY number phrase. A ratio written like one ("1:10") is compared like one.
CLOCK = re.compile(r"(^|[^0-9:.,])[0-2]?[0-9]:[0-5][0-9](:[0-5][0-9])?($|[^0-9:.])", re.ASCII)
CLOCK_UNITS = frozenset({"am", "pm", "oclock", "clock"})
#: Number words _number() writes as digits: "five days" and "5 days" are one quantity.
SMALL_NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")

#: A vague follow-up leans on what was said before ("How do I reset it?", "And for customers?").
FOLLOWUP = re.compile(
    r"^\s*(and|but|also|what about|how about|same)\b"
    r"|\b(it|its|it's|that|this|these|those|them|they|their|one|ones)\b",
    _F)

#: 0533 (F19, production 2026-11-15 20:31): "In one short sentence, what is a Python list?" was refused as a
#: follow-up on the word "one". Three independent review passes (11-16) showed that any rule reading "one" as a number
#: in general lets real follow-ups through ("Summarise your answer in one sentence", "In one sentence, explain the
#: code", "In one word, true or false?"), and that a list of blocked words always leaves holes. So this is an
#: ALLOW-LIST, safe by construction: "one" stops counting only when the whole question is
#:     In one [short|single|simple|brief|quick] sentence|line, what is|'s a|an …   or   … how do|can I …
#: and the rest after the comma passes B8's FOLLOWUP and BACK_REF below. Anything else keeps B8's reading ("Give me
#: one example of a closure" is a missed cache): the safe direction, a missed cache and never another
#: conversation's answer. Widening it is an owner decision, after another review.
ONE_FRAME = re.compile(
    r"^\s*in one (?:(?:short|single|simple|brief|quick) )?(?:sentence|line)\s*[,:\-—–]\s*"
    r"(?P<rest>(?:what is (?:a|an)|what's (?:a|an)|how (?:do|can) i) [a-z0-9].*)$",
    _F)
#: The fourth review pass (11-16): the rest must also NAME something specific, a capitalised word other than its
#: first ("Python", "VLAN", "Outlook"), case-sensitively; "what is a workaround?" and "how do I proceed?" lean on the
#: asker's situation. It must not end in a preposition ("what is a regex for?"), and a "how do|can I" rest needs
#: five words or more, so the verb has an object. An all-capitals rest names nothing this way: B8's reading.
_PROPER = re.compile(r"\b[A-Z][A-Za-z0-9+#.-]*")
_NOT_PROPER = frozenset({"ETA", "TL", "DR", "FAQ", "ASAP", "FYI", "OK", "I"})
_ENDS_IN_PREPOSITION = re.compile(r"\b(?:for|to|of|with|about|on|in|at|by)\W*$", _F)
#: Words that work on, point to or judge something said before. Any of them in the rest keeps it a follow-up.
BACK_REF = re.compile(
    r"\b(summari[sz]e[ds]?|summary|rewrite|rewritten|rephrase|reword|shorten|shorter|simplify|simplified|simpler"
    r"|elaborate|expand|continue|recap|translate[ds]?|redo|again|more|further|instead|too|also|above|below|earlier"
    r"|previous|before|last|same|else|other|otherwise|likewise|you|your|yours|you'?ve|you'?re|we|us|as well|so far"
    r"|the|my|our|ours|his|her|hers|he|she|him|their|theirs|mine|so|such|each|both|all|either|neither|latter|former"
    r"|here|there|next|then|u|ur|steps?|options?|answer|reply|response|output|result|following|mentioned|given"
    r"|provided|shown|listed|attached|suggested|proposed|recommended|sent|pasted|shared|wrote|gist|takeaway|tldr"
    r"|sum up|paraphrase|condense|proofread|improve[ds]?|fix|fixed|corrected|why|how so|which|compare[ds]?"
    r"|comparison|difference|differences|version|equivalent|similar|different|alternatives?|over|better|catchier"
    r"|counter\w*|rebuttal|verdict|conclusion|overview|insight|points?|idea|pros|cons|agree|disagree|true|false"
    r"|correct|incorrect|right|wrong|good|bad|accept|decline|likely|draft|case|claim|phrase|title|headline"
    r"|translation)\b",
    _F)
#: Any whitespace that is not a plain ASCII space, tab or newline (NBSP, zero-width space…): never read "one" past it.
_ODD_SPACE = re.compile(r"[^\S \t\r\n]|[\u200b-\u200d\u2060\ufeff]")


def followup_words(text: str) -> bool:
    """B8's FOLLOWUP, except for the one allow-listed shape above (0533, F19). It only ever narrows what B8 calls a
    follow-up, and only when B8's sole reason was the frame's "one"."""
    if not FOLLOWUP.search(text):
        return False
    if _ODD_SPACE.search(text):
        return True
    frame = ONE_FRAME.match(text)
    if frame is None:
        return True
    rest = frame.group("rest")
    if FOLLOWUP.search(rest) or BACK_REF.search(rest) or _ENDS_IN_PREPOSITION.search(rest):
        return True
    words = rest.split()
    if rest.isupper() or (re.match(r"how", rest, _F) and len(words) < 5):
        return True
    named = [w for w in _PROPER.findall(" ".join(words[1:]))
             if len(w.rstrip(".")) >= 2 and w.rstrip(".") not in _NOT_PROPER]   # "plan B" names nothing
    return not named


#: A refusal is never stored (§6.4). 0595 (F20, B9 re-check 2026-11-23): "I can't run \"vixjwt\" because I don't have a
#: way to execute commands…" was stored and served: the rule knew only "I can't" + have/find/answer/help. It now also
#: knows the verbs a model refuses with, "I'm unable / not able to", "I won't be able to", "apologies", and "As an AI".
#: Safe direction: a miss is the worst it can cause. Kept to plain ASCII regex with no (?:…) and no \b, so the same
#: pattern runs in Apex (B8, the Salesforce package), JavaScript (B9) and Oracle (B13); curly apostrophes are folded
#: to "'" first (refusal_text). check_apex_rules.py and B13's 06_test.sql hold the copies to this one.
REFUSAL = re.compile(
    r"^\s*(sorry|i'?m sorry|i am sorry|unfortunately|apologies|i apologi[sz]e"
    r"|i'?m (not able|unable) to|i am (not able|unable) to|i (won't|will not) be able to"
    r"|i (don't|do not|can't|cannot|won't|will not) (have|find|answer|help|run|execute|access|browse|open|see|view"
    r"|perform|provide|share|assist|complete|process|retrieve|look up|check|verify|confirm|determine)"
    r"|as an ai([^a-z]|$))",
    _F)


def refusal_text(text: Optional[str]) -> str:
    """TEXT with the right single quotation mark (U+2019, which models often write: "I can’t") folded to "'"."""
    return (text or "").replace("\u2019", "'")


def matches_refusal(text: Optional[str]) -> bool:
    """The REFUSAL pattern on refusal_text(TEXT): what every port computes."""
    return bool(REFUSAL.search(refusal_text(text)))

# ── Added server-side (§6.4): personal details. Not in B8, whose questions come from a Case. ──────────────────────

EMAIL = re.compile(r"[a-z0-9._%+-]+@[a-z0-9-]+(\.[a-z0-9-]+)+", _F)
#: A phone number: an optional +, then 9+ digits with the usual separators ("+1 (415) 555-0100", "020 7946 0018").
PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w.])", re.ASCII)
#: A card-like run: 13 to 19 digits, spaces or dashes allowed between them.
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b", re.ASCII)


def personal_details(text: str) -> Optional[str]:
    """"email", "card_number" or "phone" when TEXT carries one, else None. Run on every message of a request (a
    record-grounded template puts the record in the system message) and on the answer before it is stored (0455-a
    review, finding 5)."""
    if EMAIL.search(text):
        return "email"
    if CARD.search(text):
        return "card_number"
    m = PHONE.search(text)
    if m and sum(ch.isdigit() for ch in m.group(0)) >= 9:
        return "phone"
    return None


def router_blocks(text: str) -> Optional[str]:
    """Why the question TEXT must not be looked up or stored (a short reason), or None when the router lets it
    through: B8's record-or-now pattern, then personal details."""
    if RECORD_OR_NOW.search(text):
        return "record_or_now"
    return personal_details(text)


def _strip(digits: str) -> str:
    s = digits.lstrip("0")
    return s or "0"


def ids(text: Optional[str]) -> frozenset:
    """The identifiers in a text, normalised as B8 does: "E-42", "e42", "E 42" and "E042" are all "E42"."""
    t = PRODUCT_NAMES.sub(" ", text or "")   # 0533 (F8): "Microsoft 365" is a product; oss-0101: "2FA" a term
    out = set()
    for m in SPACED_CODE.finditer(t):
        out.add(m.group(1) + _strip(m.group(2)))
    for m in DIGIT_WORD.finditer(t):
        prefix, digits, suffix = m.group(1).upper(), m.group(2), m.group(3).upper()
        if prefix == "" and (suffix in NOT_IDS or (suffix == "" and len(digits) < 3)):
            continue
        out.add(prefix + _strip(digits) + suffix)
    return frozenset(out)


def _tidy(text: str) -> str:
    """TEXT with the characters that hide or respell a quantity made plain, for QUANTITY to read: invisible characters and
    "**" out, line ends to spaces, every wide or thin space to a no-break space, every dash to "-"."""
    s = re.sub(r"[\u00ad\u200b-\u200d\u2060\ufeff]|\*\*", "", text)
    s = re.sub(r"[\t\r\n]", " ", s)
    s = re.sub(r"[\u2000-\u200a\u202f\u3000]", "\u00a0", s)
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    for old, new in (("\u00d7", "x"), ("\u2044", "/"), ("\u00b7", "."), ("\u2019", "'"), ("\u201d", '"'), ("\u00b5", "u"),
                     ("\u03bc", "u"), ("\u00ba", "\u00b0"), ("\u02da", "\u00b0"), ("\u2103", "\u00b0c"), ("\u2109", "\u00b0f")):
        s = s.replace(old, new)
    return s


def _number(phrase: str) -> str:
    """A QUANTITY number phrase in one spelling: "1,000" and "1'000" are "1000"; "0,125" is ".125"; "1.0" is "1"; "20 to
    25" is "20-25"; "five" is "5". A spelling this does not unify ("1/2" and "½") only turns a hit away. Digits a plain
    space apart stay apart: "2 500 mg tablets" is not 2,500 mg."""
    s = re.sub(r"(^|[^0-9.,'])0,(?=[0-9])", r"\1.", phrase.lower())
    s = re.sub(r"([0-9])[,'\u00a0](?=[0-9]{3}(?![0-9]))", r"\1", s)
    s = re.sub(r"[ \u00a0]+", " ", s)
    s = re.sub(r",(?=[0-9])", ".", s)
    for i, word in enumerate(SMALL_NUMBERS):                             # before the joiners: "six 5" is not "six5"
        s = re.sub(r"(^|[^a-z])" + word + r"(?![a-z])", rf"\g<1>{i}", s)
    for word in (" up to ", " through ", " thru ", " to ", " and a ", " and ", " or "):
        s = s.replace(word, "-")
    for old, new in (("minus ", "-"), ("negative ", "-"), ("~", "-"), (" -", "-"), ("- ", "-"), (" by ", "x"), ("*", "x"),
                     (" x", "x"), ("x ", "x"), (" of", ""), (" an", ""), (" a", "")):
        s = s.replace(old, new)
    s = re.sub(r"\.0{1,2}(?![0-9.])", "", s)
    return re.sub(r"(^|[^0-9.])0+(?=[0-9.])", r"\1", s)


def _unit(word: Optional[str]) -> str:
    """The name a unit is compared under ("milligrams" is "mg", "sq ft" and "ft²" are "sq ft"), or "" for a word that is
    not one."""
    w = re.sub(r"[ .'\u00a0-]", "", (word or "").lower())

    def name(x: str) -> str:
        at = UNITS.find("|" + x + ":") if x else -1
        return "" if at < 0 else UNITS[at + len(x) + 2:UNITS.index("|", at + 1)]

    found, power = name(w), ""
    if found or len(w) < 2:
        return found
    if w[-1] in "²2³3":
        power, w = ("sq " if w[-1] in "²2" else "cu "), w[:-1]
    else:
        for start, power in (("square", "sq "), ("sq", "sq "), ("cubic", "cu "), ("cu", "cu ")):
            if w.startswith(start):
                w = w[len(start):]
                break
        else:
            return ""
    found = name(w)
    return power + found if found else ""


def _clock_time(part: str, half: bool) -> str:
    """One clock time in one spelling: "9:00" and "9.00" are "9", "9.05" is "9:5". A bare number that is no hour is "":
    am and pm (HALF) stop at 12, so "I'm 17 am I allowed" names no time. Anything else stays as written, so "nine thirty"
    is not "nine fifteen"."""
    s = re.sub(r"(:0)+$", "", re.sub(r"[.:]0?(?=[0-9])", ":", part))
    if re.match(r"(1[0-2]|[0-9])(:[0-9]{1,2}){0,2}$" if half else r"[0-2]?[0-9](:[0-9]{1,2}){0,2}$", s):
        return s
    return "" if re.match(r"[0-9]*$", part) else part


def quantities(text: Optional[str]) -> dict:
    """oss-0110: the quantities in a text, {unit: {numbers}}: "take 50 mg or 1,000 mg for 3 days" is
    {"mg": {"50", "1000"}, "day": {"3"}}. Product names are removed first, as for ids()."""
    out: dict = {}
    t = _tidy(PRODUCT_NAMES.sub(" ", text or ""))
    for m in QUANTITY.finditer(t):
        if m.group(4) is None:
            continue                                                     # a word
        # a hyphen right after a letter, a digit or a sign joins ("10%-20%"); anywhere else it is a minus
        before = t[m.start() - 1] if m.start() else " "
        minus = m.group(3) or (m.group(1) and (m.group(1) != "-" or not re.match(r"[a-z0-9%°$€£¥₹]", before, _F)))
        unit, number = _unit(m.group(5)), ("-" if minus else "") + _number(m.group(4))
        if m.group(2):
            # "$5k" is {"$": "5k"}; "usd" is "$"; "$500 am I taxed" is $500
            number, unit = number + ("" if unit in CLOCK_UNITS else unit), _unit(m.group(2))
        elif unit in ("", "inch") and CLOCK.search(m.group(4)):           # inch: the closing quote of "9:30"
            unit = "clock"
        if unit in CLOCK_UNITS:
            # "9-11 am" is 9 am and 11 am; "9 am every day" is 9 am
            for part in re.split(r"-|/|, ?", number):
                time = _clock_time(part, unit in ("am", "pm"))
                if time:
                    out.setdefault(unit, set()).add(time)
            continue
        if not unit:
            continue
        per = m.group(6).lower().replace("\u00a0", " ")
        for word in (" per ", " an ", " a ", " each ", " every ", " / ", " /", "/ "):
            per = per.replace(word, "/")
        for word in per.split("/")[1:]:
            unit += "/" + (_unit(word) or word)
        out.setdefault(unit, set()).add(number)
    return out


def answer_allowed(question: str, answer: str) -> bool:
    """B8's rule exactly: an answer may answer a question only if it names EXACTLY the question's identifiers.
    Equality, not "names nothing extra": an E42 answer that names no code must still not answer "error E24?"
    (D6 design §15, review finding 2).

    oss-0110: and, for each unit the question gives a quantity in, exactly the question's numbers. A 1,000 mg answer never
    answers "is 2,000 mg safe?", nor does one that gives no milligrams. Units the question does not use are free: "bake
    for 45 minutes at 90 °C" may answer "how long at 90°C?". This only ever refuses more than the identifiers did."""
    if ids(answer) != ids(question):
        return False
    asked = quantities(question)
    if not asked:
        return True
    given = quantities(answer)
    return all(given.get(unit) == numbers for unit, numbers in asked.items())


def is_refusal(text: Optional[str]) -> bool:
    return not (text or "").strip() or matches_refusal(text)


# ── §6.1: which requests may use the cache ───────────────────────────────────────────────────────────────────────

#: The labels (also the `x-sulci-cache` header values) for requests that never touch the cache.
MISS_FOLLOWUP = "miss-followup"
BYPASS = "bypass"

_SYSTEM_ROLES = frozenset({"system", "developer"})


@dataclass(frozen=True)
class Decision:
    """`cacheable` → look up (and maybe store) under QUERY. Otherwise LABEL is the answer's x-sulci-cache value and
    REASON says why (logged, never returned)."""
    cacheable: bool
    label: Optional[str] = None
    reason: Optional[str] = None
    query: Optional[str] = None


def message_text(content: Any) -> Optional[str]:
    """A message's text: a string, or a list of text parts joined by newlines. None when it holds anything that
    is not text (an image, audio, a file), or is not a recognised shape."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str):
                return None
            parts.append(p["text"])
        return "\n".join(parts)
    return None


def classify(body: dict, *, standalone: bool = False, in_session: bool = False) -> Decision:
    """D6 design §6.1. A request is looked up and stored only if EVERY rule holds; otherwise it is forwarded
    untouched, never looked up and never stored, under the label returned.

    BODY is OpenAI-shaped (``request_shape()`` converts an Anthropic one). oss-0086 D3: with IN_SESSION (the client
    sent a conversation id) the first-turn-by-structure rule is not applied: the session does that job (the lookup is
    blended with the conversation, and sulci 1.1.1 stores no answer after the session's first turn)."""
    if body.get("stream") is True:
        return Decision(False, BYPASS, "stream")
    if any(body.get(k) not in (None, [], {}) for k in ("tools", "functions", "tool_choice", "function_call")):
        return Decision(False, BYPASS, "tools")
    n = body.get("n")
    if n is not None and n != 1:
        return Decision(False, BYPASS, "n")
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return Decision(False, BYPASS, "unreadable")
    # A first turn, by structure: system/developer messages, then exactly one user message, last.
    if not standalone and not in_session:
        if (not messages or messages[-1].get("role") != "user"
                or any(m.get("role") not in _SYSTEM_ROLES for m in messages[:-1])):
            return Decision(False, MISS_FOLLOWUP, "not_first_turn")
    elif not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "user":
        return Decision(False, BYPASS, "last_not_user")
    text = message_text(messages[-1].get("content"))
    if text is None:
        return Decision(False, BYPASS, "not_text")
    if not text.strip():
        return Decision(False, BYPASS, "empty")
    if len(text) > MAX_QUERY_CHARS:
        return Decision(False, BYPASS, "too_long")
    # The router, then the follow-up words, in B8's order (SulciAnswerService.ask): neither is ever cached; the
    # order only decides the label.
    why = router_blocks(text)
    if why:
        return Decision(False, BYPASS, why)
    # Personal details anywhere else in the request (the system prompt of a record-grounded template, an earlier
    # message of a standalone transcript). B8's record-or-now words are NOT applied there: system prompts say
    # "currently" and "today" for reasons that have nothing to do with one person's record.
    for m in messages[:-1]:
        other = message_text(m.get("content"))
        why = personal_details(other) if other else None
        if why:
            return Decision(False, BYPASS, f"context_{why}")
    # A first turn, by its words (B8's FOLLOWUP): one user message per call arrives looking like a first turn
    # from the Open Connector, ServiceNow's transformers and memoryless clients (review finding 1).
    if not standalone and followup_words(text):   # 0533 (F19): "one" as a number is not a follow-up word
        return Decision(False, MISS_FOLLOWUP, "followup_words")
    return Decision(True, query=text)


# ── oss-0114: a call that searches the web ───────────────────────────────────────────────────────────────────────

#: Request fields that make a provider look things up: OpenAI, OpenRouter, xAI, Qwen, Perplexity.
WEB_FIELDS = ("web_search_options", "plugins", "search_parameters", "enable_search", "web_search", "search_mode",
              "search_recency_filter", "search_domain_filter")
#: Models that look things up by themselves: OpenAI's search and deep-research models, Perplexity's Sonar, OpenRouter's
#: ":online" and Groq's Compound. "research" alone is not "search": nousresearch/hermes-4 looks nothing up.
WEB_MODELS = re.compile(r"(?<!re)search|deep-?research|sonar|:online\b|(?:^|/)compound(?![a-z])", _F)
#: Tools the provider runs itself, by type or key ("web_search_preview", "openrouter:web_search", "google_search").
WEB_TOOLS = re.compile(r"(?:web|live|google|browser|(?<![a-z])x)_?search|web_?fetch", _F)
#: OpenRouter's plugins that look nothing up. One not listed counts as a search: the worst case is a missed hit.
_OFFLINE_PLUGINS = frozenset({"file-parser", "response-healing", "moderation", "context-compression"})


def _web_tool(tool: Any) -> bool:
    if hasattr(tool, "model_dump"):
        try:
            tool = tool.model_dump(exclude_none=True)
        except Exception:
            return False
    return isinstance(tool, dict) and any(
        WEB_TOOLS.search(str(x)) for x in (tool.get("type") or "", *tool) if x != "function")


def _web_field(name: str, value: Any) -> bool:
    if value is None or value is False:
        return False
    if name == "plugins" and isinstance(value, (list, tuple)):
        return any(not isinstance(p, dict) or (p.get("id") not in _OFFLINE_PLUGINS and p.get("enabled") is not False)
                   for p in value)
    if name == "search_parameters" and isinstance(value, dict):
        return value.get("mode") != "off"
    return True


def searches_the_web(model: Any = None, *params: Any) -> bool:
    """oss-0114: whether the provider looks things up on the web for this call, by the model's name, or by a field or a
    tool in one of PARAMS (request bodies or keyword arguments; an ``extra_body`` inside one is read too). Its answer is
    about now, so it is never looked up and never stored. A service that searches without the request saying so is not
    recognised: a model behind an alias or a deployment name, or a search switched on in the provider's own settings."""
    if WEB_MODELS.search(str(model or "")):
        return True
    for p in params:
        for body in (p, p.get("extra_body") if isinstance(p, dict) else None):
            if isinstance(body, dict) and (
                    any(_web_field(f, body.get(f)) for f in WEB_FIELDS)
                    or isinstance(body.get("tools"), (list, tuple)) and any(_web_tool(t) for t in body["tools"])):
                return True
    return False


# ── §6.3: the fingerprint ────────────────────────────────────────────────────────────────────────────────────────

#: Request fields an answer is reusable across. Everything else (including fields nobody has thought of yet, passed
#: through to the provider) changes the fingerprint: the worst case is a missed hit, never a wrong answer.
FINGERPRINT_IGNORED = frozenset({"temperature", "top_p", "seed", "user", "metadata", "store", "stream_options"})

#: Fields that are not the request's answer-shaping settings here: the conversation itself, the model (the proxy scopes by
#: model already, unless --share-across-models), streaming and n (such requests are never cached), the token limit
#: (every Anthropic request carries one; a 1.9.0 cache would otherwise go cold for all of them), and the tool fields
#: (a request offering tools is never cached).
_NOT_SETTINGS = frozenset({"messages", "system", "model", "stream", "n", "max_tokens", "max_completion_tokens",
                           "tools", "functions", "tool_choice", "function_call"})


def request_shape(body: Any, api: str) -> dict:
    """BODY as the OpenAI Chat Completions shape classify() reads. API is "openai" or "anthropic". An Anthropic
    Messages body's top-level ``system`` (a string, or a list of text blocks) becomes a leading system message; its
    ``tool_result`` and ``tool_use`` blocks stay non-text content, so such a message is never read as a question."""
    if not isinstance(body, dict):
        return {"messages": None}
    if api != "anthropic":
        return body
    out = {k: v for k, v in body.items() if k != "system"}
    msgs = list(body.get("messages") or []) if isinstance(body.get("messages"), list) else body.get("messages")
    system = body.get("system")
    if system not in (None, "", []):
        text = message_text(system)
        out["messages"] = [{"role": "system", "content": system if text is None else text}] + (msgs or [])
    else:
        out["messages"] = msgs
    return out


def scope_fingerprint(body: dict) -> str:
    """oss-0086 (F2): 16 hex characters over everything an answer depends on besides the question and the conversation:
    the system and developer messages, and every other request field except _NOT_SETTINGS and FINGERPRINT_IGNORED
    (``response_format``, ``stop``, ``reasoning_effort`` and any field nobody has thought of: the worst case is a missed
    hit). BODY is request_shape()'s output. Empty when there is nothing to cover, so a request with no system prompt
    and no such field keeps the scope it had in 1.9.0."""
    if not isinstance(body, dict):
        return ""
    system = [m.get("content") for m in (body.get("messages") or [])
              if isinstance(m, dict) and m.get("role") in _SYSTEM_ROLES]
    settings = {k: v for k, v in body.items() if k not in _NOT_SETTINGS and k not in FINGERPRINT_IGNORED}
    if not system and not settings:
        return ""
    canon = json.dumps({"system": system, "settings": settings}, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


# ── oss-0090 (1.12.0): how the answer ended ──────────────────────────────────────────────────────────────────────────
#: The hosted route's vocabulary is OpenAI's ``finish_reason``, and it stores only ``"stop"`` (sulci-platform
#: ``gateway/app/routes/chat.py`` ``_not_storable``). Anthropic's ``stop_reason`` is translated by its own table
#: (``gateway/app/services/chat_providers.py`` ``_STOP_REASONS``), where anything not named — ``pause_turn``, a reason
#: added later, or none at all — is ``"length"``: an answer that did not end normally is never stored.
#: ``tests/test_chat_rules_parity.py`` holds these two tables to the gateway's (``tests/fixtures/finish_reason_parity.json``).
STORED_FINISH = "stop"
ANTHROPIC_STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
                          "model_context_window_exceeded": "length", "tool_use": "tool_calls",
                          "refusal": "content_filter"}
ANTHROPIC_UNKNOWN_STOP = "length"
#: OpenAI's own values, kept as they are (the gateway does not translate them).
_OPENAI_FINISH = frozenset({"stop", "length", "content_filter", "tool_calls", "function_call"})
#: Gemini's ``FinishReason`` names (not served by the gateway; translated the same way: only STOP ended normally).
_GEMINI_FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "content_filter",
                  "BLOCKLIST": "content_filter", "PROHIBITED_CONTENT": "content_filter", "SPII": "content_filter",
                  "IMAGE_SAFETY": "content_filter", "MALFORMED_FUNCTION_CALL": "tool_calls"}
#: The response could be read and said nothing about how it ended (``finish_missing``).
FINISH_MISSING = "missing"


def normal_finish(reason: Any) -> Optional[str]:
    """oss-0090: one provider's ending in the hosted route's words. ``None`` when no reason was given (the caller did
    not say); ``FINISH_MISSING`` for an empty one; OpenAI's values unchanged; Anthropic's and Gemini's translated; any
    other value ``"length"``, as the gateway's ``_UNKNOWN_STOP``. Accepts an enum (Gemini's SDK) by its ``name``."""
    if reason is None:
        return None
    name = getattr(reason, "name", reason)
    if not isinstance(name, str):
        name = str(name)
    r = name.strip()
    if not r:
        return FINISH_MISSING
    if r == FINISH_MISSING or r in _OPENAI_FINISH:
        return r
    if r in ANTHROPIC_STOP_REASONS:
        return ANTHROPIC_STOP_REASONS[r]
    if r in _GEMINI_FINISH:
        return _GEMINI_FINISH[r]
    return ANTHROPIC_UNKNOWN_STOP


def _field(obj: Any, *names: str) -> Any:
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v is not None:
            return v
    return None


def _first(seq: Any) -> Any:
    try:
        return seq[0] if seq else None
    except (TypeError, IndexError, KeyError):
        return None


def finish_of(response: Any, api: Optional[str] = None) -> Optional[str]:
    """oss-0090: how RESPONSE ended, by ``normal_finish``. RESPONSE is a provider response, as a dict (the wire JSON)
    or an SDK object: OpenAI (``choices[0].finish_reason``), Anthropic (``stop_reason``) or Gemini
    (``candidates[0].finish_reason``); or a framework's metadata dict carrying ``finish_reason`` / ``stop_reason`` /
    ``done_reason`` (Ollama's ``stop`` / ``length``).

    With API (``"openai"`` / ``"anthropic"``, as sulci-proxy knows it) the answer is that API's, and a response that
    says nothing is ``FINISH_MISSING``, as the gateway treats it (Anthropic: ``"length"``, its unknown). Without API
    every shape is tried, and ``None`` means none was found (an adapter's wrapped LLM may report nothing at all)."""
    if response is None:
        return None if api is None else FINISH_MISSING
    if api == "anthropic":
        r = _field(response, "stop_reason")
        return ANTHROPIC_STOP_REASONS.get(r, ANTHROPIC_UNKNOWN_STOP) if isinstance(r, str) or r is None else \
            normal_finish(r)
    if api == "openai":
        r = _field(_first(_field(response, "choices")) or {}, "finish_reason")
        return FINISH_MISSING if r is None else normal_finish(r)
    for get in (lambda o: _field(_first(_field(o, "choices")) or {}, "finish_reason"),
                lambda o: _field(o, "stop_reason", "finish_reason", "finishReason", "done_reason"),
                lambda o: _field(_first(_field(o, "candidates")) or {}, "finish_reason", "finishReason")):
        try:
            r = get(response)
        except Exception:
            r = None
        if r is not None:
            return normal_finish(r)
    return None if api is None else FINISH_MISSING


def finish_blocks(finish: Optional[str]) -> Optional[str]:
    """oss-0090: why an answer that ended as FINISH (``normal_finish`` / ``finish_of``) may not be stored, or ``None``.
    ``None`` — the ending is unknown to the caller — is not a reason: the caller decides what absence means (sulci-proxy
    and the ``sulci.llm`` helpers pass ``FINISH_MISSING``; the LangChain and LlamaIndex adapters store, since many
    wrapped LLMs report nothing). Reasons read ``finish_<ending>``, as the hosted route's."""
    if finish is None or finish == STORED_FINISH:
        return None
    return f"finish_{finish}"
