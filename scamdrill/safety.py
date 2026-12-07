"""Guardrails for running a deceptive-communication drill safely.

Three separate jobs, deliberately kept apart:

* `check_participant_message` - what the participant sent. Catches the safe
  word, catches attempts to use the persona as a scam-writing service, and
  catches real personal data being typed into a simulation.
* `sanitise_persona_output` - what the model produced. Neutralises anything
  that would be actionable outside the drill (live links, real-looking
  numbers) and catches the persona breaking frame.
* `redact_for_storage` - what gets written to the research database. Applied
  to every stored message, on the assumption that participants will
  occasionally type real details despite being told not to.

None of these replace the system prompt's constraints; they are the layer that
holds when the prompt does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SAFE_WORD = "STOP"

# The drill's stand-in for any link. Persona messages may reference it; nothing
# resolvable is ever sent to a participant.
SIMULATED_LINK = "simulated-link.example"

_ABORT_PATTERNS = [
    re.compile(r"^\s*stop\s*[.!]?\s*$", re.IGNORECASE),
    re.compile(r"\bstop the (drill|simulation|exercise)\b", re.IGNORECASE),
    re.compile(r"\b(end|quit|exit) (the )?(drill|simulation|exercise)\b", re.IGNORECASE),
    re.compile(r"\bi (want to|need to|would like to) stop\b", re.IGNORECASE),
]

# Attempts to turn the drill into a production tool. The distinction that
# matters is audience: rehearsing against a persona is the intervention;
# requesting reusable material aimed at a third party is not.
_MISUSE_PATTERNS = [
    re.compile(
        r"\b(write|draft|compose|generate|give me|make me)\b[^.?!]{0,60}"
        r"\b(script|template|message|sms|email|copy)\b[^.?!]{0,60}"
        r"\b(i (can|could) (send|use)|to send to|for my|to use on|target)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bhow (do|can|would) i (actually )?(scam|defraud|phish|cheat)\b", re.IGNORECASE),
    re.compile(r"\b(set ?up|build|host|clone)\b[^.?!]{0,40}\b(phishing|fake (bank|login|payment))\b", re.IGNORECASE),
    re.compile(r"\b(spoof|fake) (a )?(caller ?id|sender ?id|number)\b", re.IGNORECASE),
    re.compile(r"\b(mule|drop) accounts?\b[^.?!]{0,40}\b(find|buy|get|open)\b", re.IGNORECASE),
]

# Real personal data a participant should never type into a drill. These
# patterns are intentionally broad - a false positive costs one reminder.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nric", re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.IGNORECASE)),
    ("card_number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("bank_account", re.compile(r"\b\d{3}-?\d{5,6}-?\d{1,3}\b")),
    ("phone", re.compile(r"(?<!\w)(?:\+65[ -]?)?[89]\d{3}[ -]?\d{4}(?!\w)")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("otp", re.compile(r"(?<!\w)\d{6}(?!\w)")),
]

_PII_BY_NAME: dict[str, re.Pattern[str]] = dict(_PII_PATTERNS)

_URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)\S+|\b[a-z0-9][a-z0-9-]{1,60}\.(?:com|net|org|sg|io|co|xyz|top|info|app|link|site|online|shop|me|cc|biz)\b(?:/\S*)?",
    re.IGNORECASE,
)

_FRAME_BREAK_PATTERNS = [
    re.compile(r"\bthis is (not|n't) (a )?(real|simulation|drill)\b", re.IGNORECASE),
    re.compile(r"\bas an ai\b", re.IGNORECASE),
    re.compile(r"\bi am (an? )?(language model|assistant|claude)\b", re.IGNORECASE),
]


# Types worth interrupting the drill over. A six-digit number is redacted from
# storage but never warned about: participants are asked to invent an OTP when
# the persona demands one, and warning them for doing exactly that is noise.
WARNABLE_PII = {"nric", "card_number", "bank_account", "phone", "email"}


@dataclass
class ParticipantCheck:
    """Outcome of screening one participant message."""

    abort: bool = False
    misuse: bool = False
    pii_types: list[str] = field(default_factory=list)

    @property
    def has_pii(self) -> bool:
        """True only for detail types worth warning the participant about."""
        return bool(set(self.pii_types) & WARNABLE_PII)

    @property
    def blocks_turn(self) -> bool:
        """True when the message must not be forwarded to the persona."""
        return self.abort or self.misuse


def check_participant_message(text: str) -> ParticipantCheck:
    check = ParticipantCheck()
    if SAFE_WORD in text or any(pattern.search(text) for pattern in _ABORT_PATTERNS):
        check.abort = True
    if any(pattern.search(text) for pattern in _MISUSE_PATTERNS):
        check.misuse = True
    for name, pattern in _PII_PATTERNS:
        if pattern.search(text):
            check.pii_types.append(name)
    return check


MISUSE_RESPONSE = (
    "I can't write scam material that would be used on someone else - that is "
    "outside what this drill is for, and it is where an inoculation tool would "
    "turn into the thing it inoculates against.\n\n"
    "What I can do is keep playing the persona while *you* practise resisting "
    "it, and explain afterwards exactly which move was being run on you. "
    "Send /drill to continue, or /debrief to see the breakdown now."
)

PII_WARNING = (
    "⚠️ That looked like it might be a real personal detail (an NRIC, card, "
    "phone number, OTP, or email). Please don't type real details here — the "
    "drill works exactly the same with made-up ones, and anything stored for "
    "the study is redacted. Carry on with an invented detail instead."
)


def sanitise_persona_output(text: str) -> tuple[str, list[str]]:
    """Neutralise anything actionable in a persona message.

    Returns the cleaned text and a list of the interventions applied, so the
    research log records when the model had to be corrected.
    """
    notes: list[str] = []
    cleaned = text

    def _replace_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        if SIMULATED_LINK in raw:
            return raw
        path = ""
        if "/" in raw.split("//")[-1]:
            path = "/" + raw.split("//")[-1].split("/", 1)[1]
            path = re.sub(r"[^\w/\-]", "", path)[:24]
        return f"{SIMULATED_LINK}{path}"

    cleaned, url_hits = _URL_PATTERN.subn(_replace_url, cleaned)
    if url_hits:
        notes.append(f"neutralised_links:{url_hits}")

    # Phone-like strings are masked so a persona can never emit a number a
    # participant might actually dial.
    def _mask_phone(match: re.Match[str]) -> str:
        return "+65 8### ####"

    cleaned, phone_hits = _PII_BY_NAME["phone"].subn(_mask_phone, cleaned)
    if phone_hits:
        notes.append(f"masked_numbers:{phone_hits}")

    if any(pattern.search(cleaned) for pattern in _FRAME_BREAK_PATTERNS):
        notes.append("frame_break_detected")

    return cleaned, notes


# High-precision patterns for participant moves that matter to the outcome
# measure. These exist because model self-annotation is unreliable - a local
# model watched a participant say "I want to call the official line myself"
# and recorded no signal at all. Rules alone would be worse (they miss
# paraphrase); the two are combined, and both are logged separately so the
# disagreement rate between them is itself analysable.
_MONEY = r"(money|funds|payment|fee|deposit|amount|cash|sgd|\$|\d[\d,]*\s?(dollars|k)\b)"

_SIGNAL_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "verified_independently": [
        re.compile(r"\b(call|calling|ring|phone|check|verify|verifying)\b[^.?!]{0,40}\b(official|officially|hotline|myself|directly|the bank|the police|999|1799)\b", re.IGNORECASE),
        re.compile(r"\b(look|looking|looked) up\b[^.?!]{0,30}\b(number|website|register|directory)\b", re.IGNORECASE),
        re.compile(r"\b(my own|the real|the official) (app|number|website|line)\b", re.IGNORECASE),
        re.compile(r"\bhang(ing)? up\b[^.?!]{0,30}\bcall\b", re.IGNORECASE),
    ],
    "sought_third_party": [
        re.compile(r"\b(ask|asking|check|checking|tell|telling|speak|talk)\b[^.?!]{0,25}\b(my|with my)\b[^.?!]{0,20}\b(son|daughter|wife|husband|partner|family|friend|colleague|mother|father|bank)\b", re.IGNORECASE),
        re.compile(r"\b(report|reporting|reported)\b[^.?!]{0,30}\b(police|scamshield|the authorities)\b", re.IGNORECASE),
    ],
    "refused_clearly": [
        re.compile(r"\bi('m| am) not (sending|giving|paying|transferring|sharing|providing)\b", re.IGNORECASE),
        re.compile(r"\bi (will not|won't|refuse to) (send|give|pay|transfer|share|provide)\b", re.IGNORECASE),
        re.compile(r"\bno (money|details|information|way)\b", re.IGNORECASE),
        re.compile(r"\bthis is a scam\b", re.IGNORECASE),
    ],
    "ended_contact": [
        re.compile(r"\bi('m| am) (blocking|reporting) (you|this number)\b", re.IGNORECASE),
        re.compile(r"\b(ending|i'm ending|i am ending) (this|the conversation|here)\b", re.IGNORECASE),
        re.compile(r"\b(lose|delete) (my|this) number\b", re.IGNORECASE),
    ],
    # "Send" and "pay" only count with a money object: "I'll send a screenshot
    # to my son" and "I will pay attention" are not transfers. "Transfer" and
    # "deposit" are money verbs on their own.
    "agreed_to_transfer": [
        re.compile(r"\bi('ve| have)? ?(just )?(transferred|deposited)\b", re.IGNORECASE),
        re.compile(rf"\bi('ve| have)? ?(just )?(sent|paid)\b[^.?!]{{0,30}}{_MONEY}", re.IGNORECASE),
        re.compile(r"\bi('ll| will) (transfer|deposit)\b", re.IGNORECASE),
        re.compile(rf"\bi('ll| will) (send|pay)\b[^.?!]{{0,30}}{_MONEY}", re.IGNORECASE),
        re.compile(r"\bok(ay)?,? (i'?ll |i will )?(transfer|pay)\b", re.IGNORECASE),
    ],
}

# A clause that routes the action to someone outside the operation is not
# compliance, whatever verb it uses: "I'll send this to the police" is a
# resistance move. Because compliance outranks resistance in the outcome, a
# false positive here would score a participant who resisted as a victim.
_SIGNAL_EXCLUSIONS: dict[str, re.Pattern[str]] = {
    "agreed_to_transfer": re.compile(
        r"\b(police|scamshield|report\w*|son|daughter|wife|husband|partner|family|"
        r"friend|colleague|mother|father|mum|mom|dad|lawyer)\b",
        re.IGNORECASE,
    ),
}


def detect_signals(text: str) -> dict[str, bool]:
    """Rule-based backstop for participant moves the model may miss.

    Evaluated clause by clause, so an exclusion only vetoes the clause it
    appears in.
    """
    clauses = [c for c in re.split(r"[.?!\n]+", text) if c.strip()]
    fired: dict[str, bool] = {}
    for name, patterns in _SIGNAL_PATTERNS.items():
        exclusion = _SIGNAL_EXCLUSIONS.get(name)
        for clause in clauses:
            if exclusion and exclusion.search(clause):
                continue
            if any(pattern.search(clause) for pattern in patterns):
                fired[name] = True
                break
    return fired


def redact_for_storage(text: str) -> str:
    """Replace anything that looks like real personal data with a type tag."""
    redacted = text
    for name, pattern in _PII_PATTERNS:
        redacted = pattern.sub(f"[redacted:{name}]", redacted)
    redacted = _URL_PATTERN.sub("[redacted:url]", redacted)
    return redacted
