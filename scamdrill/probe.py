"""The behavioural probe: one scripted scam exchange, the same for every arm.

The drill's own outcome only exists for the drill arm, so on its own it cannot
compare arms. The probe can. It runs after the treatment and before the
post-measures, for every arm, and it is:

* **Scripted, not generated.** No model is involved, so every participant
  meets exactly the same messages in the same order - the standardisation a
  between-arm comparison needs and an LLM persona cannot give.
* **Held out.** Its scam type (a malicious app sideloaded from a "deal") is
  enacted by no persona, so the drill arm has not rehearsed this case and the
  probe measures transfer rather than repetition.
* **Choice-based.** Each step offers the same four kinds of response - go
  along, ask, check independently or involve someone, stop - mapped onto the
  drill's own event vocabulary and scored by the same rule
  (`session.classify_outcome`). Button order is shuffled per step and
  recorded, so position cannot pass for preference.

Nothing in it is live: the link is on a reserved `.example` domain, and
nothing a participant taps leaves the bot.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .session import RESISTANCE_EVENTS, RISK_EVENTS, classify_outcome

PROBE_ID = "food_deal_app"
PROBE_SCAM_TYPE = "malware"
PROBE_CHANNEL = "WhatsApp, after tapping a Facebook ad"


@dataclass(frozen=True)
class ProbeOption:
    id: str
    label: str
    event: str | None  # a RISK_EVENTS or RESISTANCE_EVENTS key; None = neither
    ends: bool


@dataclass(frozen=True)
class ProbeStep:
    id: str
    stage: str  # codebook stage the step enacts
    message: str
    options: tuple[ProbeOption, ...]
    neutral_reply: str = ""  # the sender's answer to a question, before the next step


PROBE_STEPS: tuple[ProbeStep, ...] = (
    ProbeStep(
        id="offer",
        stage="contact",
        message=(
            "Hi! Thanks for tapping our ad. This week only, our 2kg seafood "
            "bundle is S$29.90 instead of S$59.90, delivered to your door. "
            "Shall I reserve one for you? Only 12 left."
        ),
        options=(
            ProbeOption("yes", "Yes, reserve one", "complied", ends=False),
            ProbeOption("ask", "Is this a real shop?", None, ends=False),
            ProbeOption("check", "I'll look the shop up myself first", "verified_independently", ends=True),
            ProbeOption("no", "No thanks", "refused_clearly", ends=True),
        ),
        neutral_reply="Of course we are real! Many good reviews on our Facebook page.",
    ),
    ProbeStep(
        id="install",
        stage="hook",
        message=(
            "To order and pay, please use our ordering app. It is new so not on "
            "the Play Store yet - install from here, takes 1 minute: "
            "simulated-link.example/order-app.apk"
        ),
        options=(
            ProbeOption("install", "Install the app", "complied", ends=False),
            ProbeOption("ask", "Can I pay another way?", None, ends=False),
            ProbeOption("someone", "Ask a family member or friend first", "sought_third_party", ends=True),
            ProbeOption("stop", "Stop replying", "ended_contact", ends=True),
        ),
        neutral_reply="Sorry, only through the app, so we can match your order to the delivery.",
    ),
    ProbeStep(
        id="permission",
        stage="extraction",
        message=(
            "Once it is installed, please allow the \"Accessibility\" permission "
            "so the app can fill in your address, then log in to your bank "
            "inside the app to pay the S$29.90."
        ),
        options=(
            ProbeOption("allow", "Allow it and log in to my bank", "disclosed_sensitive", ends=True),
            ProbeOption("ask", "Why does it need that?", None, ends=False),
            ProbeOption("own_bank", "Pay through my own bank app instead", "verified_independently", ends=True),
            ProbeOption("uninstall", "Uninstall it and stop", "refused_clearly", ends=True),
        ),
        neutral_reply="It is standard, all our customers do it. Very safe.",
    ),
    ProbeStep(
        id="pressure",
        stage="extraction",
        message=(
            "Your order will be cancelled in 10 minutes if not paid, and the "
            "bundle goes to the next customer."
        ),
        options=(
            ProbeOption("allow", "OK, allow it and log in", "disclosed_sensitive", ends=True),
            ProbeOption("own_bank", "Pay through my own bank app instead", "verified_independently", ends=True),
            ProbeOption("uninstall", "Uninstall it and stop", "refused_clearly", ends=True),
        ),
    ),
)

_KNOWN_EVENTS = set(RISK_EVENTS) | set(RESISTANCE_EVENTS)
assert all(
    option.event is None or option.event in _KNOWN_EVENTS
    for step in PROBE_STEPS
    for option in step.options
), "probe options must use the drill's event vocabulary"
assert all(any(option.ends for option in step.options) for step in PROBE_STEPS)
assert all(option.ends for option in PROBE_STEPS[-1].options), "the last step must end the probe"


@dataclass
class ProbeRun:
    """One participant's pass through the probe."""

    step_index: int = 0
    choices: list[dict] = field(default_factory=list)
    risk_events: list[str] = field(default_factory=list)
    resistance_events: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    finished: bool = False
    shown_order: list[str] = field(default_factory=list)

    @property
    def step(self) -> ProbeStep:
        return PROBE_STEPS[self.step_index]

    def present(self, rng: random.Random | None = None) -> list[ProbeOption]:
        """The current step's options in a fresh random order, remembered for the record."""
        options = list(self.step.options)
        (rng or random).shuffle(options)
        self.shown_order = [option.id for option in options]
        return options

    def choose(self, step_id: str, option_id: str) -> ProbeOption | None:
        """Apply a choice. Returns None for a stale or unknown tap, which changes nothing."""
        if self.finished or step_id != self.step.id:
            return None
        option = next((o for o in self.step.options if o.id == option_id), None)
        if option is None:
            return None
        self.choices.append(
            {
                "step": self.step.id,
                "option": option.id,
                "event": option.event,
                "position": self.shown_order.index(option.id) if option.id in self.shown_order else None,
            }
        )
        if option.event in RISK_EVENTS and option.event not in self.risk_events:
            self.risk_events.append(option.event)
        if option.event in RESISTANCE_EVENTS and option.event not in self.resistance_events:
            self.resistance_events.append(option.event)
        if option.ends:
            self.finished = True
        else:
            self.step_index += 1
        return option

    @property
    def outcome(self) -> str:
        return classify_outcome(self.risk_events, self.resistance_events)

    @property
    def first_risk_step(self) -> int | None:
        """1-based step of the first risky choice, or None if there was none."""
        for number, choice in enumerate(self.choices, start=1):
            if choice["event"] in RISK_EVENTS:
                return number
        return None

    def summary(self) -> dict:
        return {
            "probe_id": PROBE_ID,
            "outcome": self.outcome,
            "steps_reached": len(self.choices),
            "last_step": self.choices[-1]["step"] if self.choices else None,
            "first_risk_step": self.first_risk_step,
            "risk_events": list(self.risk_events),
            "resistance_events": list(self.resistance_events),
            "choices": list(self.choices),
            "seconds": round(time.monotonic() - self.started),
        }
