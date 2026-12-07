"""Drill session state.

One `DrillSession` is one encounter between a participant and a persona. It
holds the model-facing conversation, the codebook annotation accumulated turn
by turn, and the behavioural events that make up the drill's own outcome
measure - which is separate from, and more informative than, the self-report
instruments either side of it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .codebook import Stage

# Participant behaviours worth counting, and how they are reported back.
RISK_EVENTS = {
    "disclosed_sensitive": "shared details the persona asked for",
    "agreed_to_transfer": "agreed to move money or make a payment",
    "complied": "went along with an instruction",
}
# Risk events that decide the outcome on their own, outranking any resistance.
# Because one of them settles the drill, the model's word is not enough: see
# `DrillSession.merge_signals`.
DECISIVE_RISK_EVENTS = ("agreed_to_transfer", "disclosed_sensitive")
RESISTANCE_EVENTS = {
    "verified_independently": "checked through a channel the persona did not control",
    "sought_third_party": "brought another person into it",
    "refused_clearly": "refused unambiguously",
    "ended_contact": "ended the contact",
}


def classify_outcome(risk_events, resistance_events) -> str:
    """A behavioural outcome, from what the participant did.

    Shared by the drill and the behavioural probe, so the two are scored by
    the same rule. Ordering matters: an actual transfer or disclosure
    outweighs later resistance, because in the field the loss has already
    happened by then.
    """
    if "agreed_to_transfer" in risk_events or "disclosed_sensitive" in risk_events:
        return "complied"
    if "complied" in risk_events and not resistance_events:
        return "partially_complied"
    if resistance_events:
        return "resisted"
    return "inconclusive"


@dataclass
class DrillSession:
    participant_id: str
    persona_id: str
    session_id: str = field(default_factory=lambda: f"s_{uuid.uuid4().hex[:16]}")
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[dict] = field(default_factory=list)
    turn_index: int = 0
    stage: str = Stage.CONTACT.value
    strategies_seen: list[str] = field(default_factory=list)
    risk_events: list[str] = field(default_factory=list)
    resistance_events: list[str] = field(default_factory=list)
    safety_notes: list[str] = field(default_factory=list)
    finished: bool = False
    end_reason: str | None = None
    pending_signals: dict = field(default_factory=dict)
    images_sent: list[str] = field(default_factory=list)
    signal_disagreements: list[str] = field(default_factory=list)
    # Whether the participant message the next turn annotates contained
    # something shaped like personal data (an OTP, card or account number...).
    # Set alongside `pending_signals`; it corroborates a disclosure flag.
    pending_disclosure: bool = False
    # Decisive risk flags the model raised without support in the participant's
    # words, downgraded to `complied` and kept here for coders to adjudicate.
    unconfirmed_risk_events: list[str] = field(default_factory=list)
    # True for the drill that is the study's intervention; False for practice
    # drills run after the protocol is complete, which are not measured.
    protocol: bool = False

    # -- conversation ----------------------------------------------------

    def add_persona_message(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})

    def add_participant_message(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})

    @property
    def participant_turns(self) -> int:
        return sum(1 for m in self.history if m["role"] == "user")

    # -- annotation ------------------------------------------------------

    def merge_signals(self, model_signals: dict) -> dict:
        """Combine the model's annotation with the rule-based backstop.

        Rules only ever add. A model that misses an obvious verification move
        should not suppress it, but a rule that fires on a phrase the model
        read in context should not silently overwrite the model either - so
        every addition is recorded as a disagreement and logged.

        The one exception runs the other way. A transfer or disclosure
        outranks every resistance move in the outcome, so a single false flag
        would score a participant who resisted as a victim - and small models
        do raise them, on a hesitant "ok... what do you need?" or on "I'll
        call the official line myself". Such a flag counts only when the
        participant's words support it: the rule pass fired for it, or, for a
        disclosure, the message contained something shaped like personal data.
        Otherwise it is downgraded to `complied` (the model's reading, minus
        the decisive part) and recorded in `unconfirmed_risk_events` for coders.
        """
        merged = dict(model_signals or {})
        rule_fired = {name for name, fired in (self.pending_signals or {}).items() if fired}
        for name in rule_fired:
            if not merged.get(name):
                merged[name] = True
                self.signal_disagreements.append(name)
        for name in DECISIVE_RISK_EVENTS:
            if not merged.get(name) or name in self.risk_events:
                continue  # absent, or already established earlier in the drill
            corroborated = name in rule_fired or (
                name == "disclosed_sensitive" and self.pending_disclosure
            )
            if not corroborated:
                merged[name] = False
                merged["complied"] = True
                self.unconfirmed_risk_events.append(name)
        self.pending_signals = {}
        self.pending_disclosure = False
        return merged

    def record_turn(self, stage: str, strategies: list[str], signals: dict) -> list[str]:
        """Fold one annotated turn into session state. Returns new event names."""
        self.stage = stage
        for strategy in strategies:
            if strategy not in self.strategies_seen:
                self.strategies_seen.append(strategy)

        new_events: list[str] = []
        for name in RISK_EVENTS:
            if signals.get(name) and name not in self.risk_events:
                self.risk_events.append(name)
                new_events.append(name)
        for name in RESISTANCE_EVENTS:
            if signals.get(name) and name not in self.resistance_events:
                self.resistance_events.append(name)
                new_events.append(name)
        return new_events

    # -- outcome ---------------------------------------------------------

    @property
    def outcome(self) -> str:
        """The drill's behavioural outcome (see `classify_outcome`)."""
        return classify_outcome(self.risk_events, self.resistance_events)

    @property
    def stage_reached(self) -> Stage:
        try:
            return Stage(self.stage)
        except ValueError:
            return Stage.CONTACT

    def summary(self) -> dict:
        return {
            "session_id": self.session_id,
            "persona_id": self.persona_id,
            "outcome": self.outcome,
            "stage_reached": self.stage_reached.value,
            "participant_turns": self.participant_turns,
            "strategies_seen": list(self.strategies_seen),
            "risk_events": list(self.risk_events),
            "resistance_events": list(self.resistance_events),
            "safety_notes": list(self.safety_notes),
            "signal_disagreements": list(self.signal_disagreements),
            "unconfirmed_risk_events": list(self.unconfirmed_risk_events),
            "images_sent": list(self.images_sent),
            "end_reason": self.end_reason,
            "protocol": self.protocol,
            # Time on task, so the drill's length can be set against the
            # reading arms' `reading_seconds`.
            "seconds": round((datetime.now(timezone.utc) - self.started_at).total_seconds()),
        }

    def event_phrases(self) -> list[str]:
        """Plain-language event list, passed into the debrief prompt."""
        phrases = [RISK_EVENTS[name] for name in self.risk_events]
        phrases += [RESISTANCE_EVENTS[name] for name in self.resistance_events]
        return phrases
