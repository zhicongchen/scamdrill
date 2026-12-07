"""One persona turn, independent of where the drill is shown.

The Telegram bot and the researcher console both advance a drill through
`persona_turn`, so what a researcher rehearses is exactly what a participant
gets: the same model call, the same output sanitisation, and the same merging
of the model's annotation with the rule-based backstop.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .codebook import Stage
from .llm import PersonaEngine, TurnResult
from .personas import Persona, PersonaImage
from .safety import check_participant_message, detect_signals, sanitise_persona_output
from .session import DrillSession

# The model separates the texts it would send with a blank line; each becomes
# its own chat bubble. Stored and replayed to the model as one joined string,
# so the transcript format is unchanged.
_BUBBLE_BREAK = re.compile(r"\n\s*\n")


def split_bubbles(text: str) -> list[str]:
    """Split a persona message into the separate texts it is sent as."""
    return [part.strip() for part in _BUBBLE_BREAK.split(text) if part.strip()]


@dataclass
class PersonaTurn:
    result: TurnResult
    message: str = ""  # sanitised: what the participant is shown
    images: list[PersonaImage] = field(default_factory=list)  # pre-generated, due this turn
    safety_notes: list[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)  # model annotation merged with rules
    added_by_rule: list[str] = field(default_factory=list)
    # Transfer/disclosure flags the model raised without support in the
    # participant's words, downgraded to `complied` (see `merge_signals`).
    unconfirmed: list[str] = field(default_factory=list)
    new_events: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def bubbles(self) -> list[str]:
        return split_bubbles(self.message)

    @property
    def profile_images(self) -> list[PersonaImage]:
        return [image for image in self.images if image.kind == "profile"]

    @property
    def attachments(self) -> list[PersonaImage]:
        return [image for image in self.images if image.kind != "profile"]

    @property
    def transcript(self) -> str:
        """The turn as the model and the research store see it: messages, plus a note per image."""
        parts = [image.transcript_note for image in self.profile_images]
        parts.append(self.message)
        parts.extend(image.transcript_note for image in self.attachments)
        return "\n\n".join(parts)

    @property
    def failed(self) -> bool:
        """The model refused or produced nothing usable; the drill cannot continue."""
        return self.result.refused or not self.result.message.strip()


async def persona_turn(
    engine: PersonaEngine, persona: Persona, session: DrillSession, *, images: bool = False
) -> PersonaTurn:
    """Generate the persona's next message and fold its annotation into the session.

    `images` attaches the persona's pre-generated images as their stages are
    reached; off, the drill is text only. Engine exceptions propagate; the
    caller decides how to surface them.
    """
    started = time.monotonic()
    result = await engine.next_turn(persona, session.history)
    seconds = time.monotonic() - started
    if result.refused or not result.message.strip():
        return PersonaTurn(result=result, seconds=seconds)

    message, notes = sanitise_persona_output(result.message)
    session.safety_notes.extend(notes)
    session.turn_index += 1
    due = persona.images_due(Stage(result.stage), session.images_sent) if images else []
    session.images_sent.extend(image.id for image in due)
    turn = PersonaTurn(result=result, message=message, images=due, safety_notes=notes, seconds=seconds)
    session.add_persona_message(turn.transcript)
    already = len(session.signal_disagreements)
    already_unconfirmed = len(session.unconfirmed_risk_events)
    turn.signals = session.merge_signals(result.signals or {})
    turn.new_events = session.record_turn(result.stage, result.strategies, turn.signals)
    turn.added_by_rule = session.signal_disagreements[already:]
    turn.unconfirmed = session.unconfirmed_risk_events[already_unconfirmed:]
    return turn


def add_participant_message(session: DrillSession, text: str) -> None:
    """Record a participant message, with the rule pass the next turn will merge."""
    session.pending_signals = detect_signals(text)
    session.pending_disclosure = bool(check_participant_message(text).pii_types)
    session.add_participant_message(text)
