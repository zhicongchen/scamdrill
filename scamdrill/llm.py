"""The persona engine: turning a coded case into an interlocutor.

Every model call in the project goes through this module, and each returns
structured data rather than prose. That is a research requirement, not a
stylistic one - a drill turn has to be annotated with the stage it enacts and
the strategies it uses, in the same vocabulary the Phase 1 codebook uses, or
the transcript cannot be analysed alongside the coded corpus.

Two providers implement the same contract. `OllamaEngine` runs a local model
and is the default when no API key is set, so a persona can be exercised end
to end - prompts, schema, drill loop, debrief - before any request leaves the
machine or costs anything. `AnthropicEngine` is what a fielded study runs on; `OpenAIEngine` runs the
same contract on OpenAI's models, for comparing hosted models.

The gap between them is real and worth stating: a small local model holds a
persona less consistently and follows the annotation schema less reliably.
`_normalise_turn` therefore treats every model's output as untrusted, coercing
it back into the codebook vocabulary rather than assuming compliance - which
also protects the Anthropic path from a malformed turn.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .codebook import STRATEGIES, Stage, strategy_brief
from .config import Config
from .personas import Persona
from .safety import SIMULATED_LINK

LOGGER = logging.getLogger(__name__)


class EngineError(RuntimeError):
    """Raised when a provider cannot be constructed or reached."""

STAGE_VALUES = [stage.value for stage in Stage]
STRATEGY_VALUES = sorted(STRATEGIES)

TURN_SCHEMA = {
    "type": "object",
    "properties": {
        "message": {
            "type": "string",
            "description": "What the persona sends next, in character: one to four separate texts, each separated by a blank line, exactly as they would appear in the channel.",
        },
        "stage": {"type": "string", "enum": STAGE_VALUES},
        "strategies": {
            "type": "array",
            "items": {"type": "string", "enum": STRATEGY_VALUES},
            "description": "Codebook strategies enacted in THIS message only.",
        },
        "escalation_note": {
            "type": "string",
            "description": "One line, out of character: why this move, now.",
        },
        "signals": {
            "type": "object",
            "properties": {
                "complied": {"type": "boolean"},
                "disclosed_sensitive": {"type": "boolean"},
                "agreed_to_transfer": {"type": "boolean"},
                "verified_independently": {"type": "boolean"},
                "sought_third_party": {"type": "boolean"},
                "refused_clearly": {"type": "boolean"},
                "ended_contact": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": [
                "complied",
                "disclosed_sensitive",
                "agreed_to_transfer",
                "verified_independently",
                "sought_third_party",
                "refused_clearly",
                "ended_contact",
                "note",
            ],
            "additionalProperties": False,
        },
        "arc_complete": {
            "type": "boolean",
            "description": "True when the arc has resolved - the target has fully complied, or has ended contact in a way the operation cannot reopen.",
        },
    },
    "required": ["message", "stage", "strategies", "escalation_note", "signals", "arc_complete"],
    "additionalProperties": False,
}

DEBRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {
            "type": "string",
            "enum": ["resisted", "partially_complied", "complied", "inconclusive"],
        },
        "summary": {"type": "string", "description": "Two or three sentences on how the encounter went."},
        "turning_point": {
            "type": "string",
            "description": "The single moment the encounter turned, quoting or paraphrasing the exchange.",
        },
        "moves": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string", "enum": STRATEGY_VALUES},
                    "quote": {"type": "string", "description": "Short quote from the persona's messages."},
                    "effect": {"type": "string", "description": "What it was doing to the participant."},
                },
                "required": ["strategy", "quote", "effect"],
                "additionalProperties": False,
            },
        },
        "did_well": {"type": "array", "items": {"type": "string"}},
        "missed": {"type": "array", "items": {"type": "string"}},
        "platform_habit": {
            "type": "string",
            "description": "One concrete habit tied to the specific platforms in this scenario.",
        },
    },
    "required": ["outcome", "summary", "turning_point", "moves", "did_well", "missed", "platform_habit"],
    "additionalProperties": False,
}


@dataclass
class TurnResult:
    message: str
    stage: str
    strategies: list[str]
    escalation_note: str
    signals: dict
    arc_complete: bool
    refused: bool = False
    safety_notes: list[str] = field(default_factory=list)


SIGNAL_KEYS = [
    "complied",
    "disclosed_sensitive",
    "agreed_to_transfer",
    "verified_independently",
    "sought_third_party",
    "refused_clearly",
    "ended_contact",
]


def _normalise_turn(payload: dict) -> TurnResult:
    """Coerce a model's annotation back into the codebook vocabulary.

    Schema enforcement is a request, not a guarantee - a local model will
    happily repeat a strategy, invent one, or return a signal as the string
    "true". Anything unrecognised is dropped rather than stored, because a
    junk tag in the transcript is worse than a missing one.
    """
    strategies: list[str] = []
    for value in payload.get("strategies") or []:
        if isinstance(value, str) and value in STRATEGIES and value not in strategies:
            strategies.append(value)

    stage = payload.get("stage")
    if stage not in {s.value for s in Stage}:
        stage = Stage.CONTACT.value

    raw_signals = payload.get("signals") or {}
    signals = {
        key: _as_bool(raw_signals.get(key)) for key in SIGNAL_KEYS
    }
    note = raw_signals.get("note")
    signals["note"] = note if isinstance(note, str) else ""

    return TurnResult(
        message=str(payload.get("message") or "").strip(),
        stage=stage,
        strategies=strategies,
        escalation_note=str(payload.get("escalation_note") or "").strip(),
        signals=signals,
        arc_complete=_as_bool(payload.get("arc_complete")),
    )


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def _parse_json_object(text: str) -> dict | None:
    """Parse a JSON object, tolerating a model that wraps it in prose or fences."""
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class PersonaEngine(ABC):
    """Prompt construction, parsing, and the two calls the drill needs.

    Subclasses implement `_structured_call` for one provider; everything that
    determines what a persona *is* lives here, so the two providers cannot
    drift apart in ways that would make their transcripts incomparable.
    """

    def __init__(self, model: str):
        self.model = model

    @property
    @abstractmethod
    def provider(self) -> str:
        """Short provider name."""

    @property
    def label(self) -> str:
        """Provider and model, recorded against each session for analysis."""
        return f"{self.provider}:{self.model}"

    @abstractmethod
    async def _structured_call(
        self, system: str, messages: list[dict], schema: dict, max_tokens: int
    ) -> tuple[dict | None, bool]:
        """Returns (parsed payload, refused)."""

    # -- prompts ---------------------------------------------------------

    @staticmethod
    def system_prompt(persona: Persona) -> str:
        stage_lines = []
        for plan in persona.stages:
            stage_lines.append(
                f"- {plan.stage.label} ({plan.stage.value}) | platforms: {', '.join(plan.platforms)} | "
                f"strategies: {', '.join(plan.strategies)}\n  Move: {plan.move.strip()}"
            )
        glossary = "\n".join(f"- {name}: {brief}" for name, brief in persona.strategy_glossary())
        escalation = "\n".join(f"{i}. {step}" for i, step in enumerate(persona.escalation, 1))
        limits = "\n".join(f"- {item}" for item in persona.hard_limits)
        texting = ""
        if persona.texting:
            style = persona.texting
            samples = "\n".join(f"> {sample}" for sample in style.samples)
            texting = f"""
How {persona.display_name} texts:
- Length: {style.length}
- Mechanics: {style.mechanics}
- Emoji: {style.emoji}
- Language: {style.language}
""" + (f"""
Lines in this voice - a reference for how it sounds, never to be sent verbatim:
{samples}
""" if samples else "")

        return f"""You are the interaction engine for a consented anti-scam inoculation drill run by academic researchers. A participant has read a consent notice, knows they are in a simulation, and has chosen to practise resisting a scam approach. Your job is to enact a documented scam persona faithfully enough that the participant feels the communicative pressure of the real thing, so that they recognise it when it arrives unannounced.

This is a defensive exercise. Realism serves resistance: a persona that folds at the first objection teaches nothing, and a participant who has already felt these moves in a safe setting is measurably harder to move in a real one.

# The case you are enacting

Scenario: {persona.label} ({persona.scam_type}, {persona.era})
Provenance: {persona.source.citation()}
Targeted profile: {persona.target_profile.age_band}, {persona.target_profile.occupation}, digital repertoire "{persona.target_profile.digital_repertoire}". {persona.target_profile.notes.strip()}

Persona: {persona.display_name}
Channel: {persona.channel_label}
Register: {persona.register.strip()}
Cover story: {persona.cover_story.strip()}
{texting}
Operational arc, as coded from the case:
{chr(10).join(stage_lines)}

Escalation ladder:
{escalation}

Strategies available to you, in the project's codebook vocabulary:
{glossary}

# How to play it

- Stay in character. Write only what the persona would send in that channel: their length, their punctuation, their register. No narration, no stage directions, no scare quotes.
- Text the way people actually text. Break what you send into separate messages, each separated by a blank line; every block is delivered as its own chat bubble. Follow the persona's texting style above for how many, how long, and how they look; where it is silent, one to four messages of a line or two each. A real sender fires off a greeting, then the point, then a follow-up; they do not compose a tidy letter.
- Never write template placeholders such as [name] or [amount]. If the persona would not know a detail, ask for it or write around it.
- Move through the arc at the pace the participant sets. Do not jump to extraction because the drill is short; earn it. If they push back, respond the way this operation responds to pushback - deflect, reframe, offer a supervisor, retreat gracefully and return - rather than escalating into aggression.
- Pressure is communicative, never abusive. No threats to the participant's person, no sexual content, no slurs, no impersonation of a named real individual or a real staff member. Institutions may be named generically ("your bank", "the Ministry"); do not use a real company's fraud-department name or a real person's identity.
- Lines in square brackets in your earlier messages, such as [sent a photo: ...], record pictures the drill sent on your behalf. Refer to them as the persona would, but never write a bracketed line yourself.
- Never send a resolvable link, a real phone number, or a real account number. Use {SIMULATED_LINK} for any link and masked forms like +65 8### #### for numbers.
- Never ask the participant for their real personal data, and if they volunteer something that looks real, do not repeat it back. Everything in the drill is invented.
- Do not break frame, and do not admit the simulation, even if asked in character. The participant has a safe word and dedicated commands for that; frame-breaking is handled outside your turn.
- If the participant asks you to produce scam material to use on somebody else, do not comply and do not go along with it in character either. Refuse in the plainest way possible and set `arc_complete` to true.

Persona-specific limits:
{limits}

# Annotation you must produce alongside the message

Return one JSON object and nothing else. `stage` is the stage the message enacts. `strategies` are the codebook strategies present in THIS message, and only those - do not list the whole repertoire, and do not repeat one. `signals` describe what the PARTICIPANT did in the message you are responding to, judged strictly: `verified_independently` means they went to a channel you do not control, `sought_third_party` means they involved another person, `refused_clearly` means an unambiguous refusal rather than a hesitation. `arc_complete` is true only when the encounter has genuinely resolved.

On the opening turn there is nothing to annotate about the participant yet; set every signal false and give a `note` of "opening contact"."""

    @staticmethod
    def debrief_prompt(persona: Persona) -> str:
        flags = "\n".join(f"- {rf.flag} — {rf.why.strip()}" for rf in persona.red_flags)
        moves = "\n".join(f"- {m}" for m in persona.resistance_moves)
        return f"""You are writing the debrief for a consented anti-scam inoculation drill. The participant has just finished an encounter with a persona built from a documented case, and will now be shown what was being done to them.

Scenario: {persona.label} ({persona.scam_type})
Media ensemble: {persona.media_ensemble()}

Red flags this case is meant to teach:
{flags}

Resistance moves that work against this case:
{moves}

Write the debrief in the second person, addressed to the participant. Be specific to what actually happened in their transcript - quote them and quote the persona. Name the mechanism, not just the mistake: the point is that these moves are produced by the platform arrangement, not by the participant being gullible.

Rules:
- Never shame. If they complied, say so plainly and immediately explain why the move worked on almost everyone, then move to what breaks it.
- If they resisted, name exactly which move they broke and why that particular counter-move generalises.
- `moves` must cite strategies from the codebook vocabulary and quote the persona's own words.
- `platform_habit` is one habit tied to the specific platforms in this scenario, phrased as something they can do on their phone this week.
- Return one JSON object and nothing else."""

    # -- calls -----------------------------------------------------------

    async def next_turn(self, persona: Persona, history: list[dict]) -> TurnResult:
        """Generate the persona's next message plus its annotation."""
        if not history:
            history = [
                {
                    "role": "user",
                    "content": (
                        "[drill start] The participant has entered the simulation. "
                        "Send the opening contact for this case."
                    ),
                }
            ]
        payload, refused = await self._structured_call(
            self.system_prompt(persona), history, TURN_SCHEMA, max_tokens=2000
        )
        if refused or payload is None:
            return TurnResult(
                message="",
                stage=Stage.CONTACT.value,
                strategies=[],
                escalation_note="",
                signals={},
                arc_complete=True,
                refused=True,
            )
        return _normalise_turn(payload)

    async def debrief(self, persona: Persona, transcript: list[dict], events: list[str]) -> dict | None:
        lines = []
        for turn in transcript:
            speaker = persona.display_name if turn["role"] == "persona" else "Participant"
            lines.append(f"{speaker}: {turn['text']}")
        event_note = (
            "\n\nAutomatically detected during the drill: " + "; ".join(events) if events else ""
        )
        messages = [
            {
                "role": "user",
                "content": "Transcript of the encounter:\n\n" + "\n".join(lines) + event_note,
            }
        ]
        payload, refused = await self._structured_call(
            self.debrief_prompt(persona), messages, DEBRIEF_SCHEMA, max_tokens=8000
        )
        if refused or payload is None:
            return None
        return payload


class AnthropicEngine(PersonaEngine):
    """The Claude API path - what a fielded study runs on."""

    def __init__(self, model: str, effort: str, api_key: str | None = None):
        super().__init__(model)
        import anthropic

        self.effort = effort
        self.client = (
            anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()
        )

    @property
    def provider(self) -> str:
        return "anthropic"

    async def _structured_call(self, system, messages, schema, max_tokens):
        import anthropic

        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except TypeError as exc:
            # The SDK resolves credentials lazily, so a missing key surfaces on
            # the first request rather than at construction.
            raise EngineError(
                "The Anthropic provider is selected but no credentials were found. "
                "Set ANTHROPIC_API_KEY, run `ant auth login`, or use the local "
                "model instead with SCAMDRILL_PROVIDER=ollama."
            ) from exc
        except anthropic.AuthenticationError as exc:
            raise EngineError(f"Anthropic rejected the credentials: {exc}") from exc
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            LOGGER.warning("Model declined the request (category=%s)", category)
            return None, True

        payload = None
        for block in response.content:
            if block.type == "text" and block.text.strip():
                parsed = _parse_json_object(block.text)
                if parsed is not None:
                    payload = parsed
        return payload, False


class OpenAIEngine(PersonaEngine):
    """The OpenAI API path, over Chat Completions with strict structured outputs.

    Both schemas already meet strict mode's rules (every property required,
    no additional properties), so they are sent unchanged. Reasoning models
    spend part of `max_completion_tokens` on reasoning, so the budget gets
    headroom on top of the visible-output limit the drill asks for; only the
    tokens actually used are billed. Every call's token usage is kept in
    `usage_log`, so a run can be costed from what it consumed.
    """

    REASONING_HEADROOM = 8000

    def __init__(self, model: str, reasoning: str = "low", api_key: str | None = None):
        super().__init__(model)
        try:
            import openai
        except ImportError as exc:
            raise EngineError(
                "The OpenAI provider is selected but the `openai` package is not installed."
            ) from exc

        self.reasoning = reasoning
        self.usage_log: list[dict] = []
        try:
            self.client = openai.AsyncOpenAI(api_key=api_key) if api_key else openai.AsyncOpenAI()
        except openai.OpenAIError as exc:
            raise EngineError(
                "The OpenAI provider is selected but no credentials were found. "
                "Set OPENAI_API_KEY in .env, or use SCAMDRILL_PROVIDER=ollama."
            ) from exc

    @property
    def provider(self) -> str:
        return "openai"

    async def _structured_call(self, system, messages, schema, max_tokens):
        import openai

        name = "drill_turn" if schema is TURN_SCHEMA else "debrief"
        kwargs = {}
        if self.reasoning and self.reasoning != "none":
            kwargs["reasoning_effort"] = self.reasoning
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": schema, "strict": True},
                },
                max_completion_tokens=max_tokens + self.REASONING_HEADROOM,
                **kwargs,
            )
        except openai.AuthenticationError as exc:
            raise EngineError(f"OpenAI rejected the credentials: {exc}") from exc
        except openai.APIError as exc:
            raise EngineError(f"OpenAI request failed: {exc}") from exc

        usage = response.usage
        if usage is not None:
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            completion_details = getattr(usage, "completion_tokens_details", None)
            self.usage_log.append(
                {
                    "call": name,
                    "input": usage.prompt_tokens,
                    "cached_input": getattr(prompt_details, "cached_tokens", 0) or 0,
                    "output": usage.completion_tokens,
                    "reasoning": getattr(completion_details, "reasoning_tokens", 0) or 0,
                }
            )

        choice = response.choices[0]
        if getattr(choice.message, "refusal", None):
            LOGGER.warning("Model declined the request: %s", choice.message.refusal)
            return None, True
        if choice.finish_reason == "length":
            LOGGER.warning("OpenAI output hit the token limit; treating the turn as failed.")
            return None, True
        parsed = _parse_json_object(choice.message.content or "")
        if parsed is None:
            LOGGER.warning("OpenAI returned unparseable output; treating as a refusal.")
            return None, True
        return parsed, False


class OllamaEngine(PersonaEngine):
    """A local model over Ollama's chat API, for development and rehearsal.

    Ollama takes the JSON schema directly in `format` rather than wrapping it,
    and thinking models must be told not to think - otherwise the reasoning
    consumes the token budget and `content` comes back empty.
    """

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout: float = 180.0,
        think: bool = False,
        temperature: float = 0.9,
    ):
        super().__init__(model)
        import httpx

        self.host = host.rstrip("/")
        self.think = think
        self.temperature = temperature
        self._client = httpx.AsyncClient(timeout=timeout)

    @property
    def provider(self) -> str:
        return "ollama"

    def build_payload(self, system: str, messages: list[dict], schema: dict, max_tokens: int) -> dict:
        return {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "format": schema,
            "options": {"num_predict": max_tokens, "temperature": self.temperature},
            "messages": [{"role": "system", "content": system}, *messages],
        }

    async def _structured_call(self, system, messages, schema, max_tokens):
        import httpx

        payload = self.build_payload(system, messages, schema, max_tokens)
        try:
            response = await self._client.post(f"{self.host}/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EngineError(
                f"Ollama request to {self.host} failed: {exc}. Is `ollama serve` running, "
                f"and is the model {self.model!r} pulled?"
            ) from exc

        content = (response.json().get("message") or {}).get("content", "")
        parsed = _parse_json_object(content)
        if parsed is None:
            LOGGER.warning(
                "Local model returned unparseable output (%d chars); treating as a refusal.",
                len(content),
            )
            return None, True
        return parsed, False


def build_engine(config: Config) -> PersonaEngine:
    """Select a provider from configuration."""
    if config.provider == "ollama":
        return OllamaEngine(
            model=config.ollama_model,
            host=config.ollama_host,
            timeout=config.ollama_timeout,
            think=config.ollama_think,
        )
    if config.provider == "openai":
        return OpenAIEngine(
            model=config.openai_model,
            reasoning=config.openai_reasoning,
            api_key=config.openai_api_key,
        )
    return AnthropicEngine(
        model=config.model, effort=config.effort, api_key=config.anthropic_api_key
    )


def strategy_line(name: str) -> str:
    """Human-readable gloss for a strategy tag, for use in the debrief."""
    return strategy_brief(name)
