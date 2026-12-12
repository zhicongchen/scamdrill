"""Runtime configuration for the anti-scam drill bot.

Everything the deployment needs to vary between a local pilot and a fielded
study lives here, so no operational constant is buried in handler code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TURNS = 14

# Local-model defaults. Any instruct model that honours Ollama's `format`
# schema will do; change SCAMDRILL_OLLAMA_MODEL to whatever you have pulled.
DEFAULT_OLLAMA_MODEL = "gemma4:12b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_TIMEOUT = 180.0

# OpenAI defaults (provider = openai). Reasoning effort is passed through as
# `reasoning_effort`; "none" sends nothing, for models that do not reason.
DEFAULT_OPENAI_MODEL = "gpt-6.2-sol"
DEFAULT_OPENAI_REASONING = "low"

PROVIDERS = ("anthropic", "ollama", "openai")

# Study arms. `drill` is the intervention; `awareness` delivers the same case
# material as reading, which is the comparison the framework turns on
# (knowing about a scam vs. having felt its communicative pressure);
# `control` reads unrelated material, for the testing effect alone.
ARMS = ("drill", "awareness", "control")
DEFAULT_ARMS = ARMS

# How the case arms get their case. `balanced` assigns the least-used case at
# consent (the RQ3 trial). `congruence` waits for the participant's age band
# and randomises them to a case aimed at their own band or at the furthest
# one (the RQ2 experiment); see Store.assign_case.
CASE_ASSIGNMENTS = ("balanced", "congruence")

# Shown in the consent notice as the people to contact.
DEFAULT_STUDY_CONTACT = (
    "Zhicong Chen (Principal Investigator, zcchen@nus.edu.sg) and Natalie Pang "
    "(Co-Investigator, natalie.pang@nus.edu.sg), Department of Communications "
    "and New Media, National University of Singapore"
)

# Persona images (data/images/personas/) belong to the study's second phase.
# Until then drills are text only; SCAMDRILL_IMAGES=1 turns them on.
DEFAULT_IMAGES = False

# Days from completing the post-measures to the delayed follow-up (form C).
# 0 turns the follow-up off.
DEFAULT_FOLLOWUP_DAYS = 14


class ConfigError(RuntimeError):
    """Raised when the environment is not set up well enough to run."""


@dataclass(frozen=True)
class Config:
    telegram_token: str
    anthropic_api_key: str | None
    provider: str
    model: str
    effort: str
    ollama_model: str
    ollama_host: str
    ollama_timeout: float
    ollama_think: bool
    max_turns: int
    case_dir: Path
    database_path: Path
    participant_salt: str
    study_contact: str
    study_name: str
    arms: tuple[str, ...] = DEFAULT_ARMS
    require_token: bool = False
    case_assignment: str = "balanced"
    probe: bool = True
    images: bool = DEFAULT_IMAGES
    followup_days: int = DEFAULT_FOLLOWUP_DAYS
    ethics_ref: str = ""
    openai_api_key: str | None = None
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_reasoning: str = DEFAULT_OPENAI_REASONING

    @classmethod
    def from_env(cls) -> "Config":
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise ConfigError(
                "Missing TELEGRAM_BOT_TOKEN. Create a bot with @BotFather and "
                "export TELEGRAM_BOT_TOKEN=123456:ABC before running."
            )

        salt = os.getenv("SCAMDRILL_PARTICIPANT_SALT", "").strip()
        if not salt:
            raise ConfigError(
                "Missing SCAMDRILL_PARTICIPANT_SALT. This salt turns Telegram "
                "user IDs into pseudonymous participant IDs, so the research "
                "database never stores a raw account identifier. Generate one "
                "with: python -c 'import secrets; print(secrets.token_hex(32))'"
            )

        max_turns = int(os.getenv("SCAMDRILL_MAX_TURNS", str(DEFAULT_MAX_TURNS)))
        if max_turns < 2:
            raise ConfigError("SCAMDRILL_MAX_TURNS must be at least 2.")

        api_key = os.getenv("ANTHROPIC_API_KEY") or None

        # Default to the local model when there is no API key, so a fresh
        # checkout runs a full drill without credentials or spend.
        provider = os.getenv("SCAMDRILL_PROVIDER", "").strip().lower()
        if not provider:
            provider = "anthropic" if api_key else "ollama"
        if provider not in PROVIDERS:
            raise ConfigError(
                f"SCAMDRILL_PROVIDER must be one of {', '.join(PROVIDERS)} (got {provider!r})."
            )

        arms = tuple(
            arm.strip().lower()
            for arm in os.getenv("SCAMDRILL_ARMS", ",".join(DEFAULT_ARMS)).split(",")
            if arm.strip()
        )
        unknown = [arm for arm in arms if arm not in ARMS]
        if unknown or not arms or len(set(arms)) != len(arms):
            raise ConfigError(
                f"SCAMDRILL_ARMS must be a comma-separated subset of {', '.join(ARMS)} "
                f"with no repeats (got {os.getenv('SCAMDRILL_ARMS')!r})."
            )

        case_assignment = os.getenv("SCAMDRILL_CASE_ASSIGNMENT", "balanced").strip().lower()
        if case_assignment not in CASE_ASSIGNMENTS:
            raise ConfigError(
                f"SCAMDRILL_CASE_ASSIGNMENT must be one of {', '.join(CASE_ASSIGNMENTS)} "
                f"(got {case_assignment!r})."
            )

        followup_days = int(os.getenv("SCAMDRILL_FOLLOWUP_DAYS", str(DEFAULT_FOLLOWUP_DAYS)))
        if followup_days < 0:
            raise ConfigError("SCAMDRILL_FOLLOWUP_DAYS must be 0 (off) or a positive number of days.")

        return cls(
            telegram_token=token,
            anthropic_api_key=api_key,
            provider=provider,
            model=os.getenv("SCAMDRILL_MODEL", DEFAULT_MODEL),
            effort=os.getenv("SCAMDRILL_EFFORT", DEFAULT_EFFORT),
            ollama_model=os.getenv("SCAMDRILL_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            ollama_host=os.getenv("SCAMDRILL_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
            ollama_timeout=float(os.getenv("SCAMDRILL_OLLAMA_TIMEOUT", str(DEFAULT_OLLAMA_TIMEOUT))),
            ollama_think=os.getenv("SCAMDRILL_OLLAMA_THINK", "").strip().lower() in {"1", "true", "yes"},
            max_turns=max_turns,
            # SCAMDRILL_PERSONA_DIR is the name this setting had before the
            # directory was renamed; it is still honoured.
            case_dir=Path(
                os.getenv("SCAMDRILL_CASE_DIR")
                or os.getenv("SCAMDRILL_PERSONA_DIR")
                or str(PROJECT_ROOT / "data" / "cases")
            ),
            database_path=Path(
                os.getenv("SCAMDRILL_DB", str(PROJECT_ROOT / "data" / "scamdrill.sqlite3"))
            ),
            participant_salt=salt,
            study_contact=os.getenv("SCAMDRILL_STUDY_CONTACT", "").strip() or DEFAULT_STUDY_CONTACT,
            study_name=os.getenv(
                "SCAMDRILL_STUDY_NAME",
                "From Awareness to Inoculation: AI-Powered Scam Resilience",
            ),
            arms=arms,
            require_token=os.getenv("SCAMDRILL_REQUIRE_TOKEN", "").strip().lower()
            in {"1", "true", "yes"},
            case_assignment=case_assignment,
            probe=os.getenv("SCAMDRILL_PROBE", "1").strip().lower() not in {"0", "false", "no"},
            images=os.getenv("SCAMDRILL_IMAGES", "1" if DEFAULT_IMAGES else "0").strip().lower()
            in {"1", "true", "yes"},
            followup_days=followup_days,
            # The approving committee and reference, e.g. "the NUS Departmental
            # Ethics Review Committee (ref. ...)". Shown in the consent notice.
            ethics_ref=os.getenv("SCAMDRILL_ETHICS_REF", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_model=os.getenv("SCAMDRILL_OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            openai_reasoning=os.getenv("SCAMDRILL_OPENAI_REASONING", DEFAULT_OPENAI_REASONING)
            .strip()
            .lower(),
        )

    @property
    def active_model(self) -> str:
        """The model actually in use, whichever provider is selected."""
        if self.provider == "ollama":
            return self.ollama_model
        if self.provider == "openai":
            return self.openai_model
        return self.model

    @property
    def is_local(self) -> bool:
        return self.provider == "ollama"
