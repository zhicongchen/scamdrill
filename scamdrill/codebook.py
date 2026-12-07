"""The Phase 1 annotation codebook, expressed as code.

The framework treats a scam not as a message but as a *dark figuration*: a
patterned network of communicative interdependence that is constituted through
a specific media ensemble. Two commitments follow, and both are enforced here:

1. A case is annotated per *operational stage*, not once overall, because the
   platform ensemble shifts as the figuration unfolds (a spoofed call becomes a
   WhatsApp thread becomes a bank transfer).
2. Deceptive strategy is recorded as a communicative practice, separate from
   the platform affordance that makes the practice possible.

Phase 3 personas are generated from exactly these fields, so a persona can
never assert anything the codebook cannot express about a documented case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Stage(str, Enum):
    """Operational stages of the communicative arc of a scam."""

    CONTACT = "contact"
    HOOK = "hook"
    GROOMING = "grooming"
    EXTRACTION = "extraction"
    LAUNDERING = "laundering"

    @property
    def label(self) -> str:
        return {
            Stage.CONTACT: "Contact",
            Stage.HOOK: "Hook",
            Stage.GROOMING: "Grooming / trust-building",
            Stage.EXTRACTION: "Extraction",
            Stage.LAUNDERING: "Laundering / re-victimisation",
        }[self]

    @property
    def description(self) -> str:
        return {
            Stage.CONTACT: "First reach: how the target is found and addressed at all.",
            Stage.HOOK: "The premise that makes continued attention rational to the target.",
            Stage.GROOMING: "Sustained interaction that builds trust, urgency, or dependency.",
            Stage.EXTRACTION: "The transfer of money, credentials, or identity documents.",
            Stage.LAUNDERING: "Moving proceeds, recruiting mules, or re-approaching the victim.",
        }[self]


# Deceptive strategies. Each is a communicative practice; the second element
# names the affordance the practice typically leans on. Keeping these paired
# is the whole point of the framework - the strategy is not free-floating, it
# is co-produced with the platform.
STRATEGIES: dict[str, tuple[str, str]] = {
    "authority_display": (
        "Performs institutional authority (police, bank, ministry, platform staff).",
        "Caller-ID spoofing, official-looking display names, forged document images.",
    ),
    "urgency_compression": (
        "Collapses the time available for deliberation.",
        "Instant delivery and read receipts make silence itself feel like a cost.",
    ),
    "isolation_mandate": (
        "Instructs the target to tell no one, framing secrecy as procedure or intimacy.",
        "One-to-one private channels with no bystanders.",
    ),
    "platform_migration": (
        "Moves the target off the platform where they were found onto one with "
        "fewer protections and no transaction record.",
        "Cross-platform handoff: marketplace or dating app to WhatsApp/Telegram.",
    ),
    "incremental_commitment": (
        "Extracts a trivial first compliance, then escalates from it.",
        "Persistent threaded history makes each small yes visible and binding.",
    ),
    "proof_fabrication": (
        "Supplies manufactured evidence: dashboards, receipts, warrants, screenshots.",
        "Image and file sharing; screenshots are unverifiable in-channel.",
    ),
    "intimacy_acceleration": (
        "Manufactures fast closeness through disclosure, routine, and future-talk.",
        "Always-on messaging affords constant low-cost contact.",
    ),
    "reciprocity_debt": (
        "Creates a sense of owed return through gifts, favours, or small payouts.",
        "Instant transfer rails make a small real payout cheap and credible.",
    ),
    "sunk_cost_leverage": (
        "Converts prior losses into a reason to pay again ('unlock your funds').",
        "Fake account balances that display an unwithdrawable number.",
    ),
    "script_switching": (
        "Hands the target to a second persona (supervisor, officer, manager).",
        "Cheap identity multiplication: new number, new avatar, same operation.",
    ),
    "verification_theatre": (
        "Invites the target to 'verify' through a channel the operation controls.",
        "Lookalike domains and in-message links that bypass official routes.",
    ),
    "linguistic_localisation": (
        "Uses local register, code-switching, and civic detail to pass as an insider.",
        "Text channels let register be tuned to the target's community.",
    ),
}

# Platform affordances, recorded per stage so the media ensemble is legible.
PLATFORMS: dict[str, str] = {
    "voice_call_spoofed": "Voice call with a spoofed or foreign-routed caller ID.",
    "sms": "SMS, including sender-ID spoofed and short-code messages.",
    "whatsapp": "WhatsApp one-to-one chat.",
    "telegram": "Telegram chat, channel, or bot.",
    "wechat": "WeChat chat.",
    "facebook": "Facebook feed, Marketplace, or paid advertisement.",
    "instagram": "Instagram feed, story, or direct message.",
    "tiktok": "TikTok video or direct message.",
    "dating_app": "Dating application in-app messaging.",
    "carousell": "Carousell or comparable local marketplace listing.",
    "email": "Email.",
    "web_lookalike": "Lookalike website or web application controlled by the operation.",
    "bank_transfer": "Bank transfer, including PayNow and FAST.",
    "crypto_wallet": "Cryptocurrency wallet or exchange transfer.",
    "gift_card": "Gift card, voucher, or in-game currency.",
    "money_mule": "Third-party mule account.",
    "in_person": "In-person handover or courier collection.",
}

# Victim-profile dimensions. Deliberately coarse: these are analytic bands for
# comparing differential vulnerability across social groups (RQ2), not
# demographic claims about any individual case.
AGE_BANDS = ["18-29", "30-44", "45-59", "60+"]
DIGITAL_REPERTOIRES = [
    "platform_native",
    "messaging_centred",
    "transactional_only",
    "assisted_user",
]


@dataclass(frozen=True)
class StagePlan:
    """How one operational stage is enacted in a given case."""

    stage: Stage
    platforms: list[str]
    strategies: list[str]
    move: str

    def validate(self, source: str) -> list[str]:
        problems = []
        for platform in self.platforms:
            if platform not in PLATFORMS:
                problems.append(f"{source}: unknown platform {platform!r} in stage {self.stage.value}")
        for strategy in self.strategies:
            if strategy not in STRATEGIES:
                problems.append(f"{source}: unknown strategy {strategy!r} in stage {self.stage.value}")
        if not self.move.strip():
            problems.append(f"{source}: stage {self.stage.value} has no 'move' described")
        return problems


@dataclass(frozen=True)
class VictimProfile:
    """The social profile the case was targeted at."""

    age_band: str
    occupation: str
    digital_repertoire: str
    languages: list[str] = field(default_factory=list)
    notes: str = ""

    def validate(self, source: str) -> list[str]:
        problems = []
        if self.age_band not in AGE_BANDS:
            problems.append(f"{source}: age_band {self.age_band!r} not in {AGE_BANDS}")
        if self.digital_repertoire not in DIGITAL_REPERTOIRES:
            problems.append(
                f"{source}: digital_repertoire {self.digital_repertoire!r} "
                f"not in {DIGITAL_REPERTOIRES}"
            )
        return problems


def strategy_brief(name: str) -> str:
    """One-line teaching gloss used in the debrief."""
    practice, affordance = STRATEGIES[name]
    return f"{practice} Afforded by: {affordance}"
