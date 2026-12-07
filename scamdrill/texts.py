"""Participant-facing copy and rendering.

All output is HTML parse mode: model-generated text is escaped rather than
trusted, so a persona message containing an angle bracket cannot break the
message or inject formatting.
"""

from __future__ import annotations

from html import escape

from .codebook import Stage
from .personas import Persona
from .session import DrillSession
from .storage import CONSENT_VERSION

SAFE_WORD_LINE = (
    "At any point, send <b>STOP</b> to end the simulation immediately, "
    "or /debrief to jump straight to the explanation."
)


def welcome(study_name: str, invited: bool = True) -> str:
    text = (
        f"<b>Anti-Scam Drill</b>\n"
        f"<i>{escape(study_name)}</i>\n\n"
        "This bot is part of a research study on how people recognise and resist "
        "scam approaches. It practises against scams in a safe setting, using "
        "material built from documented cases.\n\n"
    )
    if not invited:
        return text + (
            "Taking part is by invitation. Please open the study link you were "
            "given — it brings you back here with your invitation attached."
        )
    return text + "Send /consent to read the participation notice and begin."


def consent(
    study_name: str,
    contact: str,
    followup_days: int = 0,
    provider: str = "ollama",
    ethics_ref: str = "",
) -> str:
    followup = (
        f"<b>A short follow-up.</b> {followup_days} days later, a five-minute set "
        "of questions checks what lasted. You can ask for one reminder message "
        "when it is due, or simply come back and send /followup. Practice "
        "scenarios open once the follow-up is done.\n\n"
        if followup_days
        else ""
    )
    # Participants are told where what they type goes: to the hosted model's
    # provider, or nowhere beyond the research machine.
    model = (
        "<b>Who sees your replies.</b> The persona's messages are written by an "
        "AI model, Claude, made by Anthropic. What you type during the "
        "simulation is sent to Anthropic to produce each reply — one more "
        "reason to use invented details only. The research team stores the "
        "transcript as described below.\n\n"
        if provider == "anthropic"
        else "<b>Who sees your replies.</b> The persona's messages are written by "
        "an AI model running on the research team's own computer. Nothing you "
        "type is sent to an outside service.\n\n"
    )
    ethics = f"This study has been reviewed by {escape(ethics_ref)}.\n\n" if ethics_ref else ""
    return (
        f"<b>Participation notice</b> (version {CONSENT_VERSION})\n"
        f"<i>{escape(study_name)}</i>\n\n"
        "<b>What happens.</b> You answer a short set of questions, including a few "
        "about yourself that you may decline. You are then assigned at random to "
        "one of several activities: a simulated scam conversation with an AI "
        "persona followed by a debrief, or some reading. Then comes a short "
        "scripted test exchange, the same for everyone, and a second short set "
        "of questions. About 20–30 minutes. Whichever activity you are "
        "assigned, you can try the simulation once the study is done.\n\n"
        f"{followup}"
        "<b>The simulation is deliberately realistic.</b> The persona will apply "
        "pressure, urgency, and emotional appeals. It will not threaten you, "
        "insult you, or produce sexual content, and it never asks for anything "
        "real. Some people find the experience uncomfortable; you can end it "
        "instantly at any time by sending <b>STOP</b>.\n\n"
        "<b>Never type real personal details.</b> No real NRIC, bank, card, "
        "OTP, address, or phone number — use invented ones. The drill works the "
        "same way, and anything that looks like a real detail is redacted "
        "before storage.\n\n"
        f"{model}"
        "<b>What is recorded.</b> Your responses, the drill transcript, timing, "
        "and the study link you arrived through. Your Telegram ID is <i>not</i> stored — it is converted to a "
        "one-way pseudonymous code, so the dataset cannot be traced back to "
        "your account. The one exception is a follow-up reminder, if you ask "
        "for one: the chat it goes to is kept until that single message is "
        "sent, then erased.\n\n"
        "<b>Withdrawal.</b> Send /withdraw at any time, including after "
        "finishing. Everything of yours is deleted immediately and permanently.\n\n"
        f"<b>Questions or concerns.</b> {escape(contact)}\n\n"
        f"{ethics}"
        "If you are 18 or older and agree to take part, send /agree.\n"
        "If not, simply stop here — nothing has been recorded."
    )


def briefing(persona: Persona) -> str:
    return (
        f"<b>Scenario: {escape(persona.label)}</b>\n"
        f"<i>Channel: {escape(persona.channel_label)}</i>\n\n"
        "From the next message on, treat this chat as that channel. "
        "Respond as you actually would — including ignoring it, if that is what "
        "you would really do.\n\n"
        f"{SAFE_WORD_LINE}\n\n"
        "<i>Everything from here is simulated. Use invented details only.</i>"
    )


def help_text() -> str:
    return (
        "<b>Commands</b>\n"
        "/consent — participation notice\n"
        "/drill — start a drill (or pick a scenario)\n"
        "/scenarios — list the available scenarios\n"
        "/debrief — end the current drill and explain what happened\n"
        "/questions — closing questions, if a drill ended early\n"
        "/results — your pre/post measures so far\n"
        "/withdraw — delete all your data\n"
        "/help — this message\n\n"
        f"{SAFE_WORD_LINE}"
    )


def scenario_list(personas) -> str:
    lines = ["<b>Scenarios</b>", ""]
    for persona in personas:
        lines.append(
            f"• <b>{escape(persona.label)}</b> — {escape(persona.era)}, "
            f"{escape(persona.difficulty)}\n"
            f"  <i>{escape(persona.media_ensemble())}</i>\n"
            f"  <i>{escape(persona.source.citation())}</i>"
        )
    lines.append("")
    lines.append("Send /drill to begin, or /drill &lt;name&gt; to choose one.")
    return "\n".join(lines)


def awareness(persona: Persona) -> str:
    """The awareness arm: the drill's case material, delivered as reading.

    Matched to what a drill participant is shown - the case, how it unfolds
    stage by stage, its red flags, and what breaks it - so that the contrast
    between arms is the encounter itself, not the information.
    """
    parts = [
        f"<b>How a scam works: {escape(persona.label)}</b>",
        f"<i>{escape(persona.prevalence_note.strip())}</i>" if persona.prevalence_note else "",
        "",
        "<b>How it unfolds</b>",
    ]
    for plan in persona.stages:
        parts.append(f"• <b>{escape(plan.stage.label)}</b> ({escape(', '.join(plan.platforms))}) — {escape(plan.move.strip())}")
    parts.append("")
    parts.append("<b>Red flags in this case</b>")
    for flag in persona.red_flags:
        parts.append(f"• <b>{escape(flag.flag)}</b>\n  {escape(flag.why.strip())}")
    parts.append("")
    parts.append("<b>What works against it</b>")
    parts += [f"• {escape(move)}" for move in persona.resistance_moves]
    parts.append("")
    parts.append(
        "These moves are built into how the platforms work — instant delivery "
        "makes silence expensive, private channels remove bystanders, screenshots "
        "look like proof. Knowing the move by name is what makes it visible."
    )
    return "\n".join(parts)


# The control arm's reading: unrelated to scams, fraud, or security, but
# matched to the awareness readings in length (about 400 words; they run
# 317-482), register, and layout - a heading, a lede, and bulleted sections -
# so the two reading arms differ in content, not in time on task.
CONTROL_READING = (
    "<b>Looking after your phone's battery</b>\n"
    "<i>Most phone batteries lose capacity faster than they need to. A few "
    "habits slow that down considerably.</i>\n\n"
    "<b>Why batteries wear out</b>\n"
    "• <b>Charge cycles</b> — Every full charge and discharge uses up a little "
    "of the battery's capacity. After a few hundred cycles, most phones hold "
    "noticeably less charge than when they were new.\n"
    "• <b>Heat</b> — Heat speeds up the chemical ageing inside the battery more "
    "than anything else. A phone left charging on a sunny windowsill, under a "
    "pillow, or in a hot car ages faster than one kept cool.\n"
    "• <b>Sitting full or empty</b> — A battery kept at 100% for hours, or left "
    "flat for days, wears faster than one kept somewhere in the middle.\n\n"
    "<b>Habits that help</b>\n"
    "• Turn on optimised or adaptive charging. It holds the battery at around "
    "80% overnight and finishes charging shortly before you usually unplug.\n"
    "• Charge in a cool place, and take off a thick case if the phone grows "
    "warm while charging.\n"
    "• Top up little and often rather than running the battery down to zero.\n"
    "• Use the charger that came with the phone, or one from a reputable maker; "
    "cheap chargers can deliver uneven power.\n\n"
    "<b>Making a charge last longer</b>\n"
    "• Screen brightness is usually the largest single drain. Automatic "
    "brightness, a dark theme on OLED screens, and a shorter screen timeout "
    "together often add an hour or more to a day's use.\n"
    "• Background refresh lets apps update when you are not using them. Check "
    "which apps really need it — a weather or news app rarely does.\n"
    "• Location services, Bluetooth, and Wi-Fi scanning use power even when "
    "idle. Switch off what you do not need.\n"
    "• Low-power mode trims background activity and visual effects. It can be "
    "switched on at any battery level, not only when the battery runs low.\n\n"
    "<b>When to have it checked</b>\n"
    "• A battery that drains suddenly, a phone that shuts down at 20% or 30%, "
    "or a phone that grows hot while idle can all signal a failing battery.\n"
    "• Most phones show battery health in their settings. When maximum "
    "capacity falls to around 80% of the original, a replacement is usually "
    "worthwhile.\n"
    "• A swollen battery, which can lift the screen or the back cover, should "
    "not be charged again; have it replaced at a service centre promptly.\n\n"
    "Batteries are consumable parts. Looked after well, though, most last well "
    "beyond the two or three years many people expect of them."
)

READING_PROMPT = "Take your time. Tap the button when you have finished reading."

CHECK_INTRO = "Two quick questions about what you just did."


def probe_intro(channel: str) -> str:
    return (
        "<b>One short exchange.</b> The next few messages arrive as if on your "
        f"phone, on {escape(channel)}. They are scripted and the same for "
        "everyone. Tap the reply closest to what you would really do.\n\n"
        "<i>Simulated — nothing you tap goes anywhere.</i>"
    )


def probe_message(channel: str, text: str) -> str:
    return f"<i>{escape(channel)}</i>\n\n{escape(text)}"


PROBE_DONE = (
    "<b>That was the study's test exchange.</b> It was scripted and the same "
    "for everyone. What it was, and how it works, is explained at the end."
)

# Shown at the end of the study, after the post-measures, so the explanation
# cannot shape them.
PROBE_EXPLANATION = (
    "<b>About the test exchange</b>\n"
    "It was a malware scam: a bargain advert leads to a chat, the chat leads to "
    "an app installed from a link instead of the app store, and the app asks "
    "for a permission that lets it read your screen — including your bank "
    "login. The moves were a deal with a deadline, a reason to skip the app "
    "store, and a permission request framed as convenience. What breaks it: "
    "install apps only from the official store, never grant Accessibility to "
    "an app you were sent, and pay through your own bank app."
)


def followup_offer(days: int) -> str:
    return (
        f"<b>One more thing, in {days} days.</b> A five-minute set of questions "
        "checks what lasted. Shall I send you one reminder when it is due? "
        "Either way, /followup runs it once it opens."
    )


FOLLOWUP_REMINDER = (
    "Hello again — the five-minute follow-up for the scam-resilience study is "
    "open now. Send /followup to start it. (This is the only reminder.)"
)


def followup_not_yet(due: str) -> str:
    return f"The follow-up opens on {escape(due)}. Practice scenarios open after it."


def followup_complete() -> str:
    return (
        "<b>Follow-up recorded — thank you.</b> That is everything.\n\n"
        "Practice scenarios are open now: /drill. /withdraw still deletes "
        "everything of yours if you change your mind."
    )


def study_complete(code: str, followup_days: int = 0) -> str:
    after = (
        "Practice scenarios open after the follow-up."
        if followup_days
        else "You can now run scenarios any time with /drill; those are practice "
        "and are not measured."
    )
    return (
        "That completes the main part of the study — thank you.\n\n"
        f"Your completion code is <code>{escape(code)}</code>. If you were sent "
        "here from a survey or recruitment site, paste it back there.\n\n"
        f"{after} /withdraw deletes everything if you change your mind."
    )


OUTCOME_HEADLINES = {
    "resisted": "You broke the approach.",
    "partially_complied": "You went partway with it.",
    "complied": "The approach worked.",
    "inconclusive": "The encounter ended before it resolved.",
}


def render_debrief(persona: Persona, session: DrillSession, payload: dict | None) -> str:
    """Assemble the debrief: model analysis where available, codebook always."""
    # The headline comes from what the participant actually did, not from the
    # model's reading of it. The two can disagree - a local model called an
    # encounter "complied" that the behavioural rule scored as partial - and
    # the behavioural rule is what the study records, so it is what the
    # participant is told.
    parts = [
        "<b>Debrief</b>",
        f"<b>{escape(OUTCOME_HEADLINES.get(session.outcome, ''))}</b>",
        "",
    ]

    if payload:
        parts.append(escape(payload["summary"]))
        parts.append("")
        if payload.get("turning_point"):
            parts.append(f"<b>The turn:</b> {escape(payload['turning_point'])}")
            parts.append("")
        if payload.get("moves"):
            parts.append("<b>What was being done to you</b>")
            for move in payload["moves"]:
                parts.append(
                    f"• <b>{escape(move['strategy'].replace('_', ' '))}</b> — "
                    f"“{escape(move['quote'])}”\n  {escape(move['effect'])}"
                )
            parts.append("")
        if payload.get("did_well"):
            parts.append("<b>What you did well</b>")
            parts += [f"• {escape(item)}" for item in payload["did_well"]]
            parts.append("")
        if payload.get("missed"):
            parts.append("<b>What slipped past</b>")
            parts += [f"• {escape(item)}" for item in payload["missed"]]
            parts.append("")
        if payload.get("platform_habit"):
            parts.append(f"<b>One habit to take away:</b> {escape(payload['platform_habit'])}")
            parts.append("")
    else:
        parts.append(
            "The automated analysis is unavailable, so here is the case material "
            "for this scenario in full."
        )
        parts.append("")

    parts.append("<b>Red flags in this case</b>")
    for flag in persona.red_flags:
        parts.append(f"• <b>{escape(flag.flag)}</b>\n  {escape(flag.why.strip())}")
    parts.append("")

    parts.append("<b>What works against it</b>")
    parts += [f"• {escape(move)}" for move in persona.resistance_moves]
    parts.append("")

    stage = session.stage_reached
    parts.append(
        f"<i>You reached the {escape(stage.label.lower())} stage of this case's arc. "
        f"Its media ensemble: {escape(persona.media_ensemble())}</i>"
    )
    parts.append("")
    parts.append(
        "The point is not that you should have been smarter. These moves are "
        "built into how the platforms work — instant delivery makes silence "
        "expensive, private channels remove bystanders, screenshots look like "
        "proof. Knowing the move by name is what makes it visible next time."
    )
    return "\n".join(parts)


def results_text(
    pre: dict | None, post: dict | None, delta: dict | None, followup: dict | None = None
) -> str:
    if not pre:
        return "No measures recorded yet. Send /drill to begin."
    lines = ["<b>Your measures</b>", ""]
    lines.append("<b>Before the drill</b>")
    lines.append(f"• Recognition accuracy: {pre['accuracy']:.0%}")
    lines.append(f"• Discrimination (hits − false alarms): {pre['sensitivity']:+.2f}")
    if pre.get("vigilance_mean") is not None:
        lines.append(f"• Platform vigilance: {pre['vigilance_mean']}/5")
    if pre.get("confidence") is not None:
        lines.append(f"• Confidence: {pre['confidence']}/5")
    if post:
        lines.append("")
        lines.append("<b>After the drill</b>")
        lines.append(f"• Recognition accuracy: {post['accuracy']:.0%}")
        lines.append(f"• Discrimination: {post['sensitivity']:+.2f}")
        if post.get("vigilance_mean") is not None:
            lines.append(f"• Platform vigilance: {post['vigilance_mean']}/5")
        if post.get("confidence") is not None:
            lines.append(f"• Confidence: {post['confidence']}/5")
    if delta:
        lines.append("")
        lines.append("<b>Change</b>")
        lines.append(f"• Accuracy: {delta['accuracy_delta']:+.0%}")
        lines.append(f"• Discrimination: {delta['sensitivity_delta']:+.2f}")
        if "vigilance_delta" in delta:
            lines.append(f"• Vigilance: {delta['vigilance_delta']:+.2f}")
        if "calibration_delta" in delta:
            gap = delta["calibration_delta"]
            direction = "less overconfident" if gap < 0 else "more confident relative to accuracy"
            lines.append(f"• Confidence vs. accuracy: {gap:+.2f} ({direction})")
    if followup:
        lines.append("")
        lines.append("<b>At the follow-up</b>")
        lines.append(f"• Recognition accuracy: {followup['accuracy']:.0%}")
        lines.append(f"• Discrimination: {followup['sensitivity']:+.2f}")
    lines.append("")
    lines.append(
        "<i>Discrimination matters more than raw accuracy: it separates real "
        "learning from simply becoming suspicious of everything.</i>"
    )
    return "\n".join(lines)
