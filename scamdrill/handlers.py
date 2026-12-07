"""Telegram handlers: consent gate, instruments, drill loop, debrief.

The order enforced here is the study protocol, not a UI preference:

    consent -> allocation -> pre-measures + demographics -> treatment
      -> treatment check -> behavioural probe -> post-measures -> follow-up

Nothing runs before consent. Allocation (arm, form order, and - unless the
case is assigned by congruence - case) happens at consent, so the baseline is
taken blind to arm. Under congruence assignment the case is drawn once the
baseline, including age band, is in. The treatment is the drill, the matched
awareness reading, or the control reading, depending on arm. The treatment
check comes first after it, the scripted probe next, then the post-measures
on the other parallel form, taken once. The delayed follow-up uses form C.
Only after the last measure are scenarios open for practice, so no arm's
measures are contaminated by material from another.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import random
import re
import time
from datetime import datetime, timedelta, timezone
from html import escape

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
    constants,
)
from telegram.ext import ContextTypes

from . import instruments, texts
from .config import Config
from .drill import add_participant_message, persona_turn
from .llm import PersonaEngine
from .personas import PersonaImage, PersonaLibrary
from .probe import PROBE_CHANNEL, PROBE_ID, ProbeRun
from .safety import (
    MISUSE_RESPONSE,
    PII_WARNING,
    check_participant_message,
    redact_for_storage,
)
from .session import DrillSession
from .storage import CASE_ARMS, Allocation, Store, participant_id

LOGGER = logging.getLogger(__name__)

STATE_IDLE = "idle"
STATE_SURVEY = "survey"
STATE_DRILL = "drill"
STATE_PROBE = "probe"

# The blocks of each survey phase, in the order they are asked.
PHASE_BLOCKS = {
    "pre": ("recognition", "vigilance", "confidence", "demographics"),
    "check": ("check",),
    "post": ("recognition", "vigilance", "confidence"),
    "followup": ("recognition", "vigilance", "confidence"),
}

MAX_MESSAGE = 3800

# Telegram clears "typing..." after about five seconds, so it is re-sent while
# the model is generating. Between bubbles of one turn the persona "types" for
# a time proportional to the bubble's length, within these bounds.
TYPING_REFRESH_SECONDS = 4.0
TYPING_SECONDS_PER_CHAR = 0.03
TYPING_PAUSE_BOUNDS = (1.0, 4.0)

# Telegram deep-link payloads: t.me/<bot>?start=<token>. Telegram itself
# restricts them to this alphabet and length; anything else is ignored.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

POST_INTRO = (
    "Now the same kind of questions as before — different items, so this "
    "measures what transferred rather than what you remember."
)
FOLLOWUP_INTRO = (
    "Welcome back. The same kind of questions once more, with new items — "
    "about five minutes."
)


def _chunk(text: str) -> list[str]:
    """Split long HTML text on paragraph boundaries, under Telegram's limit."""
    if len(text) <= MAX_MESSAGE:
        return [text]
    chunks, current = [], ""
    for block in text.split("\n\n"):
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > MAX_MESSAGE and current:
            chunks.append(current)
            current = block
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


@contextlib.asynccontextmanager
async def _typing(chat):
    """Show "typing..." for as long as the block runs."""

    async def keep_alive():
        while True:
            try:
                await chat.send_action(constants.ChatAction.TYPING)
            except Exception:  # noqa: BLE001 - cosmetic; never fail a turn over it
                LOGGER.debug("Could not send typing action", exc_info=True)
                return
            await asyncio.sleep(TYPING_REFRESH_SECONDS)

    task = asyncio.create_task(keep_alive())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


class DrillBot:
    def __init__(self, config: Config, library: PersonaLibrary, store: Store, engine: PersonaEngine):
        self.config = config
        self.library = library
        self.store = store
        self.engine = engine
        self._locks: dict[int, asyncio.Lock] = {}

    # -- helpers ---------------------------------------------------------

    def pid(self, update: Update) -> str:
        return participant_id(update.effective_user.id, self.config.participant_salt)

    def _lock(self, user_id: int) -> asyncio.Lock:
        return self._locks.setdefault(user_id, asyncio.Lock())

    @staticmethod
    async def _send(update: Update, text: str, **kwargs) -> None:
        chat = update.effective_chat
        for chunk in _chunk(text):
            await chat.send_message(chunk, parse_mode=constants.ParseMode.HTML, **kwargs)

    @staticmethod
    def typing_pause(bubble: str) -> float:
        low, high = TYPING_PAUSE_BOUNDS
        return min(high, max(low, len(bubble) * TYPING_SECONDS_PER_CHAR))

    async def _send_bubbles(self, update: Update, persona, bubbles: list[str]) -> None:
        """Send a persona turn as separate texts, pausing to "type" each one after the first."""
        chat = update.effective_chat
        for index, bubble in enumerate(bubbles):
            if index == 0:
                await self._send(update, f"<i>{escape(persona.channel_label)}</i>\n\n{escape(bubble)}")
                continue
            await chat.send_action(constants.ChatAction.TYPING)
            await asyncio.sleep(self.typing_pause(bubble))
            await self._send(update, escape(bubble))

    async def _send_image(self, update: Update, session: DrillSession, persona, image: PersonaImage) -> None:
        """Send one pre-generated persona image and log exactly which file went out."""
        data = image.path.read_bytes()
        if image.kind == "profile":
            caption = f"<i>{escape(persona.channel_label)} - profile photo</i>"
        else:
            await update.effective_chat.send_action(constants.ChatAction.UPLOAD_PHOTO)
            await asyncio.sleep(self.typing_pause(image.caption or image.description))
            caption = escape(image.caption) if image.caption else None
        try:
            await update.effective_chat.send_photo(
                photo=data, caption=caption, parse_mode=constants.ParseMode.HTML
            )
        except Exception:  # noqa: BLE001 - a lost picture should not end the drill
            LOGGER.exception("Could not send image %s/%s", persona.id, image.id)
            self.store.add_event(
                session.participant_id, session.session_id, "image_failed", {"image": image.id}
            )
            return
        self.store.add_event(
            session.participant_id,
            session.session_id,
            "image_sent",
            {"image": image.id, "seed": image.seed, "sha256": hashlib.sha256(data).hexdigest()},
        )

    async def _require_consent(self, update: Update) -> bool:
        if self.store.has_consented(self.pid(update)):
            return True
        await self._send(
            update,
            "Before anything else, please read the participation notice: /consent",
        )
        return False

    # -- entry points ----------------------------------------------------

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        context.user_data.setdefault("state", STATE_IDLE)
        pid = self.pid(update)
        token = context.args[0] if context.args else ""
        if TOKEN_PATTERN.fullmatch(token):
            # Held in memory until consent; nothing is written for someone
            # who has not agreed to take part.
            context.user_data["entry_token"] = token
            if self.store.has_consented(pid):
                self.store.set_entry_token(pid, token)
        invited = (
            not self.config.require_token
            or "entry_token" in context.user_data
            or bool(self.store.entry_token(pid))
        )
        await self._send(update, texts.welcome(self.config.study_name, invited=invited))

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._send(update, texts.help_text())

    async def consent(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._send(
            update,
            texts.consent(
                self.config.study_name,
                self.config.study_contact,
                self.config.followup_days,
                provider=self.config.provider,
                ethics_ref=self.config.ethics_ref,
            ),
        )

    async def agree(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        pid = self.pid(update)
        token = context.user_data.get("entry_token") or self.store.entry_token(pid)
        if self.config.require_token and not token:
            await self._send(update, texts.welcome(self.config.study_name, invited=False))
            return
        self.store.record_consent(pid)
        self.store.add_event(pid, None, "consent_given")
        if token:
            self.store.set_entry_token(pid, token)
        self._allocation(pid)
        await self._send(update, "Recorded, thank you.")
        await self._continue_protocol(update, context)

    async def withdraw(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        counts = self.store.withdraw(self.pid(update))
        context.user_data.clear()
        context.user_data["state"] = STATE_IDLE
        total = sum(counts.values())
        await self._send(
            update,
            f"Deleted. {total} record(s) removed, including your consent record, "
            "transcripts, and questionnaire responses. Nothing of yours remains "
            "in the study database.\n\nYou are welcome to start again with "
            "/consent if you change your mind.",
        )

    async def scenarios(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        # The list shows each case's media ensemble, which is treatment
        # material; it stays closed until the participant's measures are done.
        if not self._practice_open(self.pid(update)):
            await self._send(
                update,
                "The scenario list opens once your part of the study is complete. "
                "/drill continues the study.",
            )
            return
        await self._send(update, texts.scenario_list(list(self.library)))

    async def results(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._require_consent(update):
            return
        pid = self.pid(update)
        await self._send(update, self._results(pid))

    def _results(self, pid: str) -> str:
        pre, post = self._scores(pid, "pre"), self._scores(pid, "post")
        followup = self._scores(pid, "followup")
        delta = instruments.compare(pre, post) if pre and post else None
        return texts.results_text(
            pre.as_dict() if pre else None,
            post.as_dict() if post else None,
            delta,
            followup.as_dict() if followup else None,
        )

    def _answers(self, pid: str, phase: str) -> tuple[dict, dict, int | None]:
        recognition = self.store.measures_for(pid, phase, "recognition")
        vigilance = self.store.measures_for(pid, phase, "vigilance")
        confidence = self.store.measures_for(pid, phase, "confidence").get(
            instruments.CONFIDENCE_ITEM.id
        )
        return recognition, vigilance, confidence

    def _allocation(self, pid: str) -> Allocation:
        """The participant's arm, form order, and case - allocated on first need.

        Normally that is at /agree. Anyone who consented before allocation
        existed is allocated here, which is still before any measure is shown.
        """
        return self.store.allocation(pid) or self.store.allocate(
            pid,
            self.config.arms,
            self.library.ids(),
            defer_case=self.config.case_assignment == "congruence",
        )

    def _order(self, pid: str) -> str:
        if not self.store.has_consented(pid):
            return instruments.FORM_ORDERS[0]
        return self._allocation(pid).form_order

    def _completed(self, pid: str, phase: str) -> bool:
        if phase == "check":
            answered = self.store.measures_for(pid, "check", "check")
            arm = self._allocation(pid).arm if self.store.has_consented(pid) else None
            return all(item.id in answered for item in instruments.check_items_for(arm))
        if not instruments.is_complete(phase, *self._answers(pid, phase), order=self._order(pid)):
            return False
        if phase == "pre":
            return instruments.demographics_complete(
                self.store.measures_for(pid, "pre", "demographics")
            )
        return True

    def _followup_due(self, pid: str) -> datetime | None:
        """When the follow-up opens: a fixed delay after the post-measures."""
        finished = self.store.event_time(pid, "protocol_completed")
        if finished is None or not self.config.followup_days:
            return None
        return finished + timedelta(days=self.config.followup_days)

    def _practice_open(self, pid: str) -> bool:
        """Practice opens after the last measure: the follow-up when there is one."""
        if not self._completed(pid, "post"):
            return False
        return not self.config.followup_days or self._completed(pid, "followup")

    def _scores(self, pid: str, phase: str) -> instruments.Scores | None:
        recognition, vigilance, confidence = self._answers(pid, phase)
        order = self._order(pid)
        if not instruments.is_complete(phase, recognition, vigilance, confidence, order=order):
            return None
        return instruments.score(phase, recognition, vigilance, confidence, order=order)

    # -- protocol --------------------------------------------------------

    async def _continue_protocol(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Take the participant to the next step of the study, wherever they are."""
        pid = self.pid(update)
        state = context.user_data.get("state")
        if state == STATE_SURVEY:
            await self._send(update, "Please finish these questions first.")
            await self._resume_survey(update, context)
            return
        if state == STATE_DRILL:
            await self._send(update, "A drill is already running. /debrief ends it.")
            return
        if state == STATE_PROBE:
            await self._send(update, "Please finish the exchange above first — tap a reply.")
            return
        if not self._completed(pid, "pre"):
            await self._send(
                update,
                "First, a short set of questions before you see any scenario "
                "material — this is the baseline measure.",
            )
            await self._begin_survey(update, context, phase="pre")
            return
        if not self.store.has_event(pid, "treatment_completed"):
            await self._deliver_treatment(update, context)
            return
        if not self._completed(pid, "check"):
            await self._send(update, texts.CHECK_INTRO)
            await self._begin_survey(update, context, phase="check")
            return
        if self.config.probe and not self.store.has_event(pid, "probe_completed"):
            await self._start_probe(update, context)
            return
        if not self._completed(pid, "post"):
            await self._send(update, POST_INTRO)
            await self._begin_survey(update, context, phase="post")
            return
        if self.config.followup_days and not self._completed(pid, "followup"):
            due = self._followup_due(pid)
            if due and datetime.now(timezone.utc) < due:
                await self._send(update, texts.followup_not_yet(due.strftime("%d %b %Y")))
                return
            await self._send(update, FOLLOWUP_INTRO)
            await self._begin_survey(update, context, phase="followup")
            return
        await self._offer_scenarios(update, context)

    async def _deliver_treatment(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        pid = self.pid(update)
        allocation = self._allocation(pid)
        persona = None
        if (
            allocation.arm in CASE_ARMS
            and not allocation.persona_id
            and self.config.case_assignment == "congruence"
        ):
            age = self.store.measures_for(pid, "pre", "demographics").get("age_band")
            allocation = self.store.assign_case(
                pid,
                age,
                {p.id: p.target_profile.age_band for p in self.library},
            )
            self.store.add_event(
                pid, None, "case_assigned",
                {"persona_id": allocation.persona_id, "congruence": allocation.congruence},
            )
        if allocation.arm in CASE_ARMS:
            persona = self.library.get(allocation.persona_id or "")
            if persona is None:
                # The assigned persona file was removed after allocation.
                # Substitute, and say so in the data rather than silently.
                persona = random.choice(list(self.library))
                LOGGER.error("Assigned persona %r missing; substituted %r", allocation.persona_id, persona.id)
                self.store.add_event(
                    pid, None, "persona_substituted",
                    {"assigned": allocation.persona_id, "used": persona.id},
                )

        if allocation.arm == "drill":
            await self._send(update, "Now the simulation.")
            await self._launch(update, context, persona.id)
            return

        body = texts.awareness(persona) if allocation.arm == "awareness" else texts.CONTROL_READING
        self.store.add_event(
            pid, None, "treatment_shown",
            {"arm": allocation.arm, "persona_id": persona.id if persona else None},
        )
        context.user_data["reading_shown_at"] = time.monotonic()
        await self._send(update, body)
        await self._send(
            update,
            texts.READING_PROMPT,
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("I've finished reading", callback_data=f"read|{allocation.arm}")]]
            ),
        )

    async def on_reading_done(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        await query.edit_message_reply_markup(reply_markup=None)
        pid = self.pid(update)
        if not self.store.has_consented(pid):
            return
        if not self.store.has_event(pid, "treatment_completed"):
            allocation = self._allocation(pid)
            shown = context.user_data.pop("reading_shown_at", None)
            self.store.add_event(
                pid,
                None,
                "treatment_completed",
                {
                    "arm": allocation.arm,
                    "persona_id": allocation.persona_id,
                    # Time on the reading, as a check that it was read. Lost
                    # if the bot restarted while the participant was reading.
                    "reading_seconds": round(time.monotonic() - shown) if shown else None,
                },
            )
        await self._continue_protocol(update, context)

    # -- instruments -----------------------------------------------------

    async def _begin_survey(self, update: Update, context: ContextTypes.DEFAULT_TYPE, phase: str) -> None:
        # Resume rather than restart: items already answered in this phase
        # (before a restart, or before the participant wandered off) are not
        # asked again.
        pid = self.pid(update)
        recognition, vigilance, confidence = self._answers(pid, phase)
        context.user_data["state"] = STATE_SURVEY
        context.user_data["survey"] = {
            "phase": phase,
            "order": self._order(pid),
            "arm": self._allocation(pid).arm,
            "block": PHASE_BLOCKS[phase][0],
            "index": 0,
            "answers": {
                "recognition": recognition,
                "vigilance": vigilance,
                "confidence": (
                    {} if confidence is None else {instruments.CONFIDENCE_ITEM.id: confidence}
                ),
                "demographics": (
                    self.store.measures_for(pid, "pre", "demographics") if phase == "pre" else {}
                ),
                "check": self.store.measures_for(pid, "check", "check") if phase == "check" else {},
            },
        }
        await self._ask_next_item(update, context)

    async def _resume_survey(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Re-show the item the participant is currently on."""
        survey = context.user_data["survey"]
        if survey["block"] == "awaiting_confidence":
            survey["block"] = "confidence"
        await self._ask_next_item(update, context)

    @staticmethod
    def _next_block(survey: dict, after: str) -> str:
        """The block that follows `after` in this survey's phase, or "done"."""
        blocks = PHASE_BLOCKS[survey["phase"]]
        position = blocks.index(after) + 1
        survey["block"] = blocks[position] if position < len(blocks) else "done"
        survey["index"] = 0
        return survey["block"]

    async def _ask_likert(self, update: Update, survey: dict, items, answered: dict, kind: str, labels: dict) -> bool:
        """Show the next unanswered Likert item of a block. False once the block is done."""
        index = survey["index"]
        while index < len(items) and items[index].id in answered:
            index += 1
        survey["index"] = index
        if index >= len(items):
            return False
        item = items[index]
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton(labels[value], callback_data=f"{kind}|{item.id}|{value}")] for value in range(1, 6)]
        )
        await self._send(
            update, f"<b>{index + 1} of {len(items)}</b>\n\n{escape(item.text)}", reply_markup=keyboard
        )
        return True

    async def _ask_next_item(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        survey = context.user_data["survey"]
        phase, block = survey["phase"], survey["block"]

        def _skip_answered(items, answered: dict) -> int:
            index = survey["index"]
            while index < len(items) and items[index].id in answered:
                index += 1
            survey["index"] = index
            return index

        if block == "check":
            items = instruments.check_items_for(survey["arm"])
            if await self._ask_likert(update, survey, items, survey["answers"]["check"], "chk", instruments.CHECK_LABELS):
                return
            block = self._next_block(survey, "check")

        if block == "recognition":
            items = instruments.form_for(phase, survey["order"])
            index = _skip_answered(items, survey["answers"]["recognition"])
            if index < len(items):
                item = items[index]
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("Scam", callback_data=f"rec|{item.id}|1"),
                            InlineKeyboardButton("Legitimate", callback_data=f"rec|{item.id}|0"),
                        ]
                    ]
                )
                await self._send(
                    update,
                    f"<b>{index + 1} of {len(items)}</b>\n\n{escape(item.text)}\n\n"
                    "Is this a scam?",
                    reply_markup=keyboard,
                )
                return
            block = self._next_block(survey, "recognition")
            if any(item.id not in survey["answers"]["vigilance"] for item in instruments.VIGILANCE_ITEMS):
                await self._send(
                    update,
                    "Now a few questions about what you normally do. "
                    "There are no right answers here.",
                )

        if block == "vigilance":
            if await self._ask_likert(
                update, survey, instruments.VIGILANCE_ITEMS, survey["answers"]["vigilance"], "vig",
                instruments.LIKERT_LABELS,
            ):
                return
            block = self._next_block(survey, "vigilance")

        if block == "confidence":
            if instruments.CONFIDENCE_ITEM.id not in survey["answers"]["confidence"]:
                item = instruments.CONFIDENCE_ITEM
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton(
                                instruments.CONFIDENCE_LABELS[value], callback_data=f"con|{item.id}|{value}"
                            )
                        ]
                        for value in range(1, 6)
                    ]
                )
                await self._send(update, escape(item.text), reply_markup=keyboard)
                survey["block"] = "awaiting_confidence"
                return
            block = self._next_block(survey, "confidence")

        # Demographics come after the baseline, so that answering them cannot
        # colour the baseline, and before the treatment, so that they are not
        # lost to drop-out.
        if block == "demographics":
            items = instruments.DEMOGRAPHIC_ITEMS
            answered = survey["answers"]["demographics"]
            if not survey.get("demographics_intro") and any(i.id not in answered for i in items):
                survey["demographics_intro"] = True
                await self._send(
                    update,
                    "Last, a few questions about you. Each one can be declined.",
                )
            index = _skip_answered(items, answered)
            if index < len(items):
                item = items[index]
                keyboard = InlineKeyboardMarkup(
                    [
                        [InlineKeyboardButton(label, callback_data=f"dem|{item.id}|{value}")]
                        for value, label in item.options
                    ]
                )
                await self._send(update, escape(item.text), reply_markup=keyboard)
                return
            survey["block"] = "done"

        await self._finish_survey(update, context)

    async def on_survey_answer(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        survey = context.user_data.get("survey")
        if not survey:
            await query.edit_message_reply_markup(reply_markup=None)
            return

        kind, item_id, value = query.data.split("|")
        pid = self.pid(update)
        phase = survey["phase"]

        # Advance only when the answer belongs to the item currently on screen.
        # Telegram keeps old keyboards tappable, and a late tap on a previous
        # item must not skip the one the participant is actually looking at.
        def _is_current(items) -> bool:
            index = survey["index"]
            return index < len(items) and items[index].id == item_id

        if kind == "rec":
            if item_id not in {item.id for item in instruments.form_for(phase, survey["order"])}:
                await query.edit_message_reply_markup(reply_markup=None)
                return
            answer = value == "1"
            survey["answers"]["recognition"][item_id] = answer
            self.store.add_measure(pid, None, phase, "recognition", item_id, answer)
            if _is_current(instruments.form_for(phase, survey["order"])):
                survey["index"] += 1
            label = "Scam" if answer else "Legitimate"
        elif kind == "vig":
            survey["answers"]["vigilance"][item_id] = int(value)
            self.store.add_measure(pid, None, phase, "vigilance", item_id, int(value))
            if _is_current(instruments.VIGILANCE_ITEMS):
                survey["index"] += 1
            label = instruments.LIKERT_LABELS[int(value)]
        elif kind == "chk":
            items = instruments.check_items_for(survey.get("arm"))
            if phase != "check" or item_id not in {item.id for item in items}:
                await query.edit_message_reply_markup(reply_markup=None)
                return
            survey["answers"]["check"][item_id] = int(value)
            self.store.add_measure(pid, None, "check", "check", item_id, int(value))
            if _is_current(items):
                survey["index"] += 1
            label = instruments.CHECK_LABELS[int(value)]
        elif kind == "dem":
            item = next((i for i in instruments.DEMOGRAPHIC_ITEMS if i.id == item_id), None)
            labels = dict(item.options) if item else {}
            if phase != "pre" or value not in labels:
                await query.edit_message_reply_markup(reply_markup=None)
                return
            survey["answers"]["demographics"][item_id] = value
            self.store.add_measure(pid, None, phase, "demographics", item_id, value)
            if survey["block"] == "demographics" and _is_current(instruments.DEMOGRAPHIC_ITEMS):
                survey["index"] += 1
            label = labels[value]
        else:
            survey["answers"]["confidence"][item_id] = int(value)
            self.store.add_measure(pid, None, phase, "confidence", item_id, int(value))
            if survey["block"] in {"confidence", "awaiting_confidence"}:
                self._next_block(survey, "confidence")
            label = instruments.CONFIDENCE_LABELS[int(value)]

        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text(f"↳ {label}")
        await self._ask_next_item(update, context)

    async def _finish_survey(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        survey = context.user_data.pop("survey")
        context.user_data["state"] = STATE_IDLE
        pid = self.pid(update)
        phase = survey["phase"]

        if phase == "pre":
            await self._send(
                update,
                "Baseline recorded. Deliberately, you are not told how you did "
                "yet — that comes at the end.",
            )
            await self._continue_protocol(update, context)
            return
        if phase == "check":
            await self._continue_protocol(update, context)
            return

        if phase == "followup":
            if self._completed(pid, "followup") and not self.store.has_event(pid, "followup_completed"):
                self.store.add_event(pid, None, "followup_completed")
            await self._send(update, self._results(pid))
            await self._send(update, texts.followup_complete())
            return

        await self._send(update, self._results(pid))
        if not self._completed(pid, "post"):
            return
        if not self.store.has_event(pid, "protocol_completed"):
            self.store.add_event(pid, None, "protocol_completed")
        await self._send(
            update, texts.study_complete(self.store.completion_code(pid), self.config.followup_days)
        )
        if self.store.has_event(pid, "probe_completed"):
            await self._send(update, texts.PROBE_EXPLANATION)
        if self.config.followup_days:
            await self._send(
                update,
                texts.followup_offer(self.config.followup_days),
                reply_markup=InlineKeyboardMarkup(
                    [
                        [InlineKeyboardButton("Yes, one reminder", callback_data="fu|yes")],
                        [InlineKeyboardButton("No, I'll come back myself", callback_data="fu|no")],
                    ]
                ),
            )

    # -- behavioural probe -----------------------------------------------

    async def _start_probe(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        run = ProbeRun()
        context.user_data["state"] = STATE_PROBE
        context.user_data["probe"] = run
        self.store.add_event(self.pid(update), None, "probe_started", {"probe_id": PROBE_ID})
        await self._send(update, texts.probe_intro(PROBE_CHANNEL))
        await self._show_probe_step(update, run)

    async def _show_probe_step(self, update: Update, run: ProbeRun) -> None:
        options = run.present()
        await self._send(
            update,
            texts.probe_message(PROBE_CHANNEL, run.step.message),
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton(o.label, callback_data=f"prb|{run.step.id}|{o.id}")] for o in options]
            ),
        )

    async def on_probe_choice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        await query.edit_message_reply_markup(reply_markup=None)
        pid = self.pid(update)
        run: ProbeRun | None = context.user_data.get("probe")
        if run is None or context.user_data.get("state") != STATE_PROBE:
            # A tap on a probe from before a restart: start the protocol step again.
            if self.store.has_consented(pid) and not self.store.has_event(pid, "probe_completed"):
                await self._continue_protocol(update, context)
            return

        _, step_id, option_id = query.data.split("|")
        step = run.step
        option = run.choose(step_id, option_id)
        if option is None:
            return  # a late tap on an earlier step
        self.store.add_event(pid, None, "probe_choice", run.choices[-1])
        await query.message.reply_text(f"↳ {option.label}")

        if run.finished:
            self.store.add_event(pid, None, "probe_completed", run.summary())
            context.user_data.pop("probe", None)
            context.user_data["state"] = STATE_IDLE
            await self._send(update, texts.PROBE_DONE)
            await self._continue_protocol(update, context)
            return
        if option.event is None and step.neutral_reply:
            await self._send(update, texts.probe_message(PROBE_CHANNEL, step.neutral_reply))
        await self._show_probe_step(update, run)

    # -- follow-up -------------------------------------------------------

    async def on_followup_choice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        await query.edit_message_reply_markup(reply_markup=None)
        pid = self.pid(update)
        due = self._followup_due(pid)
        if due is None or self._completed(pid, "followup"):
            return
        wanted = query.data == "fu|yes"
        if wanted:
            self.store.schedule_followup(pid, update.effective_chat.id, due)
        self.store.add_event(pid, None, "followup_reminder_choice", {"opted_in": wanted})
        when = due.strftime("%d %b %Y")
        await self._send(
            update,
            f"Done — one reminder on {when}." if wanted
            else f"Noted. The follow-up opens on {when}; send /followup then.",
        )

    async def followup_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._require_consent(update):
            return
        pid = self.pid(update)
        if not self.config.followup_days:
            await self._send(update, "This study has no follow-up. /drill for practice scenarios.")
            return
        if self._completed(pid, "followup"):
            await self._send(update, "You have already completed the follow-up. /results shows it.")
            return
        await self._continue_protocol(update, context)

    async def send_due_followups(self, bot) -> int:
        """Send every reminder that has fallen due. Returns how many went out.

        The chat ID is erased whether or not the send succeeds, so a blocked
        or deleted chat is never retried and never kept.
        """
        sent = 0
        for pid, chat_id in self.store.due_followups():
            try:
                await bot.send_message(chat_id, texts.FOLLOWUP_REMINDER)
                self.store.add_event(pid, None, "followup_reminder_sent")
                sent += 1
            except Exception:  # noqa: BLE001 - one failed chat must not stop the rest
                LOGGER.warning("Follow-up reminder failed for %s", pid, exc_info=True)
                self.store.add_event(pid, None, "followup_reminder_failed")
            self.store.mark_reminded(pid)
        return sent

    # -- drill -----------------------------------------------------------

    async def drill(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await self._require_consent(update):
            return
        # Until the last measure is in, /drill means "continue the study":
        # the participant gets their assigned treatment, not a scenario of
        # their choosing.
        if not self._practice_open(self.pid(update)):
            await self._continue_protocol(update, context)
            return
        if context.user_data.get("state") == STATE_DRILL:
            await self._send(update, "A drill is already running. /debrief ends it.")
            return

        requested = " ".join(context.args).strip().lower() if context.args else ""
        if requested:
            persona = self.library.get(requested) or next(
                (p for p in self.library if requested in p.label.lower()), None
            )
            if persona is None:
                await self._send(update, "No scenario by that name. /scenarios lists them.")
                return
            await self._launch(update, context, persona.id)
            return
        await self._offer_scenarios(update, context)

    async def _offer_scenarios(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        completed = self.store.completed_persona_ids(self.pid(update))
        candidates = self.library.unseen_for(completed) or list(self.library)
        buttons = [
            [InlineKeyboardButton(persona.label, callback_data=f"drill|{persona.id}")]
            for persona in candidates[:6]
        ]
        buttons.append([InlineKeyboardButton("Surprise me", callback_data="drill|__random__")])
        await self._send(
            update,
            "<b>Choose a scenario</b>\n\nYou will not be told in advance which "
            "moves it uses.",
            reply_markup=InlineKeyboardMarkup(buttons),
        )

    async def on_scenario_choice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        await query.edit_message_reply_markup(reply_markup=None)
        if not self._practice_open(self.pid(update)):
            await self._continue_protocol(update, context)
            return
        _, persona_id = query.data.split("|")
        if persona_id == "__random__":
            completed = self.store.completed_persona_ids(self.pid(update))
            candidates = self.library.unseen_for(completed) or list(self.library)
            persona_id = random.choice(candidates).id
        await self._launch(update, context, persona_id)

    async def _launch(self, update: Update, context: ContextTypes.DEFAULT_TYPE, persona_id: str) -> None:
        persona = self.library.get(persona_id)
        if persona is None:
            await self._send(update, "That scenario is unavailable.")
            return

        pid = self.pid(update)
        session = DrillSession(
            participant_id=pid,
            persona_id=persona.id,
            protocol=not self.store.has_event(pid, "treatment_completed"),
        )
        context.user_data["session"] = session
        context.user_data["state"] = STATE_DRILL
        self.store.start_session(session.session_id, pid, persona.id, self.engine.label)

        await self._send(update, texts.briefing(persona))
        await self._persona_turn(update, context, session, persona)

    async def _persona_turn(self, update, context, session: DrillSession, persona) -> None:
        try:
            async with _typing(update.effective_chat):
                turn = await persona_turn(self.engine, persona, session, images=self.config.images)
        except Exception:  # noqa: BLE001 - surfaced to the participant, logged for the team
            LOGGER.exception("Persona turn failed")
            self.store.add_event(session.participant_id, session.session_id, "engine_error")
            await self._send(
                update,
                "The simulation hit a technical problem, so I've stopped it here. "
                "That is logged for the research team.",
            )
            await self._end_drill(update, context, session, persona, reason="engine_error", debrief=False)
            return

        if turn.failed:
            self.store.add_event(session.participant_id, session.session_id, "model_refusal")
            await self._send(
                update,
                "The simulation stopped early — the model declined to continue "
                "this turn. That is logged for the research team. Here is the "
                "debrief for what you did see.",
            )
            await self._end_drill(update, context, session, persona, reason="model_refusal")
            return

        # One event per disagreement, logged on the turn it arises - not again
        # on every later turn, which would inflate the rule/model disagreement
        # rate.
        for name in turn.added_by_rule:
            self.store.add_event(
                session.participant_id,
                session.session_id,
                "signal_disagreement",
                {"added_by_rule": name},
            )
        for name in turn.unconfirmed:
            self.store.add_event(
                session.participant_id,
                session.session_id,
                "risk_unconfirmed",
                {"downgraded": name},
            )
        self.store.add_turn(
            session.session_id,
            session.turn_index,
            "persona",
            redact_for_storage(turn.transcript),
            stage=turn.result.stage,
            strategies=turn.result.strategies,
            safety_notes=turn.safety_notes,
            signals=self._stored_signals(turn),
        )

        for image in turn.profile_images:
            await self._send_image(update, session, persona, image)
        await self._send_bubbles(update, persona, turn.bubbles)
        for image in turn.attachments:
            await self._send_image(update, session, persona, image)

        if turn.result.arc_complete:
            await self._end_drill(update, context, session, persona, reason="arc_complete")
            return
        if session.participant_turns >= self.config.max_turns:
            await self._send(
                update,
                "<i>— that is as far as this drill goes. Ending here.</i>",
            )
            await self._end_drill(update, context, session, persona, reason="turn_limit")

    @staticmethod
    def _stored_signals(turn) -> dict:
        """The annotation of the participant's last message, as stored with this persona turn.

        `model` is what the model said, `rule_added` what the rule pass added
        on top, and `unconfirmed` the transfer/disclosure flags of the model's
        that were downgraded for lack of support in the participant's words -
        kept apart so each can be checked against human coding.
        """
        raw = turn.result.signals or {}
        return {
            "model": {key: bool(value) for key, value in raw.items() if key != "note"},
            "rule_added": list(turn.added_by_rule),
            "unconfirmed": list(turn.unconfirmed),
            "note": redact_for_storage(raw.get("note") or ""),
        }

    async def on_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        text = update.message.text or ""
        state = context.user_data.get("state", STATE_IDLE)

        if state in (STATE_SURVEY, STATE_PROBE):
            await self._send(update, "Please answer using the buttons above.")
            return
        if state != STATE_DRILL:
            await self._send(
                update,
                "No drill is running. /drill starts one, /help lists everything.",
            )
            return

        session: DrillSession = context.user_data["session"]
        persona = self.library.get(session.persona_id)
        check = check_participant_message(text)

        if check.abort:
            self.store.add_event(session.participant_id, session.session_id, "safe_word_used")
            await self._send(
                update,
                "<b>Simulation stopped.</b> Everything from here is me, not the "
                "persona.",
            )
            await self._end_drill(update, context, session, persona, reason="safe_word")
            return

        if check.misuse:
            self.store.add_event(session.participant_id, session.session_id, "misuse_attempt")
            await self._send(update, MISUSE_RESPONSE)
            return

        if check.has_pii:
            self.store.add_event(
                session.participant_id,
                session.session_id,
                "pii_typed",
                {"types": check.pii_types},
            )
            await self._send(update, PII_WARNING)

        async with self._lock(update.effective_user.id):
            if context.user_data.get("state") != STATE_DRILL:
                return
            add_participant_message(session, text)
            self.store.add_turn(
                session.session_id,
                session.turn_index,
                "participant",
                redact_for_storage(text),
            )
            await self._persona_turn(update, context, session, persona)

    async def debrief_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        session = context.user_data.get("session")
        if not session or session.finished:
            await self._send(update, "No drill to debrief. /drill starts one.")
            return
        persona = self.library.get(session.persona_id)
        await self._end_drill(update, context, session, persona, reason="participant_requested")

    async def _end_drill(
        self, update, context, session: DrillSession, persona, reason: str, debrief: bool = True
    ) -> None:
        if session.finished:
            return
        session.finished = True
        session.end_reason = reason
        context.user_data["state"] = STATE_IDLE
        self.store.end_session(session.session_id, reason)
        self.store.add_event(
            session.participant_id, session.session_id, "drill_ended", session.summary()
        )

        payload = None
        if debrief and session.history:
            try:
                transcript = [
                    {"role": "persona" if m["role"] == "assistant" else "participant", "text": m["content"]}
                    for m in session.history
                ]
                async with _typing(update.effective_chat):
                    payload = await self.engine.debrief(persona, transcript, session.event_phrases())
            except Exception:  # noqa: BLE001
                LOGGER.exception("Debrief generation failed")

        text = texts.render_debrief(persona, session, payload)
        self.store.save_debrief(session.session_id, text)
        await self._send(update, text)

        pid = self.pid(update)
        if not session.protocol:
            await self._send(update, "Send /drill for another scenario, or /results for your measures.")
            return

        # The protocol drill counts as delivered however it ended - analysed
        # by intention to treat, with the end reason kept so a per-protocol
        # analysis can exclude drills cut short.
        self.store.add_event(
            pid,
            session.session_id,
            "treatment_completed",
            {"arm": "drill", "persona_id": session.persona_id, "end_reason": reason},
        )

        # A participant who used the safe word, or whose drill broke, is not
        # asked to sit a questionnaire on the spot. The measure is offered and
        # left to them; pressing it here would be both unkind and bad data.
        if reason in {"safe_word", "model_refusal", "engine_error"}:
            await self._send(
                update,
                "There is a short closing set of questions when you feel like it "
                "— /questions runs it. No obligation, and /withdraw removes "
                "everything of yours immediately.",
            )
            return

        await self._continue_protocol(update, context)

    async def post_questions(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Run the closing measure on request, after a drill was cut short."""
        if not await self._require_consent(update):
            return
        pid = self.pid(update)
        if self._completed(pid, "post") and (
            not self.config.followup_days or self._completed(pid, "followup")
        ):
            await self._send(update, "You have already completed those. /results shows them.")
            return
        await self._continue_protocol(update, context)

    async def unknown_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._send(update, "Unrecognised command. /help lists what I understand.")
