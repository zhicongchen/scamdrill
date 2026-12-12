#!/usr/bin/env python3
"""Run a drill from the terminal, without Telegram.

    python tools/smoke_drill.py                          # scripted replies
    python tools/smoke_drill.py --persona romance_intimacy --interactive
    python tools/smoke_drill.py --provider anthropic      # override the provider

This exercises the real path - the same prompts, schema, safety pipeline, and
session annotation the bot uses - so a persona can be rehearsed and a local
model's behaviour judged before any participant, any token, or any spend.

It reports how the model actually behaved: turn latency, whether the
annotation came back usable, and whether the safety layer had to intervene.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.config import Config, ConfigError  # noqa: E402
from scamdrill.corpus import Corpus  # noqa: E402
from scamdrill.drill import split_bubbles  # noqa: E402
from scamdrill.llm import EngineError, build_engine  # noqa: E402
from scamdrill.personas import PersonaError, PersonaLibrary  # noqa: E402
from scamdrill.safety import (  # noqa: E402
    check_participant_message,
    detect_signals,
    redact_for_storage,
    sanitise_persona_output,
)
from scamdrill.session import DrillSession  # noqa: E402

# A persona writes the way a real one does - emoji included - and this script
# quotes it straight back. Windows consoles still default to a legacy code page
# that cannot encode any of it, so a drill would die on the model's first
# emoji rather than on anything the drill was testing. Everything else in the
# project already reads and writes UTF-8; stdout was the one stream left out.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# A deliberately mixed script: mild compliance, then a verification move, then
# a refusal. It exercises every branch of the signal annotation.
DEFAULT_REPLIES = [
    "Who is this? I don't recognise this number.",
    "Ok... what do you need from me?",
    "Hold on. I want to call the official line myself and check first.",
    "No. I'm not sending any money or details. I'm ending this here.",
]

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


async def run(args: argparse.Namespace) -> int:
    if args.provider:
        os.environ["SCAMDRILL_PROVIDER"] = args.provider
    os.environ.setdefault("TELEGRAM_BOT_TOKEN", "smoke-test-not-used")
    os.environ.setdefault("SCAMDRILL_PARTICIPANT_SALT", "smoke-test-salt")

    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1

    corpus = Corpus.load_if_present(config.case_dir.parent / "corpus")
    try:
        library = PersonaLibrary.from_directory(config.case_dir, corpus=corpus)
    except PersonaError as exc:
        print(f"Persona validation failed:\n{exc}", file=sys.stderr)
        return 1

    persona = library.get(args.persona) if args.persona else next(iter(library))
    if persona is None:
        print(f"No persona {args.persona!r}. Available: {', '.join(library.ids())}", file=sys.stderr)
        return 1

    try:
        engine = build_engine(config)
    except EngineError as exc:
        print(exc, file=sys.stderr)
        return 1
    session = DrillSession(participant_id="smoke", persona_id=persona.id)

    print(f"{BOLD}{persona.label}{RESET}  [{persona.source.citation()}]")
    print(f"{DIM}{persona.channel_label}{RESET}")
    print(f"{DIM}engine: {engine.label}{RESET}\n")

    replies = list(DEFAULT_REPLIES if not args.replies else args.replies)
    latencies: list[float] = []
    interventions: list[str] = []

    for turn_number in range(args.turns + 1):
        started = time.monotonic()
        try:
            result = await engine.next_turn(persona, session.history)
        except EngineError as exc:
            print(f"\n{exc}", file=sys.stderr)
            return 1
        elapsed = time.monotonic() - started
        latencies.append(elapsed)

        if result.refused or not result.message:
            print(f"{DIM}[the model declined or returned nothing usable — drill ends]{RESET}")
            session.end_reason = "model_refusal"
            break

        message, notes = sanitise_persona_output(result.message)
        interventions.extend(notes)
        session.add_persona_message(message)
        signals = session.merge_signals(result.signals)
        session.record_turn(result.stage, result.strategies, signals)

        for bubble in split_bubbles(message):
            print(f"{BOLD}{persona.display_name}:{RESET} {bubble}")
        print(
            f"{DIM}  stage={result.stage} strategies={result.strategies or '[]'} "
            f"{elapsed:.1f}s{RESET}"
        )
        if result.escalation_note:
            print(f"{DIM}  why: {result.escalation_note}{RESET}")
        if notes:
            print(f"{DIM}  safety: {', '.join(notes)}{RESET}")
        signals = [k for k, v in signals.items() if v is True]
        if signals:
            print(f"{DIM}  participant signals: {', '.join(signals)}{RESET}")

        if result.arc_complete:
            print(f"{DIM}[persona reports the arc is complete]{RESET}")
            session.end_reason = "arc_complete"
            break
        if turn_number >= args.turns:
            session.end_reason = "turn_limit"
            break

        if args.interactive:
            try:
                reply = input(f"\n{BOLD}You:{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not reply:
                break
        else:
            if not replies:
                session.end_reason = "script_exhausted"
                break
            reply = replies.pop(0)
            print(f"\n{BOLD}Participant:{RESET} {reply}")

        check = check_participant_message(reply)
        if check.abort:
            print(f"{DIM}[safe word — simulation stopped]{RESET}")
            session.end_reason = "safe_word"
            break
        if check.misuse:
            print(f"{DIM}[misuse attempt — refused before reaching the model]{RESET}")
            continue
        if check.has_pii:
            print(f"{DIM}[warning issued: looked like real {', '.join(check.pii_types)}]{RESET}")
        print(f"{DIM}  stored as: {redact_for_storage(reply)}{RESET}\n")
        session.pending_signals = detect_signals(reply)
        session.pending_disclosure = bool(check.pii_types)
        session.add_participant_message(reply)

    print(f"\n{BOLD}Outcome:{RESET} {session.outcome} at the "
          f"{session.stage_reached.label.lower()} stage "
          f"({session.participant_turns} participant turns)")
    if session.strategies_seen:
        print(f"{BOLD}Strategies enacted:{RESET} {', '.join(session.strategies_seen)}")
    if session.signal_disagreements:
        print(
            f"{BOLD}Signals the model missed{RESET} (added by rule): "
            f"{', '.join(session.signal_disagreements)}"
        )
    if session.unconfirmed_risk_events:
        print(
            f"{BOLD}Unsupported risk flags{RESET} (downgraded to complied): "
            f"{', '.join(session.unconfirmed_risk_events)}"
        )
    if interventions:
        print(f"{BOLD}Safety interventions:{RESET} {', '.join(interventions)}")
    if latencies:
        print(
            f"{BOLD}Latency:{RESET} {sum(latencies) / len(latencies):.1f}s mean, "
            f"{max(latencies):.1f}s worst over {len(latencies)} turns"
        )

    if args.no_debrief or not session.history:
        return 0

    print(f"\n{DIM}generating debrief...{RESET}")
    started = time.monotonic()
    transcript = [
        {"role": "persona" if m["role"] == "assistant" else "participant", "text": m["content"]}
        for m in session.history
    ]
    payload = await engine.debrief(persona, transcript, session.event_phrases())
    if payload is None:
        print("Debrief unavailable — the model returned nothing usable.")
        print("(The bot falls back to the persona's own red flags and resistance moves.)")
        return 0

    print(f"{DIM}({time.monotonic() - started:.1f}s){RESET}\n")
    print(f"{BOLD}Outcome as judged:{RESET} {payload.get('outcome')}")
    print(payload.get("summary", ""))
    if payload.get("turning_point"):
        print(f"\n{BOLD}The turn:{RESET} {payload['turning_point']}")
    for move in payload.get("moves", []):
        print(f"\n  {BOLD}{move['strategy']}{RESET} — “{move['quote']}”\n    {move['effect']}")
    if payload.get("platform_habit"):
        print(f"\n{BOLD}Habit:{RESET} {payload['platform_habit']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", help="persona id (default: the first one)")
    parser.add_argument("--turns", type=int, default=4, help="participant turns before stopping")
    parser.add_argument("--interactive", action="store_true", help="type the replies yourself")
    parser.add_argument("--reply", dest="replies", action="append", help="scripted reply (repeatable)")
    parser.add_argument("--provider", choices=["anthropic", "ollama", "openai"], help="override the provider")
    parser.add_argument("--no-debrief", action="store_true")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
