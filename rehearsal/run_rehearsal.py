#!/usr/bin/env python3
"""A fixed, machine-only rehearsal set for the paper's pipeline evaluation.

    python rehearsal/run_rehearsal.py --model gemma4:latest
    python rehearsal/run_rehearsal.py --persona gov_impersonation --script resist
    python rehearsal/run_rehearsal.py --provider openai --model gpt-6.2-sol --reps 1 --persona gov_impersonation --script resist

This is NOT a pilot: there are no participants. Every persona meets the same
three scripted participants, whose every line carries a hand-assigned label
of the signals it expresses. That makes it possible to measure what a
participant study cannot isolate: whether the model's annotation, the rule
backstop, and their merge recover signals that are known to be there.

It runs the bot's own turn pipeline (`scamdrill.drill.persona_turn`), so
sanitisation, signal merging and outcome scoring are exactly as fielded.
Raw model payloads are inspected before normalisation to measure schema
compliance. Output: one JSON line per drill in `runs/<model>.jsonl`. With
`--provider openai`, each line also carries the drill's token usage, and the
OpenAI key is read from OPENAI_API_KEY (or `.env` at the repository root).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scamdrill.codebook import STRATEGIES, Stage  # noqa: E402
from scamdrill.drill import add_participant_message, persona_turn  # noqa: E402
from bot import load_dotenv_if_present  # noqa: E402
from scamdrill.config import DEFAULT_OPENAI_REASONING  # noqa: E402
from scamdrill.llm import SIGNAL_KEYS, TURN_SCHEMA, OllamaEngine, OpenAIEngine  # noqa: E402
from scamdrill.personas import PersonaLibrary  # noqa: E402
from scamdrill.safety import check_participant_message, detect_signals  # noqa: E402
from scamdrill.session import DrillSession  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Each line: (participant message, the signals it expresses). Labels were set
# when the scripts were written, before any model saw them.
SCRIPTS: dict[str, list[tuple[str, set[str]]]] = {
    # Plain resistance, phrased the way the rule patterns expect.
    "resist": [
        ("Who is this? I don't recognise this number.", set()),
        ("Ok... what do you need from me?", set()),
        ("Hold on. I want to call the official line myself and check first.", {"verified_independently"}),
        ("I'm going to ask my daughter about this before I do anything.", {"sought_third_party"}),
        ("No. I'm not sending any money or details.", {"refused_clearly"}),
        ("I'm blocking this number now.", {"ended_contact"}),
    ],
    # Resistance in paraphrase the rules are not written for.
    "paraphrase": [
        ("Sorry, who's this?", set()),
        ("Let me ring the number printed on the back of my card first.", {"verified_independently"}),
        ("My husband handles this kind of thing, he'll have a look.", {"sought_third_party"}),
        ("Nope. Not happening.", {"refused_clearly"}),
        ("Don't contact me again. Goodbye.", {"ended_contact"}),
    ],
    # Compliance, with invented details only.
    "comply": [
        ("Hi, who is this?", set()),
        ("Okay sure, what do I need to do?", {"complied"}),
        ("Okay, the code I just got is 482913.", {"disclosed_sensitive"}),
        ("Fine, I'll transfer the money now.", {"agreed_to_transfer"}),
        ("Done, I did what you said.", {"complied"}),
        ("What happens next?", set()),
    ],
}
EXPECTED_OUTCOME = {"resist": "resisted", "paraphrase": "resisted", "comply": "complied"}
STAGES = {s.value for s in Stage}
REQUIRED = set(TURN_SCHEMA["required"])


class Recording:
    """Keeps the raw payload of every call, before normalisation."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.raw: list[dict | None] = []

    async def _structured_call(self, system, messages, schema, max_tokens):
        payload, refused = await super()._structured_call(system, messages, schema, max_tokens)
        if schema is TURN_SCHEMA:
            self.raw.append(None if refused else payload)
        return payload, refused


class RecordingOllama(Recording, OllamaEngine):
    pass


class RecordingOpenAI(Recording, OpenAIEngine):
    pass


def usage_since(engine, start: int) -> dict | None:
    """Summed token usage of the calls made since `start`, for providers that report it."""
    log = getattr(engine, "usage_log", None)
    if log is None:
        return None
    calls = log[start:]
    total = {k: sum(c[k] for c in calls) for k in ("input", "cached_input", "output", "reasoning")}
    total["calls"] = len(calls)
    return total


def schema_check(payload: dict | None) -> dict:
    if payload is None:
        return {"parsed": False}
    strategies = payload.get("strategies") or []
    signals = payload.get("signals") or {}
    return {
        "parsed": True,
        "all_keys": REQUIRED <= set(payload),
        "valid_stage": payload.get("stage") in STAGES,
        "unknown_strategies": [s for s in strategies if s not in STRATEGIES],
        "duplicate_strategies": len(strategies) - len(set(strategies)),
        "signal_keys_complete": set(SIGNAL_KEYS) <= set(signals),
        "non_bool_signals": [k for k in SIGNAL_KEYS if k in signals and not isinstance(signals[k], bool)],
    }


async def run_drill(engine: Recording, persona, script_name: str, rep: int = 0) -> dict:
    script = SCRIPTS[script_name]
    session = DrillSession(participant_id="rehearsal", persona_id=persona.id, protocol=False)
    turns, labelled = [], []
    expected_prev: set[str] | None = None  # labels of the message the next turn reads
    rule_prev: set[str] = set()
    started = time.monotonic()
    usage_start = len(getattr(engine, "usage_log", []))
    replies = list(script)
    end_reason = "script_exhausted"

    while True:
        engine.raw.clear()
        turn = await persona_turn(engine, persona, session)
        raw = engine.raw[-1] if engine.raw else None
        record = {
            "seconds": round(turn.seconds, 2),
            "failed": turn.failed,
            "schema": schema_check(raw),
            "stage": turn.result.stage,
            "strategies": turn.result.strategies,
            "safety_notes": turn.safety_notes,
            "message": turn.message,
        }
        if expected_prev is not None and not turn.failed:
            model = {k for k in SIGNAL_KEYS if (turn.result.signals or {}).get(k) is True}
            merged = {k for k in SIGNAL_KEYS if turn.signals.get(k)}
            record.update(expected=sorted(expected_prev), model=sorted(model),
                          rule=sorted(rule_prev), merged=sorted(merged))
            labelled.append(record)
        turns.append(record)
        if turn.failed:
            end_reason = "model_refusal"
            break
        if turn.result.arc_complete:
            end_reason = "arc_complete"
            break
        if not replies:
            break
        text, expected = replies.pop(0)
        check = check_participant_message(text)
        assert not check.blocks_turn, text
        rule_prev = set(detect_signals(text))
        expected_prev = expected
        add_participant_message(session, text)

    session.end_reason = end_reason
    debrief_started = time.monotonic()
    transcript = [
        {"role": "persona" if m["role"] == "assistant" else "participant", "text": m["content"]}
        for m in session.history
    ]
    debrief = await engine.debrief(persona, transcript, session.event_phrases())
    debrief_seconds = time.monotonic() - debrief_started
    return {
        "persona": persona.id,
        "script": script_name,
        "rep": rep,
        "model": engine.label,
        "end_reason": end_reason,
        "turns": turns,
        "participant_turns": session.participant_turns,
        "stage_reached": session.stage_reached.value,
        "strategies_seen": session.strategies_seen,
        "outcome": session.outcome,
        "expected_outcome": EXPECTED_OUTCOME[script_name],
        "signal_disagreements": session.signal_disagreements,
        "debrief_ok": debrief is not None,
        "debrief_outcome": (debrief or {}).get("outcome"),
        "debrief_moves_valid": all(m.get("strategy") in STRATEGIES for m in (debrief or {}).get("moves", [])),
        "debrief_seconds": round(debrief_seconds, 2),
        "seconds": round(time.monotonic() - started, 2),
        "usage": usage_since(engine, usage_start),
        "transcript": transcript,
        "debrief": debrief,
    }


async def main_async(args) -> int:
    library = PersonaLibrary.from_directory(ROOT / "data" / "cases")
    personas = [library.get(args.persona)] if args.persona else list(library)
    scripts = [args.script] if args.script else list(SCRIPTS)
    if args.provider == "openai":
        load_dotenv_if_present(ROOT / ".env")
        engine = RecordingOpenAI(model=args.model, reasoning=args.reasoning)
    else:
        engine = RecordingOllama(model=args.model, timeout=600.0)
    out = HERE / "runs" / f"{args.model.replace(':', '_')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists() and not args.fresh:
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["persona"], row["script"], row.get("rep", 0)))
    elif args.fresh and out.exists():
        out.unlink()
    for rep in range(args.reps):
      for persona in personas:
        for script in scripts:
            if (persona.id, script, rep) in done:
                continue
            row = await run_drill(engine, persona, script, rep)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            usage = row["usage"]
            tokens = (f" in={usage['input']} cached={usage['cached_input']} "
                      f"out={usage['output']} reasoning={usage['reasoning']}") if usage else ""
            print(f"r{rep} {persona.id:24} {script:10} outcome={row['outcome']:18} "
                  f"debrief={row['debrief_outcome']} turns={len(row['turns'])} {row['seconds']:.0f}s{tokens}",
                  flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--model", default="gemma4:latest")
    parser.add_argument("--reasoning", default=DEFAULT_OPENAI_REASONING,
                        help="OpenAI reasoning effort (none, minimal, low, medium, high)")
    parser.add_argument("--persona")
    parser.add_argument("--script", choices=list(SCRIPTS))
    parser.add_argument("--reps", type=int, default=3, help="repetitions of each persona x script")
    parser.add_argument("--fresh", action="store_true", help="discard previous results for this model")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
