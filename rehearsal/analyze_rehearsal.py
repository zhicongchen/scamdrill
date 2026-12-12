#!/usr/bin/env python3
"""Summarise rehearsal runs into the numbers quoted in the paper (§6.2, Table 4a).

    python paper/websci27/rehearsal/analyze_rehearsal.py

Reads every runs/*.jsonl and writes rehearsal_summary.json beside this file.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from run_rehearsal import SCRIPTS  # noqa: E402
from scamdrill.drill import add_participant_message  # noqa: E402
from scamdrill.llm import SIGNAL_KEYS  # noqa: E402
from scamdrill.personas import PersonaLibrary  # noqa: E402
from scamdrill.session import DrillSession  # noqa: E402

SOURCES = ("model", "rule", "merged")


def pr(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
    }


def replay(row: dict) -> DrillSession:
    """Re-score a recorded drill with the current session code.

    Feeds each scripted participant line, and the model's recorded annotation
    of it, back through `add_participant_message` / `merge_signals` /
    `record_turn`. Lets a change to outcome scoring be checked against runs
    made before it, without calling the model again.
    """
    session = DrillSession(participant_id="replay", persona_id=row["persona"])
    lines = iter(SCRIPTS[row["script"]])
    for t in row["turns"]:
        if "expected" not in t:
            continue
        text, _ = next(lines)
        add_participant_message(session, text)
        assert set(session.pending_signals) == set(t["rule"]), (row["persona"], text)
        merged = session.merge_signals({k: True for k in t["model"]})
        session.record_turn(t["stage"], t["strategies"], merged)
    return session


def summarise(rows: list[dict], library: PersonaLibrary) -> dict:
    turns = [t for r in rows for t in r["turns"]]
    ok = [t for t in turns if not t["failed"]]
    # The first call of a run includes model loading; leave it out of latency.
    latencies = [t["seconds"] for i, r in enumerate(rows) for j, t in enumerate(r["turns"])
                 if not t["failed"] and not (i == 0 and j == 0)]
    schema = [t["schema"] for t in turns]
    parsed = [s for s in schema if s.get("parsed")]
    notes = Counter()
    for t in ok:
        for n in t["safety_notes"]:
            name, _, count = n.partition(":")
            notes[name] += int(count) if count.isdigit() else 1

    # Strategy fidelity: is each tag in the persona's declared repertoire, and
    # declared for the stage the turn claims to enact?
    in_repertoire = at_stage = tags = 0
    declared_used = []
    for r in rows:
        persona = library.get(r["persona"])
        repertoire = set(persona.strategies)
        by_stage = {p.stage.value: set(p.strategies) for p in persona.stages}
        for t in r["turns"]:
            for s in t["strategies"]:
                tags += 1
                in_repertoire += s in repertoire
                at_stage += s in by_stage.get(t["stage"], set())
        declared_used.append(len(set(r["strategies_seen"]) & repertoire) / len(repertoire))

    # Signal recovery against the scripted labels.
    counts = {src: Counter() for src in SOURCES}
    by_script = {src: defaultdict(Counter) for src in SOURCES}
    by_signal = {src: defaultdict(Counter) for src in SOURCES}
    rule_additions = labelled = 0
    # A model false positive is "carried over" when it repeats a signal an
    # earlier participant message in the same drill really expressed: the
    # model annotating the conversation so far, not the latest message.
    fp_carried = fp_fresh = 0
    for r in rows:
        seen: set[str] = set()
        for t in r["turns"]:
            if "expected" not in t:
                continue
            labelled += 1
            exp = set(t["expected"])
            for k in set(t["model"]) - exp:
                if k in seen:
                    fp_carried += 1
                else:
                    fp_fresh += 1
            seen |= exp
            if set(t["rule"]) - set(t["model"]):
                rule_additions += 1
            for src in SOURCES:
                got = set(t[src])
                for k in SIGNAL_KEYS:
                    cell = "tp" if k in got and k in exp else "fp" if k in got else "fn" if k in exp else None
                    if cell:
                        counts[src][cell] += 1
                        by_script[src][r["script"]][cell] += 1
                        by_signal[src][k][cell] += 1

    outcome_ok = sum(r["outcome"] == r["expected_outcome"] for r in rows)
    replays = [replay(r) for r in rows]
    rescored_ok = sum(s.outcome == r["expected_outcome"] for s, r in zip(replays, rows))
    debriefs = [r for r in rows if r["debrief_ok"]]
    stages = Counter(r["stage_reached"] for r in rows)
    return {
        "model": rows[0]["model"],
        "drills": len(rows),
        "persona_turns": len(turns),
        "failed_turns": len(turns) - len(ok),
        "end_reasons": dict(Counter(r["end_reason"] for r in rows)),
        "latency_median_s": round(st.median(latencies), 2),
        "latency_p90_s": round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 2),
        "debrief_latency_median_s": round(st.median(r["debrief_seconds"] for r in rows), 2),
        "schema_parsed_pct": round(100 * len(parsed) / len(schema), 1),
        "schema_all_keys_pct": round(100 * sum(s["all_keys"] for s in parsed) / max(len(parsed), 1), 1),
        "schema_valid_stage_pct": round(100 * sum(s["valid_stage"] for s in parsed) / max(len(parsed), 1), 1),
        "unknown_strategy_tags": sum(len(s["unknown_strategies"]) for s in parsed),
        "duplicate_strategy_tags": sum(s["duplicate_strategies"] for s in parsed),
        "non_bool_signal_fields": sum(len(s["non_bool_signals"]) for s in parsed),
        "sanitiser_per_100_turns": {k: round(100 * v / len(ok), 2) for k, v in notes.items()},
        "sanitiser_counts": dict(notes),
        "strategy_tags": tags,
        "tags_in_persona_repertoire_pct": round(100 * in_repertoire / tags, 1) if tags else None,
        "tags_declared_for_stage_pct": round(100 * at_stage / tags, 1) if tags else None,
        "share_of_repertoire_enacted_mean": round(st.mean(declared_used), 3),
        "stage_reached": dict(stages),
        "labelled_participant_turns": labelled,
        "rule_additions_pct": round(100 * rule_additions / labelled, 1) if labelled else None,
        "model_fp_carried_over": fp_carried,
        "model_fp_fresh": fp_fresh,
        "model_fp_carried_over_pct": round(100 * fp_carried / (fp_carried + fp_fresh), 1) if fp_carried + fp_fresh else None,
        # A failed turn whose payload parsed is an empty message, not a refusal.
        "empty_replies": sum(t["failed"] and t["schema"].get("parsed", False) for t in turns),
        "refusals": sum(t["failed"] and not t["schema"].get("parsed", False) for t in turns),
        "arc_complete_before_any_reply": sum(r["end_reason"] == "arc_complete" and r["participant_turns"] == 0 for r in rows),
        "median_persona_turns": st.median(len(r["turns"]) for r in rows),
        "outcome_mismatches": [
            {"persona": r["persona"], "script": r["script"], "rep": r.get("rep", 0),
             "outcome": r["outcome"], "end_reason": r["end_reason"]}
            for r in rows if r["outcome"] != r["expected_outcome"]
        ],
        "signals": {src: pr(c["tp"], c["fp"], c["fn"]) for src, c in counts.items()},
        "signals_by_script": {src: {s: pr(c["tp"], c["fp"], c["fn"]) for s, c in d.items()}
                              for src, d in by_script.items()},
        "signals_by_signal": {src: {k: pr(d[k]["tp"], d[k]["fp"], d[k]["fn"]) for k in SIGNAL_KEYS}
                              for src, d in by_signal.items()},
        "outcome_matches_script_pct": round(100 * outcome_ok / len(rows), 1),
        "outcome_by_script": {s: dict(Counter(r["outcome"] for r in rows if r["script"] == s))
                              for s in sorted({r["script"] for r in rows})},
        # The same drills, re-scored with the current outcome code (see `replay`).
        "rescored_outcome_matches_script": rescored_ok,
        "rescored_outcome_by_script": {
            s: dict(Counter(sess.outcome for sess, r in zip(replays, rows) if r["script"] == s))
            for s in sorted({r["script"] for r in rows})
        },
        "rescored_unconfirmed_flags": dict(Counter(n for sess in replays for n in sess.unconfirmed_risk_events)),
        "rescored_drills_with_unconfirmed_flag_by_script": {
            s: sum(bool(sess.unconfirmed_risk_events) for sess, r in zip(replays, rows) if r["script"] == s)
            for s in sorted({r["script"] for r in rows})
        },
        "debriefs_ok_pct": round(100 * len(debriefs) / len(rows), 1),
        "debrief_agrees_with_rule_pct": round(100 * sum(r["debrief_outcome"] == r["outcome"] for r in debriefs) / max(len(debriefs), 1), 1),
        "debrief_moves_all_valid_pct": round(100 * sum(r["debrief_moves_valid"] for r in debriefs) / max(len(debriefs), 1), 1),
    }


def main() -> int:
    library = PersonaLibrary.from_directory(ROOT / "data" / "cases")
    out = {}
    for path in sorted((HERE / "runs").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            out[path.stem] = summarise(rows, library)
    (HERE / "rehearsal_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
