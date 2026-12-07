#!/usr/bin/env python3
"""Export the drill database for analysis.

    python tools/export_data.py --out exports/

Writes one CSV per table plus a JSON bundle, and prints a study-level summary
(pre/post deltas per participant and by arm, outcomes per persona). Participant IDs are
already pseudonymous and message text is already redacted, so the export can
be shared with collaborators without further processing.

`analysis.csv` is the one-row-per-participant file the analysis plan works
from: arm, form order, case, congruence, demographics, pre/post/follow-up
scores (including d' and criterion), near/far/untrained transfer at post,
the treatment check, the probe outcome, and the protocol drill's outcome.
`responses.csv` is the long item-level file for the mixed-effects model.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill import instruments  # noqa: E402
from scamdrill.personas import PersonaLibrary  # noqa: E402
from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.storage import Store  # noqa: E402


def _recognition(measures: list[dict], pid: str, phase: str) -> dict:
    # Later rows overwrite earlier ones, matching Store.measures_for: a
    # re-answered item counts once, with its latest response.
    return {
        m["item_id"]: json.loads(m["response"])
        for m in measures
        if m["participant_id"] == pid and m["phase"] == phase and m["instrument"] == "recognition"
    }


def _scores(
    measures: list[dict], pid: str, phase: str, order: str = "AB"
) -> instruments.Scores | None:
    rows = [m for m in measures if m["participant_id"] == pid and m["phase"] == phase]
    recognition = _recognition(measures, pid, phase)
    vigilance = {
        m["item_id"]: json.loads(m["response"]) for m in rows if m["instrument"] == "vigilance"
    }
    confidence = {
        m["item_id"]: json.loads(m["response"]) for m in rows if m["instrument"] == "confidence"
    }.get(instruments.CONFIDENCE_ITEM.id)
    if not instruments.is_complete(phase, recognition, vigilance, confidence, order=order):
        return None
    return instruments.score(phase, recognition, vigilance, confidence, order=order)


def _mean_deltas(rows: list[dict]) -> dict:
    out = {}
    for key in ("accuracy_delta", "sensitivity_delta", "false_alarm_delta", "vigilance_delta"):
        values = [r["delta"][key] for r in rows if key in r["delta"]]
        out[key] = round(sum(values) / len(values), 3) if values else None
    return out


def _payloads(events: list[dict], pid: str, kind: str) -> list[dict]:
    return [
        json.loads(e["payload"] or "{}")
        for e in events
        if e["participant_id"] == pid and e["kind"] == kind
    ]


def summarise(data: dict[str, list[dict]], scam_types: dict[str, str] | None = None) -> dict:
    """Per-participant and per-arm summary.

    `scam_types` maps persona id to its scam type, which sets each
    participant's near-transfer domain; without it, transfer is not split.
    """
    measures = data["measures"]
    events = data["events"]
    scam_types = scam_types or {}
    participants = {p["participant_id"]: p for p in data["participants"]}
    per_participant = []
    for pid in sorted(participants | {m["participant_id"]: {} for m in measures}):
        info = participants.get(pid, {})
        order = info.get("form_order") or "AB"
        pre, post = _scores(measures, pid, "pre", order), _scores(measures, pid, "post", order)
        followup = _scores(measures, pid, "followup", order)
        demographics = {
            m["item_id"]: json.loads(m["response"])
            for m in measures
            if m["participant_id"] == pid and m["instrument"] == "demographics"
        }
        check = {
            m["item_id"]: json.loads(m["response"])
            for m in measures
            if m["participant_id"] == pid and m["instrument"] == "check"
        }
        persona = info.get("assigned_persona")
        near = instruments.domain_for_scam_type(scam_types.get(persona)) if persona else None
        probes = _payloads(events, pid, "probe_completed")
        drills = [d for d in _payloads(events, pid, "drill_ended") if d.get("protocol", True)]
        readings = _payloads(events, pid, "treatment_completed")
        row = {
            "participant_id": pid,
            "arm": info.get("arm"),
            "form_order": info.get("form_order"),
            "assigned_persona": persona,
            "congruence": info.get("congruence"),
            "near_domain": near,
            "entry_token": info.get("entry_token"),
            "completion_code": info.get("completion_code"),
            "demographics": demographics,
            "check": check,
            "pre": pre.as_dict() if pre else None,
            "post": post.as_dict() if post else None,
            "followup": followup.as_dict() if followup else None,
            "probe": probes[-1] if probes else None,
            "drill": drills[0] if drills else None,
            "reading_seconds": next(
                (r["reading_seconds"] for r in readings if r.get("reading_seconds") is not None), None
            ),
        }
        for phase in ("pre", "post"):
            if row[phase]:
                split = instruments.transfer_scores(
                    phase, _recognition(measures, pid, phase), order, near
                )
                row[f"{phase}_transfer"] = {
                    k: v.as_dict() if v else None for k, v in split.items()
                }
        if pre and post:
            row["delta"] = instruments.compare(pre, post)
        if pre and followup:
            row["followup_delta"] = instruments.compare(pre, followup)
        per_participant.append(row)

    outcomes: dict[str, Counter] = defaultdict(Counter)
    for event in data["events"]:
        if event["kind"] != "drill_ended":
            continue
        payload = json.loads(event["payload"] or "{}")
        # The study outcome is the protocol drill; practice drills afterwards
        # are repeated, self-chosen, and not comparable.
        if not payload.get("protocol", True):
            continue
        outcomes[payload.get("persona_id", "?")][payload.get("outcome", "?")] += 1

    probe_by_arm: dict[str, Counter] = defaultdict(Counter)
    for p in per_participant:
        if p["arm"] and p["probe"]:
            probe_by_arm[p["arm"]][p["probe"]["outcome"]] += 1

    completed = [p for p in per_participant if p.get("delta")]
    by_arm: dict[str, dict] = {}
    for arm in sorted({p["arm"] for p in per_participant if p["arm"]}):
        allocated = [p for p in per_participant if p["arm"] == arm]
        done = [p for p in allocated if p.get("delta")]
        by_arm[arm] = {
            "allocated": len(allocated),
            "completed_pre_and_post": len(done),
            # Descriptive only. The analysis proper is post on pre with arm as
            # a factor and form order as a covariate.
            "mean_deltas": _mean_deltas(done) if done else {},
        }

    return {
        "participants": len(data["participants"]),
        "sessions": len(data["sessions"]),
        "completed_pre_and_post": len(completed),
        "mean_deltas": _mean_deltas(completed) if completed else {},
        "by_arm": by_arm,
        "outcomes_by_persona": {k: dict(v) for k, v in outcomes.items()},
        "probe_outcomes_by_arm": {k: dict(v) for k, v in probe_by_arm.items()},
        "per_participant": per_participant,
    }


def _flat(row: dict) -> dict:
    """One analysis row: nested scores flattened to `phase_measure` columns."""
    flat = {
        key: row[key]
        for key in (
            "participant_id", "arm", "form_order", "assigned_persona", "congruence",
            "near_domain", "entry_token", "completion_code", "reading_seconds",
        )
    }
    for key, value in row["demographics"].items():
        flat[f"dem_{key}"] = value
    for key, value in row["check"].items():
        flat[f"check_{key}"] = value
    for phase in ("pre", "post", "followup"):
        for key, value in (row[phase] or {}).items():
            flat[f"{phase}_{key}"] = value
    for part, scores in (row.get("post_transfer") or {}).items():
        for key in ("d_prime", "sensitivity", "accuracy"):
            flat[f"post_{part}_{key}"] = scores[key] if scores else None
    probe = row["probe"] or {}
    flat["probe_outcome"] = probe.get("outcome")
    flat["probe_first_risk_step"] = probe.get("first_risk_step")
    flat["probe_steps_reached"] = probe.get("steps_reached")
    drill = row["drill"] or {}
    flat["drill_outcome"] = drill.get("outcome")
    flat["drill_stage_reached"] = drill.get("stage_reached")
    flat["drill_end_reason"] = drill.get("end_reason")
    flat["drill_turns"] = drill.get("participant_turns")
    flat["drill_seconds"] = drill.get("seconds")
    return flat


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def responses(data: dict[str, list[dict]]) -> list[dict]:
    """Item-level recognition responses, long format, for a crossed-random-effects model."""
    participants = {p["participant_id"]: p for p in data["participants"]}
    items = {v.id: v for form in (instruments.FORM_A, instruments.FORM_B, instruments.FORM_C) for v in form}
    latest: dict[tuple, dict] = {}
    for m in data["measures"]:
        if m["instrument"] == "recognition" and m["item_id"] in items:
            latest[(m["participant_id"], m["phase"], m["item_id"])] = m
    out = []
    for (pid, phase, item_id), m in latest.items():
        item = items[item_id]
        info = participants.get(pid, {})
        said = json.loads(m["response"])
        out.append(
            {
                "participant_id": pid,
                "arm": info.get("arm"),
                "form_order": info.get("form_order"),
                "phase": phase,
                "item_id": item_id,
                "pair": item.pair,
                "domain": item.domain,
                "is_scam": int(item.is_scam),
                "said_scam": int(said),
                "correct": int(said == item.is_scam),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "scamdrill.sqlite3")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "exports")
    parser.add_argument("--cases", type=Path, default=PROJECT_ROOT / "data" / "cases")
    args = parser.parse_args()

    if not args.db.is_file():
        print(f"No database at {args.db}", file=sys.stderr)
        return 1

    store = Store(args.db)
    data = store.export()
    store.close()

    args.out.mkdir(parents=True, exist_ok=True)
    for table, rows in data.items():
        _write_csv(args.out / f"{table}.csv", rows)

    (args.out / "bundle.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    library = PersonaLibrary.from_directory(args.cases) if args.cases.is_dir() else []
    summary = summarise(data, {p.id: p.scam_type for p in library})
    _write_csv(args.out / "analysis.csv", [_flat(row) for row in summary["per_participant"]])
    _write_csv(args.out / "responses.csv", responses(data))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Exported to {args.out}")
    print(f"  participants: {summary['participants']}  sessions: {summary['sessions']}")
    print(f"  with both pre and post measures: {summary['completed_pre_and_post']}")
    if summary["mean_deltas"]:
        print(f"  mean deltas: {summary['mean_deltas']}")
    for arm, stats in summary["by_arm"].items():
        print(
            f"  arm {arm}: {stats['allocated']} allocated, "
            f"{stats['completed_pre_and_post']} completed, mean deltas {stats['mean_deltas']}"
        )
    for persona, counts in summary["outcomes_by_persona"].items():
        print(f"  {persona}: {counts}")
    for arm, counts in summary["probe_outcomes_by_arm"].items():
        print(f"  probe, arm {arm}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
