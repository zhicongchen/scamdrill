#!/usr/bin/env python3
"""Annotation-agreement check: human coding of drill transcripts against the bot.

The behavioural outcome and the turn-level analysis both rest on the bot's
own annotation - the model's reading of each participant message, plus the
rule pass - and on the model's stage and strategy tags for its own turns.
This tool measures how far that annotation can be trusted.

    python tools/coding_sample.py sample --sessions 30 --out coding/
    python tools/coding_sample.py score coding/key.json coder_a/participant_turns.csv [coder_b/...]

`sample` draws protocol drill sessions at random and writes two blank coding
sheets - one row per participant message (the seven signals), one row per
persona message (stage and the twelve strategies) - plus `key.json`, which
holds the bot's labels and is not given to coders. Coders fill a sheet with 1
for present and leave it blank or 0 otherwise; for stage they write the stage
name.

`score` reports Cohen's kappa per label: each coder against the bot (model
alone, and model plus rule pass, for signals), and coder against coder when
two sheets are given.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.codebook import STRATEGIES, Stage  # noqa: E402
from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.llm import SIGNAL_KEYS  # noqa: E402

STRATEGY_KEYS = list(STRATEGIES)


def cohen_kappa(a: list, b: list) -> float | None:
    """Cohen's kappa for two raters over the same units. None when undefined."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if expected == 1:
        return 1.0 if observed == 1 else None
    return round((observed - expected) / (1 - expected), 3)


def _protocol_sessions(conn: sqlite3.Connection) -> list[str]:
    ids = []
    for row in conn.execute("SELECT session_id, payload FROM events WHERE kind = 'drill_ended'"):
        payload = json.loads(row["payload"] or "{}")
        if payload.get("protocol", True) and payload.get("participant_turns", 0) > 0:
            ids.append(row["session_id"])
    return sorted(set(ids))


def sample(db: Path, out: Path, sessions: int, seed: int) -> int:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        pool = _protocol_sessions(conn)
        chosen = sorted(random.Random(seed).sample(pool, min(sessions, len(pool))))
        participant_rows, persona_rows = [], []
        key = {"participant": {}, "persona": {}, "sessions": chosen, "seed": seed}
        for session_id in chosen:
            turns = list(
                conn.execute("SELECT * FROM turns WHERE session_id = ? ORDER BY id", (session_id,))
            )
            previous_persona = ""
            for position, turn in enumerate(turns):
                unit = f"{session_id}:{turn['id']}"
                if turn["role"] == "persona":
                    persona_rows.append(
                        {"unit_id": unit, "session_id": session_id, "persona_message": turn["text"],
                         "stage": "", **{k: "" for k in STRATEGY_KEYS}}
                    )
                    key["persona"][unit] = {
                        "stage": turn["stage"],
                        "strategies": json.loads(turn["strategies"] or "[]"),
                    }
                    previous_persona = turn["text"]
                    continue
                # The annotation of a participant message is stored on the
                # persona turn that answers it.
                reply = next((t for t in turns[position + 1:] if t["role"] == "persona"), None)
                stored = json.loads(reply["signals"]) if reply is not None and reply["signals"] else None
                participant_rows.append(
                    {"unit_id": unit, "session_id": session_id, "persona_message_before": previous_persona,
                     "participant_message": turn["text"], **{k: "" for k in SIGNAL_KEYS}}
                )
                if stored is not None:
                    model = {k: bool(stored["model"].get(k)) for k in SIGNAL_KEYS}
                    # Mirror `DrillSession.merge_signals`: rules add, and an
                    # unsupported transfer/disclosure flag becomes `complied`.
                    unconfirmed = set(stored.get("unconfirmed", []))
                    merged = {k: (model[k] or k in stored["rule_added"]) and k not in unconfirmed
                              for k in SIGNAL_KEYS}
                    if unconfirmed:
                        merged["complied"] = True
                    key["participant"][unit] = {"model": model, "merged": merged}
    finally:
        conn.close()

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("participant_turns", participant_rows), ("persona_turns", persona_rows)):
        if not rows:
            continue
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(
        f"Sampled {len(chosen)} of {len(pool)} protocol sessions: "
        f"{len(participant_rows)} participant and {len(persona_rows)} persona messages -> {out}"
    )
    print("Give coders the CSVs only; key.json holds the bot's labels.")
    return 0


def _read_sheet(path: Path) -> tuple[str, dict[str, dict]]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    kind = "participant" if rows and "participant_message" in rows[0] else "persona"
    return kind, {row["unit_id"]: row for row in rows}


def _flag(cell: str | None) -> bool:
    return (cell or "").strip().lower() in {"1", "y", "yes", "true", "x"}


def score(key_path: Path, sheets: list[Path]) -> dict:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    coded = [_read_sheet(path) for path in sheets]
    kinds = {kind for kind, _ in coded}
    if len(kinds) != 1:
        raise SystemExit("Score one kind of sheet at a time (participant or persona).")
    kind = kinds.pop()
    report: dict = {"kind": kind, "coders": [str(p) for p in sheets], "labels": {}}

    if kind == "participant":
        units = sorted(set(key["participant"]).intersection(*[set(rows) for _, rows in coded]))
        for label in SIGNAL_KEYS:
            entry = {"n": len(units)}
            for index, (_, rows) in enumerate(coded):
                human = [_flag(rows[u].get(label)) for u in units]
                entry[f"coder{index + 1}_vs_model"] = cohen_kappa(
                    human, [key["participant"][u]["model"][label] for u in units]
                )
                entry[f"coder{index + 1}_vs_model_plus_rules"] = cohen_kappa(
                    human, [key["participant"][u]["merged"][label] for u in units]
                )
                entry[f"coder{index + 1}_prevalence"] = round(sum(human) / len(units), 3) if units else None
            if len(coded) == 2:
                entry["coder1_vs_coder2"] = cohen_kappa(
                    [_flag(coded[0][1][u].get(label)) for u in units],
                    [_flag(coded[1][1][u].get(label)) for u in units],
                )
            report["labels"][label] = entry
    else:
        units = sorted(set(key["persona"]).intersection(*[set(rows) for _, rows in coded]))
        stages = {s.value for s in Stage}
        for label in ["stage", *STRATEGY_KEYS]:
            entry = {"n": len(units)}

            def human_values(rows, label=label):
                if label == "stage":
                    return [(rows[u].get("stage") or "").strip().lower() for u in units]
                return [_flag(rows[u].get(label)) for u in units]

            bot = (
                [key["persona"][u]["stage"] for u in units]
                if label == "stage"
                else [label in key["persona"][u]["strategies"] for u in units]
            )
            for index, (_, rows) in enumerate(coded):
                values = human_values(rows)
                if label == "stage":
                    unknown = sorted({v for v in values if v and v not in stages})
                    if unknown:
                        entry[f"coder{index + 1}_unknown_stages"] = unknown
                entry[f"coder{index + 1}_vs_model"] = cohen_kappa(values, bot)
            if len(coded) == 2:
                entry["coder1_vs_coder2"] = cohen_kappa(human_values(coded[0][1]), human_values(coded[1][1]))
            report["labels"][label] = entry
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="draw sessions and write blank coding sheets")
    s.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "scamdrill.sqlite3")
    s.add_argument("--out", type=Path, default=PROJECT_ROOT / "coding")
    s.add_argument("--sessions", type=int, default=30)
    s.add_argument("--seed", type=int, default=1)
    k = sub.add_parser("score", help="Cohen's kappa against the bot, and between coders")
    k.add_argument("key", type=Path)
    k.add_argument("sheets", type=Path, nargs="+")
    k.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()

    if args.command == "sample":
        if not args.db.is_file():
            print(f"No database at {args.db}", file=sys.stderr)
            return 1
        return sample(args.db, args.out, args.sessions, args.seed)

    if len(args.sheets) > 2:
        print("Give one or two coder sheets.", file=sys.stderr)
        return 1
    report = score(args.key, args.sheets)
    for label, entry in report["labels"].items():
        figures = ", ".join(f"{k}={v}" for k, v in entry.items() if k != "n")
        print(f"  {label:24} n={entry['n']}  {figures}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
