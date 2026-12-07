#!/usr/bin/env python3
"""Ingest the CrimeWatch annotation workbook into the project corpus.

    python tools/ingest_coding.py "~/Downloads/FASS SRSS/Crimewatch Coding.xlsx"

Writes data/corpus/crimewatch_segments.json (the coded segments) and
data/corpus/vocabularies.json (every distinct coded value, with counts).

The vocabulary file doubles as a coding-consistency report: values that differ
only by stray quotes, trailing punctuation, or capitalisation are grouped, and
the variants are listed so they can be tidied in the workbook.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.corpus import Segment, canonical, split_multi  # noqa: E402

# Vocabulary values come from the coding workbook, which may hold characters no
# legacy Windows code page covers. The workbook is read as UTF-8, so stdout is
# written as UTF-8 too.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Workbook column -> Segment field. Single-valued fields are listed separately
# so a comma inside the value is never treated as a delimiter.
MULTI_FIELDS = {
    "Scam Typology (Primary)": "typologies",
    "Scam Typology (Secondary)": "typologies",
    "Communication Channel(s)": "channels",
    "Platform Function(s)": "platform_functions",
    "Platform Name": "platform_names",
    "Trust Relationship Exploited": "trust_relationships",
    "Victim Vulnerability Framing (Primary)": "vulnerability_framings",
    "Victim Vulnerability Framing (Secondary)": "vulnerability_framings",
    "Dominant Responsibility Framing (Primary)": "responsibility_framings",
    "Dominant Responsibility Framing (Secondary)": "responsibility_framings",
}
SINGLE_FIELDS = {
    "Platform Visibility": "platform_visibility",
    "Could scam exist without digital platforms?": "digital_constitutivity",
    "Criminal Justice Resolution": "criminal_justice_resolution",
    "Singapore-Specific Elements Present?": "singapore_specific",
}
NOTE_FIELDS = [
    "Emotional Arc & Victim Portrayal",
    "Authority Representation",
    "Cultural Logics of Scammer",
    "Legibility of Scam Mechanism",
    "Recommended Protective Action",
    "Singapore-Specific Elements (Notes)",
    "General Notes / Observations",
]


def read_workbook(path: Path, sheet: str = "Coding") -> list[Segment]:
    try:
        import openpyxl
    except ImportError:  # pragma: no cover - dependency guidance
        print(
            "openpyxl is required to read the workbook: pip install openpyxl",
            file=sys.stderr,
        )
        raise SystemExit(1)

    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(workbook[sheet].iter_rows(values_only=True))
    workbook.close()

    # Row 0 is the column-group banner, row 1 the headers, row 2 the coder's
    # own prompts for the qualitative columns. Data begins at row 3.
    headers = list(rows[1])
    segments: list[Segment] = []
    for raw in rows[3:]:
        record = {header: value for header, value in zip(headers, raw) if header}
        segment_id = record.get("Segment ID")
        if not segment_id:
            continue

        collected: dict[str, list[str]] = defaultdict(list)
        for column, field in MULTI_FIELDS.items():
            for value in split_multi(record.get(column)):
                if value not in collected[field]:
                    collected[field].append(value)

        year = record.get("Year")
        notes = {
            column: str(record[column]).strip()
            for column in NOTE_FIELDS
            if record.get(column) and str(record[column]).strip() not in {"NA", "-"}
        }

        segments.append(
            Segment(
                segment_id=str(segment_id).strip(),
                episode_title=str(record.get("Episode Title") or "").strip(),
                year=int(year) if isinstance(year, (int, float)) else None,
                typologies=collected["typologies"],
                channels=collected["channels"],
                platform_functions=collected["platform_functions"],
                platform_names=collected["platform_names"],
                trust_relationships=collected["trust_relationships"],
                vulnerability_framings=collected["vulnerability_framings"],
                responsibility_framings=collected["responsibility_framings"],
                platform_visibility=str(record.get("Platform Visibility") or "").strip(),
                digital_constitutivity=str(
                    record.get("Could scam exist without digital platforms?") or ""
                ).strip().rstrip(", "),
                criminal_justice_resolution=str(
                    record.get("Criminal Justice Resolution") or ""
                ).strip(),
                singapore_specific=str(record.get("Singapore-Specific Elements Present?") or "").strip(),
                notes=notes,
            )
        )
    return segments


def build_vocabularies(segments: list[Segment]) -> dict:
    """Distinct coded values per field, grouping near-duplicate spellings."""
    fields = {
        "typologies": lambda s: s.typologies,
        "channels": lambda s: s.channels,
        "platform_functions": lambda s: s.platform_functions,
        "trust_relationships": lambda s: s.trust_relationships,
        "vulnerability_framings": lambda s: s.vulnerability_framings,
        "responsibility_framings": lambda s: s.responsibility_framings,
        "platform_visibility": lambda s: [s.platform_visibility] if s.platform_visibility else [],
        "digital_constitutivity": lambda s: [s.digital_constitutivity] if s.digital_constitutivity else [],
        "criminal_justice_resolution": lambda s: (
            [s.criminal_justice_resolution] if s.criminal_justice_resolution else []
        ),
    }
    vocabularies = {}
    for field, getter in fields.items():
        groups: dict[str, Counter] = defaultdict(Counter)
        for segment in segments:
            for value in getter(segment):
                groups[canonical(value)][value] += 1
        entries = []
        for key, variants in sorted(groups.items(), key=lambda kv: -sum(kv[1].values())):
            entry = {
                "value": variants.most_common(1)[0][0],
                "count": sum(variants.values()),
            }
            if len(variants) > 1:
                entry["spelling_variants"] = dict(variants)
            entries.append(entry)
        vocabularies[field] = entries
    return vocabularies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="path to Crimewatch Coding.xlsx")
    parser.add_argument("--sheet", default="Coding")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    args = parser.parse_args()

    path = args.workbook.expanduser()
    if not path.is_file():
        print(f"No workbook at {path}", file=sys.stderr)
        return 1

    segments = read_workbook(path, args.sheet)
    if not segments:
        print("No segments found - check the sheet name.", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    years = [s.year for s in segments if s.year]
    payload = {
        "source_workbook": path.name,
        "sheet": args.sheet,
        "segment_count": len(segments),
        "year_range": [min(years), max(years)] if years else None,
        "segments": [segment.to_dict() for segment in segments],
    }
    (args.out / "crimewatch_segments.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    vocabularies = build_vocabularies(segments)
    (args.out / "vocabularies.json").write_text(
        json.dumps(vocabularies, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Ingested {len(segments)} segments ({min(years)}-{max(years)}) -> {args.out}")
    inconsistent = {
        field: [e for e in entries if "spelling_variants" in e]
        for field, entries in vocabularies.items()
    }
    flagged = {f: e for f, e in inconsistent.items() if e}
    if flagged:
        print("\nCoding values that differ only in spelling or punctuation:")
        for field, entries in flagged.items():
            for entry in entries:
                variants = " | ".join(f"{k!r}×{v}" for k, v in entry["spelling_variants"].items())
                print(f"  {field}: {variants}")
    missing = [s.segment_id for s in segments if not s.typologies]
    if missing:
        print(f"\nSegments with no scam typology coded ({len(missing)}): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
