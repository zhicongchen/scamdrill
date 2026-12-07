#!/usr/bin/env python3
"""Phase 2 aggregates from the coded corpus.

    python tools/corpus_report.py            # printed summary
    python tools/corpus_report.py --json out.json   # machine-readable

Produces the temporal and media-ensemble series the visualisation phase needs:
scam typology by year, communication channel by five-year period, the
distribution of platform functions, whether scams are coded as constitutively
digital over time, and vulnerability framing by typology.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.corpus import Corpus  # noqa: E402

# This report prints corpus text and a block-character bar chart, neither of
# which a legacy Windows code page can encode. The corpus is read as UTF-8, so
# stdout is written as UTF-8 too.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def build(corpus: Corpus) -> dict:
    return {
        "segment_count": len(corpus),
        "year_range": list(corpus.year_range),
        "typology_by_year": {
            str(year): dict(counts) for year, counts in corpus.typology_by_year().items()
        },
        "channel_by_period": {k: dict(v) for k, v in corpus.channel_by_period().items()},
        "platform_functions": dict(corpus.platform_function_counts()),
        "constitutivity_by_period": {
            k: dict(v) for k, v in corpus.constitutivity_by_period().items()
        },
        "vulnerability_by_typology": {
            k: dict(v) for k, v in corpus.vulnerability_by_typology().items()
        },
    }


def _bar(count: int, largest: int, width: int = 28) -> str:
    return "█" * max(1, round(width * count / largest)) if largest else ""


def print_summary(report: dict) -> None:
    lo, hi = report["year_range"]
    print(f"{report['segment_count']} coded segments, {lo}-{hi}\n")

    print("Communication channels by period")
    for period, counts in report["channel_by_period"].items():
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:4]
        rendered = ", ".join(f"{name} ({n})" for name, n in top)
        print(f"  {period}  {rendered}")

    print("\nScam typology over time")
    typologies: dict[str, int] = {}
    for counts in report["typology_by_year"].values():
        for name, n in counts.items():
            typologies[name] = typologies.get(name, 0) + n
    largest = max(typologies.values()) if typologies else 1
    for name, n in sorted(typologies.items(), key=lambda kv: -kv[1]):
        years = [
            int(year) for year, counts in report["typology_by_year"].items() if name in counts
        ]
        span = f"{min(years)}-{max(years)}" if years else "-"
        print(f"  {name:24} {n:3}  {span:10} {_bar(n, largest)}")

    print("\nCould the scam exist without digital platforms?")
    for period, counts in report["constitutivity_by_period"].items():
        rendered = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        print(f"  {period}  {rendered}")

    print("\nPlatform functions")
    functions = report["platform_functions"]
    largest = max(functions.values()) if functions else 1
    for name, n in sorted(functions.items(), key=lambda kv: -kv[1]):
        print(f"  {name:52} {n:3} {_bar(n, largest)}")

    print("\nVulnerability framing by typology")
    for typology, counts in report["vulnerability_by_typology"].items():
        rendered = ", ".join(f"{k} ({v})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        print(f"  {typology:24} {rendered}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data" / "corpus")
    parser.add_argument("--json", type=Path, help="also write the report as JSON")
    args = parser.parse_args()

    corpus = Corpus.load_if_present(args.corpus)
    if corpus is None:
        print(
            f"No corpus at {args.corpus}. Run tools/ingest_coding.py first.",
            file=sys.stderr,
        )
        return 1

    report = build(corpus)
    print_summary(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
