"""The coded CrimeWatch corpus (Phase 1) as a queryable object.

`tools/ingest_coding.py` turns the annotation workbook into
`data/corpus/crimewatch_segments.json`; this module loads it. Two consumers:

* personas, which cite the segment IDs they generalise from, so a Phase 3
  drill can always be traced back to coded evidence;
* `tools/corpus_report.py`, which produces the Phase 2 temporal and platform
  aggregates.

Multi-valued cells are the awkward part of the source data: categories
themselves contain commas ("Victim (insufficient vigilance, greed,
loneliness)"), so splitting naively shreds them. `split_multi` splits only on
commas outside parentheses, which is why it lives here rather than in the
ingestion script - the same rule has to apply wherever the workbook is read.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_FILENAME = "crimewatch_segments.json"


def split_multi(value: str | None) -> list[str]:
    """Split a multi-valued cell on commas that are outside parentheses."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NONE", "-"}:
        return []
    parts, depth, current = [], 0, ""
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(depth - 1, 0)
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    cleaned = []
    for part in parts:
        part = part.strip().strip('"').strip().rstrip(".,").strip()
        if part and part.upper() not in {"NA", "N/A", "NONE", "-"}:
            cleaned.append(part)
    return cleaned


def canonical(value: str) -> str:
    """Normalise a coded value enough to group near-duplicates."""
    return re.sub(r"\s+", " ", value.strip().strip('"').rstrip(".,")).lower()


@dataclass(frozen=True)
class Segment:
    segment_id: str
    episode_title: str
    year: int | None
    typologies: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)
    platform_functions: list[str] = field(default_factory=list)
    platform_visibility: str = ""
    platform_names: list[str] = field(default_factory=list)
    trust_relationships: list[str] = field(default_factory=list)
    vulnerability_framings: list[str] = field(default_factory=list)
    responsibility_framings: list[str] = field(default_factory=list)
    digital_constitutivity: str = ""
    criminal_justice_resolution: str = ""
    singapore_specific: str = ""
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def decade(self) -> str | None:
        return f"{self.year // 10 * 10}s" if self.year else None

    @property
    def is_digitally_constituted(self) -> bool:
        return self.digital_constitutivity.lower().startswith("no (")

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "episode_title": self.episode_title,
            "year": self.year,
            "typologies": self.typologies,
            "channels": self.channels,
            "platform_functions": self.platform_functions,
            "platform_visibility": self.platform_visibility,
            "platform_names": self.platform_names,
            "trust_relationships": self.trust_relationships,
            "vulnerability_framings": self.vulnerability_framings,
            "responsibility_framings": self.responsibility_framings,
            "digital_constitutivity": self.digital_constitutivity,
            "criminal_justice_resolution": self.criminal_justice_resolution,
            "singapore_specific": self.singapore_specific,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(**{k: v for k, v in data.items() if k in cls.__annotations__})


class Corpus:
    """The coded segments, with the aggregates Phase 2 needs."""

    def __init__(self, segments: list[Segment]):
        self.segments = segments
        self._by_id = {segment.segment_id: segment for segment in segments}

    def __len__(self) -> int:
        return len(self.segments)

    def __iter__(self):
        return iter(self.segments)

    @classmethod
    def load(cls, path: Path) -> "Corpus":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([Segment.from_dict(item) for item in data["segments"]])

    @classmethod
    def load_if_present(cls, directory: Path) -> "Corpus | None":
        path = directory / CORPUS_FILENAME
        return cls.load(path) if path.is_file() else None

    def get(self, segment_id: str) -> Segment | None:
        return self._by_id.get(segment_id)

    def has(self, segment_id: str) -> bool:
        return segment_id in self._by_id

    def span_for(self, segment_ids: list[str]) -> tuple[int, int] | None:
        """Year range actually covered by a set of segments."""
        years = [s.year for sid in segment_ids if (s := self.get(sid)) and s.year]
        return (min(years), max(years)) if years else None

    def titles_for(self, segment_ids: list[str]) -> list[str]:
        out = []
        for sid in segment_ids:
            segment = self.get(sid)
            if segment:
                out.append(f"{sid} — {segment.episode_title.strip()} ({segment.year})")
        return out

    def by_typology(self, typology: str) -> list[Segment]:
        target = canonical(typology)
        return [s for s in self.segments if any(canonical(t) == target for t in s.typologies)]

    @property
    def year_range(self) -> tuple[int, int]:
        years = [s.year for s in self.segments if s.year]
        return (min(years), max(years)) if years else (0, 0)

    # -- Phase 2 aggregates ----------------------------------------------

    def typology_by_year(self) -> dict[int, Counter]:
        table: dict[int, Counter] = defaultdict(Counter)
        for segment in self.segments:
            if segment.year:
                table[segment.year].update(segment.typologies)
        return dict(sorted(table.items()))

    def channel_by_period(self, period: int = 5) -> dict[str, Counter]:
        table: dict[str, Counter] = defaultdict(Counter)
        for segment in self.segments:
            if not segment.year:
                continue
            start = segment.year - (segment.year % period)
            table[f"{start}-{start + period - 1}"].update(segment.channels)
        return dict(sorted(table.items()))

    def platform_function_counts(self) -> Counter:
        counts: Counter = Counter()
        for segment in self.segments:
            counts.update(segment.platform_functions)
        return counts

    def constitutivity_by_period(self, period: int = 5) -> dict[str, Counter]:
        """RQ1: when did scams stop being possible without platforms?"""
        table: dict[str, Counter] = defaultdict(Counter)
        for segment in self.segments:
            if not segment.year or not segment.digital_constitutivity:
                continue
            start = segment.year - (segment.year % period)
            label = segment.digital_constitutivity.split("(")[0].strip() or "Unspecified"
            table[f"{start}-{start + period - 1}"][label] += 1
        return dict(sorted(table.items()))

    def vulnerability_by_typology(self) -> dict[str, Counter]:
        """RQ2: which vulnerability framing attaches to which scam type."""
        table: dict[str, Counter] = defaultdict(Counter)
        for segment in self.segments:
            for typology in segment.typologies:
                table[typology].update(
                    framing.split("(")[0].strip() for framing in segment.vulnerability_framings
                )
        return dict(sorted(table.items()))
