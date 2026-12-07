# The codebook, and how the bot uses it

Two coding layers meet in this repository. Keeping them distinct matters,
because they answer different research questions and were produced by
different processes.

## Layer 1 — the CrimeWatch annotation (Phase 1)

The workbook (`Crimewatch Coding.xlsx`, sheet `Coding`) is the primary coded
corpus: 104 segments, 1994–2022. `tools/ingest_coding.py` normalises it into
`data/corpus/crimewatch_segments.json`.

Fields carried into the corpus:

| Workbook column | Corpus field |
|---|---|
| Scam Typology (Primary / Secondary) | `typologies` — primary first |
| Communication Channel(s) | `channels` |
| Platform Function(s) | `platform_functions` |
| Platform Visibility, Platform Name | `platform_visibility`, `platform_names` |
| Trust Relationship Exploited | `trust_relationships` |
| Victim Vulnerability Framing (Primary / Secondary) | `vulnerability_framings` |
| Dominant Responsibility Framing (Primary / Secondary) | `responsibility_framings` |
| Could scam exist without digital platforms? | `digital_constitutivity` |
| Criminal Justice Resolution | `criminal_justice_resolution` |
| Singapore-Specific Elements Present? | `singapore_specific` |
| The qualitative columns | `notes` |

### One parsing rule worth knowing

Coded values contain commas inside their own parentheses —
`Victim (insufficient vigilance, greed, loneliness)` is *one* value. Splitting
on every comma shreds the vocabulary and inflates counts; a naive split turns
that single code into three. `corpus.split_multi` splits only on commas outside
parentheses, and every reader of the workbook must use it.

## Layer 2 — the drill codebook (Phase 3)

The workbook codes *how CrimeWatch represents* a case. It does not code the
communicative arc in the form a persona needs to enact it, because that was
never its job. `scamdrill/codebook.py` adds that layer:

- **Stages** — `contact → hook → grooming → extraction → laundering`. The
  workbook's `Platform Function(s)` gestures at this ("Enables first contact",
  "Sustains deception relationship", "Processes payment/transfer") but records
  it once per segment rather than per stage. The drill needs the ensemble
  *staged*, because platform migration between stages is the mechanism.
- **Strategies** — twelve communicative practices, each paired with the
  affordance it leans on. This is the layer the debrief teaches from.
- **Platform tags** — a controlled list, finer-grained than the workbook's
  channel codes (`whatsapp` and `telegram` rather than "Messaging app"),
  because a drill has to name a specific channel to be realistic.

Layer 2 is an interpretive extension of Layer 1, not a replacement, and each
persona records which Layer 1 segments it extends via `source.segments`.

## The join

```
Crimewatch Coding.xlsx
        │  tools/ingest_coding.py
        ▼
data/corpus/crimewatch_segments.json ──────┐
        │  tools/corpus_report.py          │ validated against
        ▼                                  │
Phase 2 aggregates (temporal, ensemble)    │
                                           ▼
                            data/cases/*.yaml     (source.segments)
                                           │  scamdrill/llm.py
                                           ▼
                         drill turns, annotated in Layer 2 vocabulary
                                           │
                                           ▼
                            debriefs, transcripts, research database
```

`python bot.py --check` runs the whole join and reports breaks: unknown
strategies or platforms, segment IDs that are not in the corpus, personas whose
declared era does not match their cited segments, strategies no persona
enacts, and coded typologies no persona covers.

## Extending the corpus

When new episodes are coded, re-run the ingestion. Existing personas are
re-validated automatically on the next `--check`. To add a persona for a
newly-covered typology:

```bash
python tools/new_persona.py romance_investment_hybrid "Romance-investment hybrid"
```

Fill in the TODOs, list the segment IDs under `source.segments`, set
`status: annotated`, and set `era` to the span those segments cover.

## Known coding issues surfaced by ingestion

`data/corpus/vocabularies.json` lists every distinct value with counts, and
groups values that differ only in punctuation or capitalisation. The ingestion
run also prints segments with no typology coded — currently the five 2022
segments `2022-EP4-1`, `2022-EP4-2`, `2022-EP9-1`, `2022-EP9-2`, `2022-EP10-1`,
which appear to be logged but not yet coded.

`Temporal Era` is present as a column but empty throughout, so the corpus
derives period bands from `Year` instead.
