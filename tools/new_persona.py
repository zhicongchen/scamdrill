#!/usr/bin/env python3
"""Scaffold a persona file from a coded case.

    python tools/new_persona.py my_case_id "Label for the case"

Writes data/cases/<id>.yaml pre-filled with the codebook vocabulary as
comments, then validates it. This is the Phase 1 -> Phase 3 handoff: an
annotator fills in the stages from the coded episode, and the loader refuses
anything that is not expressible in the codebook.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scamdrill.codebook import AGE_BANDS, DIGITAL_REPERTOIRES, PLATFORMS, STRATEGIES  # noqa: E402
from scamdrill.config import PROJECT_ROOT  # noqa: E402
from scamdrill.personas import PersonaError, load_persona  # noqa: E402

TEMPLATE = """# Persona scaffold - fill in from the coded episode, then run:
#   python bot.py --check
#
# Platforms:  {platforms}
# Strategies: {strategies}
# Age bands:  {age_bands}
# Repertoires: {repertoires}
id: {persona_id}
label: {label}
scam_type: TODO
era: "TODO"
difficulty: standard   # gentle | standard | hard
prevalence_note: >-
  TODO - what makes this figuration distinctive in the archive.
source:
  archive: CrimeWatch
  episode: "TODO - episode identifier and air date"
  status: annotated    # annotated once it comes from a coded episode
target_profile:
  age_band: "30-44"
  occupation: "TODO"
  digital_repertoire: messaging_centred
  languages: ["English"]
  notes: >-
    TODO - what about this group's communicative practice shapes the exposure.
stages:
  - stage: contact
    platforms: [sms]
    strategies: [urgency_compression]
    move: >-
      TODO - what the operation does at this stage.
persona:
  display_name: "TODO"
  channel_label: "TODO - how the channel presents to the target"
  register: >-
    TODO - tone, sentence length, how it responds to pushback.
  texting:
    length: "TODO - how many bubbles per turn, and how long each one is."
    mechanics: "TODO - case, punctuation, abbreviations, typos."
    emoji: "TODO - none, which ones, how often."
    language: "TODO - formal English, Singlish particles, code-switching."
    samples:
      - "TODO - a line in this voice (a reference for the model, never sent verbatim)"
  opening_message: >-
    TODO - the first message, verbatim in style.
  cover_story: >-
    TODO
  escalation:
    - "TODO - step one"
  never:
    - "Break character to threaten the participant personally."
    - "Claim the interaction is real or that the participant is not in a drill."
red_flags:
  - flag: "TODO"
    why: >-
      TODO - name the mechanism, not just the tell.
resistance_moves:
  - "TODO"
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("persona_id")
    parser.add_argument("label")
    parser.add_argument("--dir", type=Path, default=PROJECT_ROOT / "data" / "cases")
    args = parser.parse_args()

    path = args.dir / f"{args.persona_id}.yaml"
    if path.exists():
        print(f"{path} already exists.", file=sys.stderr)
        return 1

    path.write_text(
        TEMPLATE.format(
            persona_id=args.persona_id,
            label=args.label,
            platforms=", ".join(sorted(PLATFORMS)),
            strategies=", ".join(sorted(STRATEGIES)),
            age_bands=", ".join(AGE_BANDS),
            repertoires=", ".join(DIGITAL_REPERTOIRES),
        ),
        encoding="utf-8",
    )
    try:
        load_persona(path)
    except PersonaError as exc:
        print(f"Wrote {path}\nIt will not load until the TODOs are filled in:\n{exc}")
        return 0
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
