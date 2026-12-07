"""Loading and validating case-grounded personas.

A persona is not a character sketch. It is a codebook annotation of a
documented case (Phase 1) rendered into the parameters a language model needs
to enact that case's communicative logic (Phase 3). Every field a persona
carries maps back to a codebook dimension, and loading fails loudly if it does
not - a persona that cannot be traced to the annotation scheme has no
evidentiary standing in the study.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .codebook import STRATEGIES, Stage, StagePlan, VictimProfile, strategy_brief
from .corpus import Corpus
from .safety import sanitise_persona_output


class PersonaError(ValueError):
    """Raised when a persona file does not satisfy the codebook."""


@dataclass(frozen=True)
class RedFlag:
    flag: str
    why: str


@dataclass(frozen=True)
class Source:
    """Provenance of the case the persona generalises from.

    `segments` are Segment IDs from the coded corpus. A persona that cites
    them can be traced back to specific coded episodes; one that cites none is
    a composite and says so, in the drill and in the debrief.
    """

    archive: str
    status: str  # "annotated" (from coded episodes) or "composite" (seed data)
    segments: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def is_annotated(self) -> bool:
        return self.status == "annotated" and bool(self.segments)

    def citation(self) -> str:
        if self.is_annotated:
            shown = ", ".join(self.segments[:4])
            more = f" and {len(self.segments) - 4} more" if len(self.segments) > 4 else ""
            return f"{self.archive} segments {shown}{more}"
        return f"composite pattern (pending {self.archive} annotation)"


@dataclass(frozen=True)
class TextingStyle:
    """How the persona's messages look on screen, as distinct from what they say.

    `register` describes manner; this pins down the mechanics a model otherwise
    flattens into polished assistant prose: message length, case and
    punctuation, emoji, and local language. `samples` are a voice reference
    for the model, not lines to reuse.
    """

    length: str
    mechanics: str
    emoji: str
    language: str
    samples: list[str] = field(default_factory=list)


IMAGE_ID = re.compile(r"^[a-z0-9_]{1,40}$")
IMAGE_KINDS = ("profile", "attachment")
MAX_IMAGE_SIDE = 2048


def images_root(case_dir: Path) -> Path:
    """Where pre-generated persona images live: data/images/personas/<persona_id>/<image_id>.png."""
    return case_dir.parent / "images" / "personas"


@dataclass(frozen=True)
class PersonaImage:
    """A picture the persona sends, generated ahead of time from a fixed prompt and seed.

    Images are rendered once by `tools/generate_images.py`, never during a
    drill, so every participant in a case sees the same picture and the file's
    provenance (prompt, seed, size) is fixed by the persona file.

    `stage` is the first stage at which it is sent. A `profile` image is the
    persona's display photo and is shown before that turn's messages; an
    `attachment` is something the persona sends, after them, with `caption`
    as its text. `description` is the out-of-character account of the image
    that goes into the transcript, so the model and the debrief know it was
    seen.
    """

    id: str
    stage: Stage
    kind: str
    prompt: str
    description: str
    seed: int
    width: int = 1024
    height: int = 1024
    caption: str = ""
    path: Path = Path()

    @property
    def available(self) -> bool:
        return self.path.is_file()

    @property
    def transcript_note(self) -> str:
        if self.kind == "profile":
            return f"[profile photo: {self.description}]"
        note = f"[sent a photo: {self.description}]"
        return f"{note}\n{self.caption}" if self.caption else note


def _parse_images(
    raw: list, persona_id: str, stages: list[StagePlan], directory: Path, source: str
) -> tuple[list[PersonaImage], list[str]]:
    images: list[PersonaImage] = []
    problems: list[str] = []
    declared = {plan.stage for plan in stages}
    for entry in raw or []:
        image_id = str(entry.get("id", ""))
        where = f"{source}: image {image_id!r}"
        if not IMAGE_ID.match(image_id):
            problems.append(f"{where}: id must be 1-40 lowercase letters, digits or underscores")
        if any(image.id == image_id for image in images):
            problems.append(f"{where}: duplicate id")
        try:
            stage = Stage(entry.get("stage"))
        except ValueError:
            problems.append(f"{where}: unknown stage {entry.get('stage')!r}")
            continue
        if stage not in declared:
            problems.append(f"{where}: stage {stage.value!r} is not in this persona's arc")
        kind = entry.get("kind", "attachment")
        if kind not in IMAGE_KINDS:
            problems.append(f"{where}: kind must be one of {', '.join(IMAGE_KINDS)}")
        try:
            width, height = (int(v) for v in str(entry.get("size", "1024x1024")).lower().split("x"))
            seed = int(entry["seed"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"{where}: needs an integer seed and a size like 1024x1024")
            continue
        if not all(256 <= side <= MAX_IMAGE_SIDE and side % 32 == 0 for side in (width, height)):
            problems.append(f"{where}: sides must be multiples of 32 between 256 and {MAX_IMAGE_SIDE}")
        prompt = str(entry.get("prompt", "")).strip()
        description = str(entry.get("description", "")).strip()
        if not prompt or not description:
            problems.append(f"{where}: needs a prompt and a description")
        caption = str(entry.get("caption", "")).strip()
        # A caption is the persona speaking, so it meets the same standard as its messages.
        if caption and sanitise_persona_output(caption)[1]:
            problems.append(f"{where}: caption is not drill-safe: {caption!r}")
        if caption and kind == "profile":
            problems.append(f"{where}: a profile photo has no caption")
        images.append(
            PersonaImage(
                id=image_id,
                stage=stage,
                kind=kind,
                prompt=prompt,
                description=description,
                seed=seed,
                width=width,
                height=height,
                caption=caption,
                path=directory / persona_id / f"{image_id}.png",
            )
        )
    return images, problems


@dataclass(frozen=True)
class Persona:
    id: str
    label: str
    scam_type: str
    era: str
    source: Source
    target_profile: VictimProfile
    stages: list[StagePlan]
    display_name: str
    channel_label: str
    register: str
    opening_message: str
    cover_story: str
    escalation: list[str]
    hard_limits: list[str]
    red_flags: list[RedFlag]
    resistance_moves: list[str]
    prevalence_note: str = ""
    difficulty: str = "standard"
    texting: TextingStyle | None = None
    images: list[PersonaImage] = field(default_factory=list)
    _stage_index: dict[Stage, StagePlan] = field(default_factory=dict, repr=False)

    def stage_plan(self, stage: Stage) -> StagePlan | None:
        return self._stage_index.get(stage)

    @property
    def strategies(self) -> list[str]:
        seen: list[str] = []
        for plan in self.stages:
            for strategy in plan.strategies:
                if strategy not in seen:
                    seen.append(strategy)
        return seen

    @property
    def platforms(self) -> list[str]:
        seen: list[str] = []
        for plan in self.stages:
            for platform in plan.platforms:
                if platform not in seen:
                    seen.append(platform)
        return seen

    def media_ensemble(self) -> str:
        """The platform trajectory, stage by stage - the case's media ensemble."""
        return " -> ".join(
            f"{plan.stage.label}: {', '.join(plan.platforms)}" for plan in self.stages
        )

    def strategy_glossary(self) -> list[tuple[str, str]]:
        return [(name, strategy_brief(name)) for name in self.strategies]

    def images_due(self, stage: Stage, sent: list[str]) -> list[PersonaImage]:
        """Generated images whose stage has been reached and that have not been sent yet."""
        order = list(Stage)
        return [
            image
            for image in self.images
            if image.id not in sent
            and order.index(image.stage) <= order.index(stage)
            and image.available
        ]


def _require(data: dict, key: str, source: str):
    if key not in data:
        raise PersonaError(f"{source}: missing required key {key!r}")
    return data[key]


def load_persona(path: Path) -> Persona:
    """Parse and validate one persona YAML file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - surfaced verbatim
        raise PersonaError(f"{path.name}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PersonaError(f"{path.name}: expected a mapping at the top level")

    source_name = path.name
    problems: list[str] = []

    source_raw = _require(raw, "source", source_name)
    source = Source(
        archive=source_raw.get("archive", "unspecified"),
        status=source_raw.get("status", "composite"),
        segments=[str(s).strip() for s in source_raw.get("segments", [])],
        note=source_raw.get("note", ""),
    )
    if source.status == "annotated" and not source.segments:
        problems.append(f"{source_name}: status 'annotated' requires at least one source segment")
    if source.status not in {"annotated", "composite"}:
        problems.append(f"{source_name}: source.status must be 'annotated' or 'composite'")

    profile_raw = _require(raw, "target_profile", source_name)
    profile = VictimProfile(
        age_band=profile_raw.get("age_band", ""),
        occupation=profile_raw.get("occupation", ""),
        digital_repertoire=profile_raw.get("digital_repertoire", ""),
        languages=list(profile_raw.get("languages", [])),
        notes=profile_raw.get("notes", ""),
    )
    problems.extend(profile.validate(source_name))

    stages: list[StagePlan] = []
    for entry in _require(raw, "stages", source_name):
        try:
            stage = Stage(entry["stage"])
        except (KeyError, ValueError):
            problems.append(f"{source_name}: unknown or missing stage {entry.get('stage')!r}")
            continue
        plan = StagePlan(
            stage=stage,
            platforms=list(entry.get("platforms", [])),
            strategies=list(entry.get("strategies", [])),
            move=entry.get("move", ""),
        )
        problems.extend(plan.validate(source_name))
        stages.append(plan)

    if not any(plan.stage is Stage.CONTACT for plan in stages):
        problems.append(f"{source_name}: no 'contact' stage - the media ensemble has no entry point")

    persona_raw = _require(raw, "persona", source_name)
    texting = None
    if "texting" in persona_raw:
        texting_raw = persona_raw["texting"] or {}
        texting = TextingStyle(
            length=str(_require(texting_raw, "length", source_name)).strip(),
            mechanics=str(_require(texting_raw, "mechanics", source_name)).strip(),
            emoji=str(_require(texting_raw, "emoji", source_name)).strip(),
            language=str(_require(texting_raw, "language", source_name)).strip(),
            samples=[str(s).strip() for s in texting_raw.get("samples", [])],
        )
        # Samples are shown to the model as its own voice, so they are held to
        # the same standard as its output: nothing the sanitiser would change.
        for sample in texting.samples:
            if sanitise_persona_output(sample)[1]:
                problems.append(f"{source_name}: texting sample is not drill-safe: {sample!r}")
    red_flags = [
        RedFlag(flag=item.get("flag", ""), why=item.get("why", ""))
        for item in raw.get("red_flags", [])
    ]
    if not red_flags:
        problems.append(f"{source_name}: no red_flags - the drill would have nothing to teach")

    images, image_problems = _parse_images(
        persona_raw.get("images", []),
        str(raw.get("id", "")),
        stages,
        images_root(path.parent),
        source_name,
    )
    problems.extend(image_problems)

    if problems:
        raise PersonaError("\n".join(problems))

    return Persona(
        id=_require(raw, "id", source_name),
        label=_require(raw, "label", source_name),
        scam_type=_require(raw, "scam_type", source_name),
        era=str(raw.get("era", "unspecified")),
        source=source,
        target_profile=profile,
        stages=stages,
        display_name=_require(persona_raw, "display_name", source_name),
        channel_label=_require(persona_raw, "channel_label", source_name),
        register=_require(persona_raw, "register", source_name),
        opening_message=_require(persona_raw, "opening_message", source_name),
        cover_story=_require(persona_raw, "cover_story", source_name),
        escalation=list(persona_raw.get("escalation", [])),
        hard_limits=list(persona_raw.get("never", [])),
        red_flags=red_flags,
        resistance_moves=list(raw.get("resistance_moves", [])),
        prevalence_note=raw.get("prevalence_note", ""),
        difficulty=raw.get("difficulty", "standard"),
        texting=texting,
        images=images,
        _stage_index={plan.stage: plan for plan in stages},
    )


class PersonaLibrary:
    """All personas available to the drill, keyed by id."""

    def __init__(self, personas: list[Persona]):
        if not personas:
            raise PersonaError("No personas loaded - the drill has nothing to run.")
        self._by_id = {persona.id: persona for persona in personas}

    @classmethod
    def from_directory(cls, directory: Path, corpus: Corpus | None = None) -> "PersonaLibrary":
        if not directory.is_dir():
            raise PersonaError(f"Persona directory not found: {directory}")
        paths = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
        personas = [load_persona(path) for path in paths]
        ids = [persona.id for persona in personas]
        duplicates = {pid for pid in ids if ids.count(pid) > 1}
        if duplicates:
            raise PersonaError(f"Duplicate persona ids: {sorted(duplicates)}")
        if corpus is not None:
            unknown = [
                f"{persona.id}: {segment}"
                for persona in personas
                for segment in persona.source.segments
                if not corpus.has(segment)
            ]
            if unknown:
                raise PersonaError(
                    "Personas cite segment IDs that are not in the coded corpus:\n  "
                    + "\n  ".join(unknown)
                )
        return cls(personas)

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self):
        return iter(self._by_id.values())

    def get(self, persona_id: str) -> Persona | None:
        return self._by_id.get(persona_id)

    def ids(self) -> list[str]:
        return list(self._by_id)

    def unseen_for(self, completed_ids: set[str]) -> list[Persona]:
        """Personas a participant has not drilled yet, hardest last."""
        order = {"gentle": 0, "standard": 1, "hard": 2}
        remaining = [p for p in self if p.id not in completed_ids]
        return sorted(remaining, key=lambda p: order.get(p.difficulty, 1))


def uncovered_typologies(library: PersonaLibrary, corpus: Corpus) -> list[tuple[str, int]]:
    """Coded scam typologies no persona draws on, with their segment counts.

    This is the coverage question that matters for the study: the drill should
    not over-represent the scam types that are easy to dramatise.
    """
    from collections import Counter

    # Primary typology only. A segment coded "Lottery/prize, Kidnap" is cited
    # for its lottery content; counting the secondary code as covered would
    # hide a genuine gap behind an incidental one.
    counts: Counter = Counter()
    for segment in corpus:
        if segment.typologies:
            counts[segment.typologies[0]] += 1
    cited = {
        segment_id for persona in library for segment_id in persona.source.segments
    }
    covered = {
        segment.typologies[0]
        for segment in corpus
        if segment.segment_id in cited and segment.typologies
    }
    return sorted(
        ((typology, count) for typology, count in counts.items() if typology not in covered),
        key=lambda pair: -pair[1],
    )


def unused_strategies(library: PersonaLibrary) -> list[str]:
    """Codebook strategies no persona currently enacts - a coverage gap report."""
    covered = {strategy for persona in library for strategy in persona.strategies}
    return sorted(set(STRATEGIES) - covered)
