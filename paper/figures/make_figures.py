#!/usr/bin/env python3
"""Figures and table rows for the WebSci'27 draft, from the repository's own data.

    python paper/figures/make_figures.py
    python paper/figures/make_figures.py --phase2 exports/phase2.json

Always produced (from data/cases/*.yaml, which is committed):

* fig_strategy_stage.pdf: how many of the ten personas enact each codebook
  strategy at each operational stage.
* persona_stats.json: the per-persona numbers quoted in the paper (stages,
  platforms, platform shifts between stages, strategies, cited segments).
* fig_pilot_reading.pdf: RQ2 evidence from rehearsal/rehearsal_summary.json,
  signal recall by pass and model.

Produced only when the Phase 2 report exists. That report needs the
unpublished coding workbook: run tools/ingest_coding.py, then
tools/corpus_report.py --json exports/phase2.json.

* fig_constitutivity.pdf: coded answers to "could this scam exist without
  digital platforms?" by five-year period.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from scamdrill.codebook import PLATFORMS, STRATEGIES, Stage  # noqa: E402

STAGES = [stage.value for stage in Stage]

# Reference palette from the dataviz method: one-hue sequential blue ramp,
# lightest step for "near zero". Text stays in ink colours, never series colour.
SEQUENTIAL = ["#f1f0ec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a"]

plt.rcParams.update(
    {
        "font.size": 7,
        "font.family": "sans-serif",
        "axes.edgecolor": INK_SECONDARY,
        "axes.labelcolor": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def load_personas() -> list[dict]:
    personas = []
    for path in sorted((ROOT / "data" / "cases").glob("*.yaml")):
        personas.append(yaml.safe_load(path.read_text(encoding="utf-8")))
    return personas


def persona_stats(personas: list[dict]) -> dict:
    rows = []
    strategy_use: Counter = Counter()
    platform_use: Counter = Counter()
    for p in personas:
        stage_platforms = [set(s["platforms"]) for s in p["stages"]]
        shifts = sum(1 for a, b in zip(stage_platforms, stage_platforms[1:]) if a != b)
        strategies = {x for s in p["stages"] for x in s["strategies"]}
        platforms = set().union(*stage_platforms)
        strategy_use.update(strategies)
        platform_use.update(platforms)
        rows.append(
            {
                "id": p["id"],
                "label": p["label"],
                "scam_type": p["scam_type"],
                "era": p["era"],
                "difficulty": p["difficulty"],
                "age_band": p["target_profile"]["age_band"],
                "digital_repertoire": p["target_profile"]["digital_repertoire"],
                "stages": [s["stage"] for s in p["stages"]],
                "ensemble": [s["platforms"] for s in p["stages"]],
                "n_platforms": len(platforms),
                "transitions": len(stage_platforms) - 1,
                "platform_shifts": shifts,
                "n_strategies": len(strategies),
                "n_segments": len(p["source"].get("segments") or []),
                "n_red_flags": len(p["red_flags"]),
                "n_resistance_moves": len(p["resistance_moves"]),
            }
        )
    segments = [sid for p in personas for sid in (p["source"].get("segments") or [])]
    return {
        "personas": rows,
        "n_personas": len(rows),
        "segments_cited": len(segments),
        "segments_unique": len(set(segments)),
        "strategies_covered": len(strategy_use),
        "strategies_defined": len(STRATEGIES),
        "platforms_covered": len(platform_use),
        "platforms_defined": len(PLATFORMS),
        "platforms_unused": sorted(set(PLATFORMS) - set(platform_use)),
        "strategy_personas": dict(strategy_use.most_common()),
        "platform_personas": dict(platform_use.most_common()),
        "mean_platforms_per_persona": round(sum(r["n_platforms"] for r in rows) / len(rows), 2),
        "all_transitions_shift_platform": all(r["platform_shifts"] == r["transitions"] for r in rows),
    }


def strategy_stage_matrix(personas: list[dict]) -> dict[str, Counter]:
    table: dict[str, Counter] = defaultdict(Counter)
    for p in personas:
        for s in p["stages"]:
            for strategy in set(s["strategies"]):
                table[strategy][s["stage"]] += 1
    return table


def fig_strategy_stage(personas: list[dict], out: Path) -> None:
    table = strategy_stage_matrix(personas)
    # Order rows by the stage where each strategy peaks, then by total use, so
    # the matrix reads as the arc does: top-left to bottom-right.
    def key(name: str):
        counts = table.get(name, Counter())
        peak = max(STAGES, key=lambda st: (counts[st], -STAGES.index(st)))
        return (STAGES.index(peak), -sum(counts.values()))

    rows = sorted(STRATEGIES, key=key)
    data = [[table.get(r, Counter())[st] for st in STAGES] for r in rows]
    top = max(max(row) for row in data)

    # Binned so the ramp never runs out of steps, whatever the persona count.
    bounds = [0, 1, 2, 3, 4, 6, 8, max(top, 8) + 1]
    cmap = ListedColormap(SEQUENTIAL[: len(bounds) - 1])
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(3.33, 2.75))
    ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(STAGES)), ["contact", "hook", "groom.", "extract.", "launder."])
    ax.set_yticks(range(len(rows)), [r.replace("_", " ") for r in rows])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    # 2px surface gaps between cells.
    ax.set_xticks([x - 0.5 for x in range(1, len(STAGES))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y, row in enumerate(data):
        for x, value in enumerate(row):
            if value:
                ax.text(
                    x, y, str(value), ha="center", va="center", fontsize=6.5,
                    color="white" if value >= 4 else INK,
                )
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


# The coded answer to "could this scam exist without digital platforms?" is
# ordinal, so it gets one hue, light to dark, with the legend saying what each
# answer means rather than repeating a bare yes/no.
CONSTITUTIVITY = [
    ("Yes", "Yes: platforms incidental", SEQUENTIAL[1]),
    ("Partially", "Partially", SEQUENTIAL[3]),
    ("No", "No: constitutively digital", SEQUENTIAL[6]),
]


def _period_label(period: str, first_year: int, last_year: int) -> str:
    """'2020-2024' -> '2020-22' when the corpus ends in 2022; '1990-1994' -> '1994'."""
    start, end = (int(x) for x in period.split("-"))
    start, end = max(start, first_year), min(end, last_year)
    if start == end:
        return str(start)
    return f"{start}–{str(end)[2:]}"


def fig_constitutivity(report: dict, out: Path) -> None:
    series = report["constitutivity_by_period"]
    periods = list(series)
    first, last = report["year_range"]
    ticks = [_period_label(p, first, last) for p in periods]
    fig, ax = plt.subplots(figsize=(3.33, 1.85))
    bottoms = [0] * len(periods)
    for key, label, colour in CONSTITUTIVITY:
        values = [series[p].get(key, 0) for p in periods]
        ax.bar(ticks, values, bottom=bottoms, color=colour, label=label,
               edgecolor="white", linewidth=1.0, width=0.7)
        bottoms = [b + v for b, v in zip(bottoms, values)]
    ax.set_ylim(0, max(bottoms) + 2)
    ax.tick_params(axis="x", labelsize=5.5, length=0)
    ax.set_ylabel("Coded segments")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e4e3de", linewidth=0.5)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=6, loc="upper left",
              title="Could it exist without digital platforms?", title_fontsize=6,
              alignment="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


PILOT_MODELS = [("gemma4_latest", "Gemma 4"), ("qwen3.5_9b", "Qwen 3.5")]
PILOT_PASSES = [("model", "Model alone"), ("rule", "Rules alone"), ("merged", "Model + rules")]


def fig_pilot_reading(summary: dict, out: Path) -> None:
    """RQ2 evidence: signal recall by pass and model, against the scripted labels."""
    fig, ax = plt.subplots(figsize=(3.33, 1.3))

    # Horizontal bars, one group per pass, one bar per model.
    bar_h, gap = 0.34, 0.32
    yticks, ylabels = [], []
    y = 0.0
    for key, label in PILOT_PASSES:
        for i, (model, _) in enumerate(PILOT_MODELS):
            value = summary[model]["signals"][key]["recall"]
            yy = y + i * bar_h
            ax.barh(yy, value, height=bar_h * 0.86, color=CATEGORICAL[i])
            ax.text(value + 0.015, yy, f"{value:.2f}".lstrip("0"), va="center",
                    fontsize=6, color=INK)
        yticks.append(y + bar_h / 2)
        ylabels.append(label)
        y += 2 * bar_h + gap
    ax.set_yticks(yticks, ylabels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color="#e4e3de", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Signal recall vs. scripted labels", fontsize=6.5, labelpad=2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORICAL[i]) for i in range(len(PILOT_MODELS))]
    ax.legend(handles, [name for _, name in PILOT_MODELS], frameon=False, fontsize=6,
              loc="lower left", bbox_to_anchor=(-0.02, 0.98), ncol=2, handlelength=0.8,
              handletextpad=0.4, columnspacing=1.2, borderaxespad=0)

    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", type=Path, default=ROOT / "exports" / "phase2.json")
    args = parser.parse_args()

    personas = load_personas()
    stats = persona_stats(personas)
    (HERE / "persona_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    fig_strategy_stage(personas, HERE / "fig_strategy_stage.pdf")
    print(f"Wrote persona_stats.json and fig_strategy_stage.pdf ({stats['n_personas']} personas)")

    summary = json.loads((ROOT / "rehearsal" / "rehearsal_summary.json").read_text(encoding="utf-8"))
    fig_pilot_reading(summary, HERE / "fig_pilot_reading.pdf")
    print("Wrote fig_pilot_reading.pdf")

    if args.phase2.is_file():
        report = json.loads(args.phase2.read_text(encoding="utf-8"))
        fig_constitutivity(report, HERE / "fig_constitutivity.pdf")
        print("Wrote fig_constitutivity.pdf")
    else:
        print(f"No Phase 2 report at {args.phase2}; fig_constitutivity.pdf not made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
