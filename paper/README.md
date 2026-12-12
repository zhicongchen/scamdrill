# WebSci '27 full-paper draft

*Rehearsing the Figuration: A Platform for Online Scam-Inoculation Experiments
with Corpus-Grounded LLM Personas*

| | |
|---|---|
| Venue | 19th ACM Web Science Conference, 25–28 May 2027, Singapore |
| Deadline | **15 Dec 2026, firm** (EasyChair). The author list is frozen at submission |
| Format | ACM `sigconf`, two-column; **6–10 pages including references and appendices**; double-blind |
| Status | Compiles to **10 pages** with or without draft markers, which is the limit; restructured around RQ1–RQ3 on 4 Dec 2026 to follow `index.html` (§3 RQ1 evidence-binding and coverage, §4 RQ2 drill pipeline and scripted pilot, §5 RQ3 experiment platform); the last page now has a little slack, but any addition still needs an equal cut. No `\todo` markers are left in `main.tex`, but §3.1 still does not say how episodes were selected (see below). The GPT-6.2 Sol pilot column (11 Dec 2026) was fitted by trimming §4.5 |

## Scope of this draft

The paper presents ScamDrill as a **platform for online experiments** (27 Nov
2026): §5 (RQ3) describes its experiment machinery as configurable capabilities
(arms, blocked allocation, case-assignment modes, parallel recognition forms
scored as signal detection, transfer, the model-free behavioural probe,
follow-up and withdrawal, blinded monitoring, exports and κ coding), with
Figure 3 (a participant's path) and Table 4 (building blocks). Every feature
named there exists in the code and has a test; §6.2 lists the tests.

It still includes **no plan for a specific study with human participants**
(authors' request, 11 Nov 2026): no research questions about effects, no
hypotheses, no power analysis, no recruitment route, no ethics approval
claim. The paper says no participants have yet been run on the platform. The
earlier study-specific text is kept verbatim in
[`deferred/study_design.tex`](deferred/study_design.tex); much of its platform
description is now back in §5, rewritten as capabilities. Recruitment is
commented out there for the authors to write. `power/simulate_power.R` is a
simulation of H1's power under the paper's probit mixed model; it was stopped
before finishing and has no results yet.

oTree (Chen et al. 2016) and Empirica (Almaatouq et al. 2021) were added as
comparison platforms; both entries were checked against Crossref.

The code and persona prompts stay private for now; the paper says they are not
released at this stage, and makes no availability claim.

## Build

```bash
latexmk -pdf main.tex
```

Or upload this folder to Overleaf. Set `\draftfalse` in `main.tex` to hide the
red markers when checking length. Never submit with a marker left in.

## Where every number comes from

**Corpus (§3.1–3.2, §3.5 coverage gaps).** From the coding workbook,
which is unpublished and stays out of git (`data/corpus/` and `exports/` are
ignored):

```bash
python tools/ingest_coding.py ~/Downloads/"Crimewatch Coding.xlsx"
python tools/corpus_report.py --json exports/phase2.json
python paper/websci27/figures/make_figures.py
```

`make_figures.py` still draws `fig_constitutivity.pdf` from
`exports/phase2.json`, but the paper no longer includes it (cut 2 Dec 2026: it
repeated the §3.2 counts, and its 2010–14 split is now stated in the text). The period figures in §3.2
(channel shares, constitutivity counts, platform functions per segment) and
the uncited-segment breakdown in §3.5 were computed from
`data/corpus/crimewatch_segments.json`, with periods before 2010, 2010–14 and
2015–22, and channel shares taken over segments with channels coded (6 of the
65 segments from 2015 have none). Recompute them if the workbook changes.

**Personas (§3.5, Tables 1–2).** `make_figures.py` also writes
`figures/persona_stats.json`. If any file in `data/cases/` changes, rerun it and
recheck Table 2 by hand.

**Console screenshot (§4, Figure 1).** `figures/fig_console.png` is rendered
from `figures/console_snapshot.html`, a saved page from one console rehearsal
(job/task-commission persona, Gemma 4, scripted participant lines; no human
participant). `python paper/figures/capture_console.py` re-renders it from the
snapshot; add `--run` (with the console running and Ollama up) to record a new
rehearsal first. Model output differs between runs, so check that the cropped
messages still match the caption.

**Scripted pilot (§4.5, Table 3, Figure 3, abstract).** Each persona meets three
scripted participants (resist, paraphrase, comply) three times, on each model:
two local models through Ollama and GPT-6.2 Sol through the OpenAI API
(`OPENAI_API_KEY` in `.env` at the repository root):

```bash
python rehearsal/run_rehearsal.py --model gemma4:latest
python rehearsal/run_rehearsal.py --model qwen3.5:9b
python rehearsal/run_rehearsal.py --provider openai --model gpt-6.2-sol
python rehearsal/analyze_rehearsal.py
python paper/figures/make_figures.py
```

The run script resumes (it skips drills already in `rehearsal/runs/<model>.jsonl`;
`--fresh` starts over). Each local model takes about 40 minutes. The GPT-6.2 Sol
run (11 Dec 2026, reasoning effort low, provider-default temperature where the
local runs used 0.9) took about an hour and cost US$1.90; its JSONL records each
drill's token usage. OpenAI reported zero reasoning tokens at low effort. The analysis writes
`rehearsal/rehearsal_summary.json`, the source of every pilot number.

Caveats to keep in the text:

- The signal labels are one author's judgement. "Ok... what do you need from
  me?" is labelled as no signal; a coder could call it a hesitant `complied`,
  which would lower the models' false-positive counts.
- `end_reason = "model_refusal"` in the JSONL means a failed turn. Every failed
  turn in both runs was an empty message, not a refusal; the summary separates
  `empty_replies` from `refusals`.
- The configured hosted model (Claude Opus 5) is not in the pilot; GPT-6.2 Sol is.
  The paper says so (§4.5, Limitations).
- GPT-6.2 Sol ran after flag confirmation was added, so its "as run" and
  "re-scored" rows in Table 3 are the same. It ended 50 of 60 resisting drills
  itself at the first clear refusal, so it has fewer labelled turns (289 signals
  against 360 for Gemma). Its one outcome mismatch is a phishing persona that
  told the participant to call their bank and closed the chat (inconclusive).

What the pilot changed in the bot: one model-only `agreed_to_transfer` or
`disclosed_sensitive` flag used to override all resistance, and with Qwen this
turned 5 of 60 resisting drills into "complied". `DrillSession.merge_signals`
now counts such a flag only when the rule pass also fired for it or, for a
disclosure, when the message contains something shaped like personal data.
Otherwise it is downgraded to `complied` and logged for coders. The runs were
recorded before this change; `analyze_rehearsal.py` re-scores them with the
current code (`replay`), and Table 3 shows both.

**Tests (§6.2).** 156 tests, all passing when the corpus is ingested (five need
it and are skipped otherwise).

**External facts.** The SPF 2024 figures (51,501 cases, at least S$1.1 billion;
via press reports of the SPF brief) and Crimewatch's history were checked
against sources. References were checked; recheck ROLESafe's final CHI page
numbers and DOI before camera-ready.

## What is left for you

1. **§3.1: how episodes were selected.** The `\todo` marker is gone, and the
   text now names "the student coder", but it still says only "We logged 104 scam
   segments from Crimewatch episodes aired between 1994 and 2022", with no
   sampling frame. The workbook does not record one either.
2. **Generative-AI disclosure.** The paragraph is written, and says the authors
   reviewed and verified all content. Make sure that is true before
   submitting, and adjust it if your use of AI tools differs.
3. **Small things in the code the draft relies on.** `scamdrill/config.py`
   defaults to `claude-opus-5`, which the paper names as the configured hosted
   model. Change both together if you move to a newer model. The README at the
   repository root still says the workbook is in `~/Downloads/FASS SRSS/`.

## Before submission: anonymity

- `anonymous` is set, so authors are hidden in the PDF. Keep it on.
- The paper names no repository, so there is nothing to anonymise there. If
  you later add a code link, use an anonymised mirror: the repository README,
  `scamdrill/config.py` and `docs/interview_consent.md` name the investigators
  and institution.
- Acknowledgements and funding are commented out in `main.tex`; restore them at
  camera-ready.
