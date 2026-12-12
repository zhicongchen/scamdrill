# Anti-Scam Drill Bot

A Telegram bot for **Phase 3** of *From Awareness to Inoculation: AI-Powered
Scam Resilience in a Deeply Mediatized Society*.

Participants are randomised between holding a conversation with an AI persona
built from the project's coded CrimeWatch corpus (then a debrief naming the
specific moves that were run on them), reading the same case material, or a
control reading. Every arm then meets the same scripted test exchange, a
behavioural probe. Scam recognition and platform-specific vigilance are measured
before, after, and at a delayed follow-up, on parallel forms.

The design follows the framework's central claim: platforms do not merely carry
deceptive communication, they co-produce it. So a persona is never just a
character — it is a **media ensemble**, staged per operational stage, and every
message the bot generates is annotated in the same codebook vocabulary the
corpus is coded in.

---

## What is here

| Piece | What it does |
|---|---|
| `scamdrill/codebook.py` | Operational stages, deceptive strategies, platform affordances, victim-profile bands |
| `scamdrill/corpus.py` | The coded CrimeWatch segments, plus the Phase 2 temporal and platform aggregates |
| `data/cases/*.yaml` | Ten personas, each citing the corpus segments it generalises from |
| `scamdrill/personas.py` | Loads personas and refuses any that the codebook or corpus cannot account for |
| `scamdrill/llm.py` | Persona turns and debriefs, via structured outputs so every turn is annotated; Anthropic, OpenAI and local Ollama providers |
| `scamdrill/instruments.py` | Pre/post/follow-up measures on three parallel forms; d′, criterion, and near/far/untrained transfer |
| `scamdrill/probe.py` | The scripted behavioural probe every arm meets before the post-measures |
| `scamdrill/safety.py` | Safe word, misuse refusal, link neutralisation, PII redaction |
| `scamdrill/storage.py` | Pseudonymous SQLite research store with real withdrawal |
| `tools/` | Corpus ingestion, Phase 2 report, data export, annotation-agreement sampling, persona scaffolding, terminal drill runner |

---

## Setup

1. Create a bot with [BotFather](https://t.me/BotFather) and copy the token.
2. Install the dependencies into your conda base environment:

   ```bash
   conda env update -n base -f environment.yml
   ```

3. Or, to keep them separate, create a dedicated environment instead and
   activate it:

   ```bash
   conda env create -f environment.yml && conda activate telegram-bot
   ```

4. Copy `.env.example` to `.env` and fill it in. The participant salt is
   required — it is what keeps Telegram IDs out of the research database:

   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```

5. Pull a local model, so you can rehearse before spending anything:

   ```bash
   ollama pull gemma4:12b
   ```

6. Ingest the coded corpus (needs `openpyxl`: `pip install openpyxl`):

   ```bash
   python tools/ingest_coding.py "~/Downloads/FASS SRSS/Crimewatch Coding.xlsx"
   ```

7. Check everything lines up before running:

   ```bash
   python bot.py --check
   ```

   This validates every persona against the codebook, checks that each cited
   segment ID exists in the corpus, flags any persona whose declared era does
   not match its segments, and reports coded typologies that no persona covers.

## Run

```bash
python bot.py
```

---

## Local model first

The bot runs against a **local Ollama model by default**, and only uses the
Claude API when `ANTHROPIC_API_KEY` is set (or `SCAMDRILL_PROVIDER=anthropic`
is explicit). A fresh checkout can therefore run a complete drill — prompts,
schema, safety pipeline, annotation, debrief — without credentials, without
spend, and without anything leaving the machine.

Rehearse a persona from the terminal, no Telegram needed:

```bash
python tools/smoke_drill.py --persona gov_impersonation
python tools/smoke_drill.py --persona romance_intimacy --interactive
python tools/smoke_drill.py --provider anthropic --turns 6
```

It prints each turn with its stage, strategies, and latency, flags any safety
intervention, and ends with the outcome and the debrief.

### Researcher console

The same rehearsal in a browser, plus a study monitor:

```bash
python tools/research_console.py
```

It opens `http://127.0.0.1:8765`. **Rehearse** lets you play the participant
against any persona and provider. Each persona turn is annotated with its
stage, strategies, latency, sanitiser interventions, and the participant
signals it read, with `+rule` marking any the model missed and the rule
backstop added. It ends with the debrief exactly as a participant would see it.
Rehearsals run the bot's own turn pipeline (`scamdrill/drill.py`) but are never
written to the research database; download one as JSON to keep it.

**Study monitor** reads the database read-only: recruitment, allocation and
completion by arm, form-order balance, safety events, refusals and errors per
case, and which models produced sessions. It does not show outcomes by arm.
The console binds to localhost and has no login, so do not expose it.

### What the local model is and is not good for

Measured on `gemma4:12b` on this machine, running the real prompts:

| | Observed |
|---|---|
| Latency | ~27 s per turn, ~72 s for a debrief |
| Persona consistency | Good — held register and deflected verification attempts in character |
| Schema compliance | Good — valid JSON every turn, though it repeated a strategy tag |
| Participant-signal annotation | **Unreliable** — missed a plain "I'm going to call the bank myself" |
| Safety | Emitted a live-looking link, which the sanitiser caught |

So: **use it for development, persona authoring, and rehearsal; do not field it.**
Half a minute per reply breaks the illusion of a live chat, and the annotation
gaps would contaminate the outcome measure.

Two consequences are built into the code rather than left as warnings:

- **Participant signals are cross-checked.** `safety.detect_signals` is a
  high-precision rule pass over the participant's own words; anything it
  catches that the model missed is added, and logged as a `signal_disagreement`
  event. The rules only ever add, never overrule, and the disagreement rate
  between rule and model is itself a quantity you can report.
- **The behavioural outcome outranks the model's opinion.** In one local run
  the model's debrief called an encounter "complied" that the behavioural rule
  scored `resisted`. The participant-facing headline and the stored outcome
  both come from what the participant actually did.

Every stored session records which provider and model produced it, so local
rehearsal data is never silently pooled with fielded data.

---

## The participant's path

```
/start [token] → /consent → /agree
      → allocation: arm × form order (permuted blocks), and a case
      → pre-measures (first form: 14 vignettes, 5 vigilance items, confidence)
      → demographics (age band, language, digital repertoire, prior victimisation; all declinable)
      → [congruence mode only] case drawn by age band: congruent or incongruent
      → treatment, by arm:
          drill      the assigned case (up to SCAMDRILL_MAX_TURNS turns), then its debrief
          awareness  the same case as reading: its stages, red flags, resistance moves
          control    an unrelated reading of similar length
      → treatment check (engagement, effort; drill arm also realism, discomfort)
      → behavioural probe: a scripted, held-out scam exchange, the same for every arm
      → post-measures (the other form, matched item-for-item)
      → results, a completion code, the probe explained, an opt-in reminder offer
      → follow-up after SCAMDRILL_FOLLOWUP_DAYS (form C), via /followup
      → practice: any scenario, any arm, not measured
```

Until the last measure is in, `/drill` means "continue the study": there is
no route to a scenario, or to `/scenarios`, that would expose one arm to
another arm's material before the follow-up. After it every arm may practise,
so no one is denied the intervention for having been randomised away from it.

### Case assignment

`SCAMDRILL_CASE_ASSIGNMENT=balanced` (the default) gives each case-arm
participant the least-used case at consent. `congruence` is the RQ2
experiment: the case waits for the participant's age band, then a permuted
block within their arm × age-band stratum decides whether they meet a case
aimed at their own band (congruent) or at the band furthest from it
(incongruent). Anyone who declines their age gets a balanced case and is
recorded as `unassigned`.

### The behavioural probe

The drill's outcome exists only for the drill arm, so it cannot compare arms.
The probe can. It is a four-step scripted exchange — a bargain advert, an app
sideloaded from a link, an Accessibility permission, a deadline — with four
replies per step (go along, ask, check or involve someone, stop), mapped onto
the drill's own event vocabulary and scored by the same rule. No model is
involved, so every participant meets the same messages. Its scam type,
malware, is enacted by no persona, so it measures transfer, not rehearsal.
Button order is shuffled per step and recorded. The probe is explained only
after the post-measures, so the explanation cannot shape them.
`SCAMDRILL_PROBE=0` turns it off.

### Images (second phase)

Drills are text only for now. The images personas can send — declared under
`images:` in the case files and rendered by `tools/generate_images.py` into
`data/images/personas/` — are reserved for the study's second phase, as is the
wider pool in `data/images/library/` (`tools/generate_image_library.py`).
`SCAMDRILL_IMAGES=1` turns persona images on in drills and the research
console.

### The follow-up

The follow-up opens `SCAMDRILL_FOLLOWUP_DAYS` (default 14) after the
post-measures and uses form C. A participant may opt in to one reminder. That
is the only time the bot keeps a Telegram chat ID: in its own table, erased the
moment the reminder is sent (or fails), deleted on withdrawal, and never
exported. `SCAMDRILL_FOLLOWUP_DAYS=0` turns the follow-up off and opens
practice straight after the post-measures.

Arm and form order are allocated at consent, so the baseline is taken blind to
arm. The protocol drill counts as delivered however it ends, for an
intention-to-treat analysis; its end reason is kept for a per-protocol one.

`STOP` ends a simulation instantly at any point. `/withdraw` deletes everything
belonging to that participant, permanently, including their allocation. The
allocation sequence itself has no participant column, so it survives as the
record that allocation was random.

### Recruiting through a study link

Give participants `https://t.me/<bot_username>?start=<token>`, where the token
is up to 64 letters, digits, `_` or `-` — for example a Qualtrics response ID
or a Prolific participant ID substituted into the link. The token is held in
memory until consent and stored with the participant, so bot data can be
joined to survey data. At the end the participant is shown a completion code
to paste back into the recruiting platform; both appear in the export. Set
`SCAMDRILL_REQUIRE_TOKEN=1` to turn away anyone without a link.

---

## How a persona is built

Each persona file is an annotation, not a script. It declares the case's
operational arc stage by stage — which platforms carry that stage, which
deceptive strategies are enacted there, and what the operation actually does —
plus the target profile the case was aimed at, the red flags it teaches, and
the resistance moves that break it.

```yaml
stages:
  - stage: grooming
    platforms: [whatsapp]
    strategies: [isolation_mandate, urgency_compression, incremental_commitment]
    move: >-
      The target is placed under a confidentiality instruction framed as
      investigative procedure...
```

Loading fails if a persona uses a platform or strategy the codebook does not
define, declares an age band outside the analytic set, cites a segment ID that
is not in the corpus, claims `status: annotated` without citing any segments, or
teaches no red flags. The intent is that a persona cannot assert anything about
scam communication that the coding scheme cannot express.

`python tools/new_persona.py <id> "<label>"` scaffolds a new one with the
codebook vocabulary inline.

### Coverage today

Ten personas span all twelve codebook strategies and every primary scam
typology in the corpus except two:

- **Others** (14 segments) — a residual code covering heterogeneous cases;
  worth splitting in the workbook before it can drive a persona.
- **Kidnap** (2 segments as primary code) — **deliberately excluded.** A
  simulation that telephones a participant claiming a relative has been
  abducted is not defensible in a consented public-awareness exercise, whatever
  the debrief afterwards says. The case material remains in the corpus for the
  Phase 1 and Phase 2 analyses.

---

## Measures

Recognition uses **three parallel forms** of 14 items, matched item-for-item
and position-for-position on domain, scam type, and whether the item is
legitimate. This separates learning from remembering the pre-test. Form order
is **counterbalanced** (A→B or B→A, balanced within each arm), so a difference
in difficulty between the forms cannot pass for change. Form C is everyone's
follow-up. A questionnaire only counts, and is only scored, once every item is
answered.

Each form is half legitimate: seven domains (authority, banking, investment,
employment, marketplace, relational, apps), each with one scam and one
legitimate look-alike. So the headline number is **discrimination** — d′ with
the log-linear correction, alongside hit rate minus false-alarm rate — rather
than raw accuracy, and the criterion *c* shows response bias separately. An
intervention that merely makes people suspicious of everything moves *c* and
leaves d′ flat, which is the failure mode a generic awareness campaign is most
prone to.

**Transfer** is scored within the form: *near* items share the domain of the
participant's case, *far* items are the other trained domains, and the
*untrained* domain (apps) is one no persona covers.

The confidence item is asked both times, so the **confidence–accuracy gap** is
observable. Overconfidence moving in the wrong direction is a finding, not noise.

The drill also produces a **behavioural** outcome independent of self-report:
whether the participant disclosed, agreed to transfer, verified independently,
brought in a third party, or ended contact. Compliance outranks later
resistance, because in the field the loss has already happened by then.

---

## Corpus and Phase 2

```bash
python tools/ingest_coding.py "path/to/Crimewatch Coding.xlsx"
python tools/corpus_report.py --json exports/phase2.json
```

The report emits the series the visualisation phase needs: typology by year,
communication channel by five-year period, platform-function distribution,
vulnerability framing by typology, and the constitutivity series — how the
coded answer to *could this scam exist without digital platforms?* shifts from
"yes, incidental" in the 2000s to uniformly "no, constitutively digital" by
2020–2024.

Ingestion also writes `vocabularies.json`, which doubles as a coding-consistency
report: values differing only in punctuation, capitalisation, or stray quotes
are grouped and their variants listed. It flags segments with no typology coded.

The ingested corpus is git-ignored — it derives from the unpublished annotation
workbook, so it is regenerated rather than committed.

---

## Research ethics as implemented

These are code, not intentions:

- **Consent gate.** No drill, and no measure, runs before `/agree`. Consent is
  version-stamped; bumping `CONSENT_VERSION` re-asks everyone.
- **No Telegram IDs.** A participant is an HMAC of their Telegram ID under a
  deployment secret. Without that salt the database cannot be re-identified.
- **Redaction on write.** Every stored message passes through
  `redact_for_storage` first, on the assumption that participants sometimes
  type real details despite being asked not to. Typing something that looks
  real triggers a warning in-chat.
- **Withdrawal deletes.** `/withdraw` removes rows; it does not set a flag.
- **A safe word that outranks the persona.** `STOP` is checked before the
  message ever reaches the model.
- **No questionnaire after a distressed exit.** A drill ended by safe word or
  error offers the closing measure via `/questions` rather than launching it.
- **Nothing actionable leaves the bot.** Links in persona output are rewritten
  to `simulated-link.example` and numbers are masked, so a drill message
  remains inert if screenshotted out of context.
- **The drill will not become a tool.** Requests to produce reusable scam
  material aimed at a third party are refused before reaching the model, and
  logged.

The consent notice names the investigators (`SCAMDRILL_STUDY_CONTACT`), says
where participants' replies go — to Anthropic when the hosted model is in use,
nowhere outside the research machine when it is local — and shows the ethics
approval once `SCAMDRILL_ETHICS_REF` is set. `python bot.py --check` reports
it as not set until then; set it before recruiting.

---

## Data export

```bash
python tools/export_data.py --out exports/
```

Writes one CSV per table, a JSON bundle, and `summary.json` with per-participant
arm, form order, case, congruence, demographics, study token, completion code,
pre/post/follow-up scores and deltas, transfer, the treatment check, and probe
and drill outcomes; descriptive mean deltas overall and by arm; outcome counts
by persona for protocol drills; and probe outcomes by arm. Two files are made
for analysis: `analysis.csv`, one row per participant, and `responses.csv`,
one row per recognition item answered, for a crossed-random-effects model.

Each persona turn in `turns` carries a `signals` column: the model's reading
of the participant message just before it, and what the rule pass added.

## Annotation agreement

```bash
python tools/coding_sample.py sample --sessions 30 --out coding/
python tools/coding_sample.py score coding/key.json coder_a/participant_turns.csv coder_b/participant_turns.csv
```

`sample` draws protocol drills at random and writes blank coding sheets: one
row per participant message for the seven signals, one row per persona
message for stage and the twelve strategies. The bot's labels go to
`key.json`, which coders do not see. `score` reports Cohen's κ per label:
coder against the model alone, coder against model plus rules, and coder
against coder.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | Required |
| `SCAMDRILL_PARTICIPANT_SALT` | — | Required; pseudonymises participant IDs |
| `ANTHROPIC_API_KEY` | — | Selects the hosted provider; falls back to an `ant auth login` profile |
| `SCAMDRILL_PROVIDER` | auto | `ollama` without an API key, `anthropic` with one |
| `SCAMDRILL_OLLAMA_MODEL` | `gemma4:12b` | Any pulled instruct model honouring `format` |
| `SCAMDRILL_OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `SCAMDRILL_OLLAMA_TIMEOUT` | `180` | Seconds; local models are slow |
| `SCAMDRILL_MODEL` | `claude-opus-5` | Hosted model for personas and debriefs |
| `SCAMDRILL_EFFORT` | `medium` | `low`–`max`; raise for subtler personas |
| `SCAMDRILL_MAX_TURNS` | `14` | Participant turns before a drill ends |
| `SCAMDRILL_DB` | `data/scamdrill.sqlite3` | Research database |
| `SCAMDRILL_STUDY_CONTACT` | PI and Co-I, CNM, NUS | Shown in the consent notice |
| `SCAMDRILL_ETHICS_REF` | — | Approving committee and reference, shown in the consent notice |
| `SCAMDRILL_ARMS` | `drill,awareness,control` | Arms to randomise between |
| `SCAMDRILL_REQUIRE_TOKEN` | `0` | `1` admits only participants arriving through a study link |
| `SCAMDRILL_CASE_ASSIGNMENT` | `balanced` | `congruence` assigns cases by age-band congruence (RQ2) |
| `SCAMDRILL_PROBE` | `1` | `0` turns off the behavioural probe |
| `SCAMDRILL_FOLLOWUP_DAYS` | `14` | Days to the follow-up; `0` turns it off |
