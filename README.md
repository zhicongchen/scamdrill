# ScamDrill

**A platform for online scam-inoculation experiments with corpus-grounded LLM personas.**

Most scams today are not a single deceptive message. They are multi-stage
operations that move a target across platforms: a marketplace listing, then a
WhatsApp thread, a lookalike website, a bank transfer, a mule account. Platforms
don't just carry these scams; they co-produce them. Yet awareness campaigns
still mostly teach message-level red flags.

ScamDrill lets people rehearse against that arrangement, and lets researchers
test whether rehearsal actually helps. It runs inside Telegram, where scams
happen.

## How it works

- **Evidence-bound personas.** Each LLM scam persona is built from coded segments
  of *Crimewatch*, a Singaporean programme that re-enacts real cases (104 scam
  segments, 1994–2022). A persona has to cite the cases it comes from, and it is
  rejected if it uses anything the coding can't account for.
- **Drills that are scored by rule.** A participant chats with a persona, then
  gets a debrief naming the tactics used on them. The outcome comes from what the
  participant actually did, read by fixed rules, not from the model's opinion.
- **A built-in experiment.** Participants are randomised to a drill, a reading of
  the same case, or a control. The experiment separates dialogue from content,
  real discrimination from general suspicion, and what people say from what
  they do.

## Status

No human participants have been run on it yet. The open question it is built
to answer: does rehearsal make people better at telling scams from legitimate
contact, or only more suspicious?

The code and persona prompts are not released publicly at this stage, as a
precaution against misuse.
