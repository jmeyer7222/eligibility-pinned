# eligibility-pinned

**Clinical-trial pre-screening where the model drafts, code decides, and missing data
is never read as "eligible".** Then it measures who that costs.

```bash
pip install git+https://github.com/jmeyer7222/eligibility-pinned
python -m eligibility_pinned --demo      # offline, deterministic, about a second
```

> Not for clinical use. The offline demo's trials are illustrative and its model responses
> are hand-written stand-ins; the patients are always synthetic. A snapshot of 60 real
> recruiting trials from ClinicalTrials.gov is included for live runs (see
> [Honest about the demo](#honest-about-the-demo)).

## The idea in three steps

**1. The model drafts criteria; code admits only what the trial text supports.** A model
reads the eligibility sentences and proposes structured criteria (`ecog <= 1`,
`egfr_mutation == positive`). Each one must cite the sentence it came from. Code then
checks that:

- the field is in a fixed vocabulary and the operator fits it;
- the cited sentences exist and are in the right section (an exclusion can't cite an inclusion);
- every number in the criterion **appears in the cited sentence**, including roman-numeral stages.

Whatever fails is dropped, with a reason. Any sentence left without an admitted
criterion is reported as *not captured* for a person to handle, never assumed satisfied.

**2. Code decides each patient, citing the record row behind every answer.** Each criterion
is `met`, `not_met` or `unknown`. A patient is `ineligible` (with the deciding row),
`needs_review` (something is unknown), or `prescreen_pass`. A pass still lists the trial
sentences the site must confirm. **A missing value is never a pass.**

**3. [`monitor-gates`](https://github.com/jmeyer7222/monitor-gates) asks who that costs.**
The label is "passes on the complete record", the score is "passes on the record as it
actually is", and sensitivity by group is "of the patients who should have been found,
how many were".

## What the demo shows

Five planted model mistakes, each caught for the right reason:

```
DEMO-LUNG-1: admitted 6, dropped 3, not captured 3
  OK  inclusion stage >= 4  [I2]                       <- "stage IV"
  XX  inclusion crcl >= 60  (value 60 does not appear in the cited sentence(s))
  XX  exclusion prior_lines > 2  (exclusion criterion cites the wrong section)
  XX  exclusion pregnancy == True  (field 'pregnancy' is not in the vocabulary)
  ??  I5: Creatinine clearance of at least 50 mL/min.  (not captured; needs a person)
  ...
DEMO-BREAST-1: admitted 6, dropped 2, not captured 3
  XX  inclusion anc >= 1.0  (value 1.0 does not appear in the cited sentence(s))
  XX  exclusion prior_lines > 3  (cites sentence(s) that do not exist: ['E9'])
```

Then the part that matters. The synthetic cohort plants exactly one inequity: rural
patients' records are less complete (biomarker results missing 40% of the time against
10%, performance status 30% against 5%). Their disease is generated identically.

| | Should pass the pre-screen and do |
|---|---:|
| Urban patients | **93.8%** |
| Rural patients | **65.6%** |

monitor-gates escalates it: gap 0.200, 95% CI [0.163, 0.238]. A pre-screener that is
careful about missing data, which is the right behaviour, still turns incomplete
records into unequal access to trials. Finding the patients is only half the job; the
other half is noticing whose records are making them invisible.

## Run it on a real model

```bash
pip install "eligibility-pinned[live]"
export ANTHROPIC_API_KEY=...
python -m eligibility_pinned --demo --live

# real recruiting oncology trials (ClinicalTrials.gov snapshot, 2026-12-31)
python -m eligibility_pinned --demo --live --trials ctgov --limit 5
```

The snapshot covers 60 recruiting trials: EGFR-mutant lung cancer, HER2 breast cancer,
and phase 1 advanced solid tumors. `eligibility_pinned/ctgov.py` fetches a fresh set
(`python -m eligibility_pinned.ctgov "<condition>"`) and splits each free-text
eligibility block into numbered inclusion and exclusion sentences for citation.
Expect most sentences in real trials to come back *not captured*: the 10-field
vocabulary is deliberately small, and that report is the honest one.

`extract(trial, llm)` takes any `prompt -> text` callable (adapters in
[`evidence-pinned`](https://github.com/jmeyer7222/evidence-pinned)). The admission step
is plain Python with no model in it, so it's reproducible and auditable.

## Honest about the demo

- **The offline demo's trials are illustrative.** Written for this demo, not quoted from a
  registry. The `ctgov` snapshot is real registry text, unedited apart from sentence
  splitting; trials change, so check the live record before relying on one.
- **The model responses in `fixtures/recorded_responses.json` are hand-written.** They
  stand in for model output so the demo and tests run offline. They contain deliberate
  mistakes of the kinds models make. They are not a measurement of any model.
- **The cohort is synthetic,** and the inequity is planted on purpose. The numbers above
  show the mechanism works, not a finding about the world.
- **The vocabulary is small** (10 fields). Real eligibility needs far more, and every
  sentence it can't express goes to a person. That is by design.
- **Grounding checks numbers, not meaning.** `ecog <= 1` citing "ECOG 0 or 1" passes,
  and so would `ecog >= 1`. Direction errors need a review step or a second check.

## Layout

```
eligibility_pinned/
  vocab.py    # fields and operators a criterion may use
  ctgov.py    # fetch real trials from ClinicalTrials.gov, split criteria into sentences
  extract.py  # prompt, and the admission step (citations, sections, grounding)
  match.py    # per-patient decisions with record-row evidence
  cohort.py   # synthetic cohort with planted missingness
  equity.py   # the monitor-gates equity check
tests/        # each planted mistake, the decision rules, and the equity gap
```

## Related

[`evidence-pinned`](https://github.com/jmeyer7222/evidence-pinned) (claims must cite
evidence) · [`monitor-gates`](https://github.com/jmeyer7222/monitor-gates) (drift and
fairness standards as code) · the essay "Harnesses, not models" at
[pivotwellness.com/engineering](https://pivotwellness.com/engineering).

## How this was built

I designed this and reviewed every line, with an AI coding agent (Claude Code) doing
much of the typing. The tests are what I rely on.

MIT licensed.
