"""Admission, matching and equity, each against what was planted."""

import json
from importlib import resources

import pytest

from eligibility_pinned.cohort import MISSING, generate
from eligibility_pinned.equity import equity_report, equity_rows
from eligibility_pinned.extract import Trial, admit, build_prompt, extract, sentence_numbers
from eligibility_pinned.match import Patient, RecordRow, evaluate


def _fixture(name):
    return json.loads(resources.files("eligibility_pinned").joinpath("fixtures", name).read_text(encoding="utf-8"))


TRIALS = {t["id"]: Trial.from_dict(t) for t in _fixture("trials.json")["trials"]}
RECORDED = _fixture("recorded_responses.json")["responses"]


def _ext(trial_id):
    return admit(TRIALS[trial_id], json.dumps(RECORDED[trial_id]))


def _reasons(ext):
    return {raw["field"]: why for raw, why in ext.dropped}


def test_planted_mistakes_are_dropped_with_reasons():
    """Each kind of planted model mistake is caught by the admission step."""
    lung, breast = _reasons(_ext("DEMO-LUNG-1")), _reasons(_ext("DEMO-BREAST-1"))
    assert "does not appear" in lung["crcl"]  # 60 is not in "at least 50 mL/min"
    assert "wrong section" in lung["prior_lines"]  # exclusion citing an inclusion sentence
    assert "not in the vocabulary" in lung["pregnancy"]
    assert "does not appear" in breast["anc"]  # 1.0 is not in "1.5 x 10^9/L"
    assert "do not exist" in breast["prior_lines"]  # cites E9


def test_sentences_losing_their_criterion_become_not_captured():
    """A dropped criterion leaves its sentence for a person, never silently satisfied."""
    assert _ext("DEMO-LUNG-1").not_captured == ["I5", "I6", "E2"]
    assert _ext("DEMO-PHASE1-1").not_captured == ["I1"]


def test_grounding_numbers():
    """Roman-numeral stages and ranges are read the way the trial text means them."""
    assert sentence_numbers("Histologically confirmed stage IV non-small cell lung cancer.") == {4.0}
    assert sentence_numbers("HER2-positive breast cancer, stage II to IV.") >= {2.0, 4.0}
    assert sentence_numbers("ECOG 0-2.") == {0.0, 2.0}


def test_unparseable_response_fails_loudly():
    """A response with no JSON criteria raises instead of admitting nothing silently."""
    with pytest.raises(ValueError):
        admit(TRIALS["DEMO-PHASE1-1"], "I could not find any criteria.")


def _patient(**fields):
    return Patient(
        "p", [RecordRow(f"p:{k}", k, v, "2026-11-01", "test") for k, v in fields.items()], {"setting": "urban"}
    )


def test_missing_value_is_needs_review_never_pass():
    """Unknown ECOG holds the patient for review even when everything else qualifies."""
    ext = _ext("DEMO-PHASE1-1")
    d = evaluate(_patient(age=60, brain_mets=False), ext)
    assert d.status == "needs_review"
    assert any("no ecog" in r for r in d.reasons)


def test_exclusion_condition_rules_out_with_its_row():
    """An exclusion that holds makes the patient ineligible and names the deciding row."""
    d = evaluate(_patient(age=60, ecog=0, brain_mets=True), _ext("DEMO-PHASE1-1"))
    assert d.status == "ineligible"
    assert any("p:brain_mets" in r for r in d.reasons)


def test_pass_lists_what_the_site_must_confirm():
    """A pre-screen pass still carries the uncaptured trial sentences."""
    d = evaluate(_patient(age=60, ecog=1, brain_mets=False), _ext("DEMO-PHASE1-1"))
    assert d.status == "prescreen_pass"
    assert d.site_confirms == ["I1: Advanced solid tumor with no standard therapy available."]


def test_cohort_missingness_is_as_planted():
    """Rural records miss biomarkers and ECOG at the planted (higher) rates."""
    cohort = generate(n=4000, seed=5)
    for fname, (urban_rate, rural_rate) in MISSING.items():
        for setting, rate in (("urban", urban_rate), ("rural", rural_rate)):
            group = [o for o, _ in cohort if o.attributes["setting"] == setting]
            missing = sum(1 for p in group if p.latest(fname) is None) / len(group)
            assert abs(missing - rate) < 0.04, (fname, setting, missing)
    assert all(c.latest(f) is not None for _, c in cohort[:50] for f in MISSING)


def test_equity_gap_is_found():
    """Rural patients who should pass the pre-screen are found less often, and it escalates."""
    exts = [_ext(t) for t in TRIALS]
    report, _ = equity_report(equity_rows(generate(n=1500, seed=2), exts))
    rural = next(r for r in report.results if r.name == "setting=rural")
    assert rural.status == "escalate"
    assert rural.evidence["group"] < rural.evidence["overall"]


def test_live_path_with_any_model_callable():
    """extract() sends the vocabulary and sentence IDs, then admits only what validates."""
    seen = {}

    def model(prompt):
        seen["prompt"] = prompt
        return json.dumps(
            {"criteria": [{"kind": "inclusion", "field": "age", "op": ">=", "value": 18, "cites": ["I3"]}]}
        )

    ext = extract(TRIALS["DEMO-PHASE1-1"], model)
    assert "[I3] Age 18 years or older." in seen["prompt"] and "ecog (number" in seen["prompt"]
    assert [c.field for c in ext.criteria] == ["age"]
    assert build_prompt(TRIALS["DEMO-PHASE1-1"]) == seen["prompt"]


def test_ctgov_split_handles_numbered_paragraph_and_inline_headers():
    from eligibility_pinned.ctgov import split_criteria

    numbered = "Inclusion Criteria:\n\n1. Age >= 18\n2. ECOG 0-1,\n   or 2 with approval\n\nExclusion Criteria:\n\n* Active brain metastases"
    inc, exc = split_criteria(numbered)
    assert inc == ["Age >= 18", "ECOG 0-1, or 2 with approval"]
    assert exc == ["Active brain metastases"]

    inline = "Inclusion Criteria Female, aged 18 or older.\n\nKi-67 \\<20%.\n\nExclusion Criteria\n\nPrior therapy."
    inc, exc = split_criteria(inline)
    assert inc == ["Female, aged 18 or older.", "Ki-67 <20%."]
    assert exc == ["Prior therapy."]


def test_ctgov_snapshot_loads_as_trials():
    import json
    from importlib import resources

    from eligibility_pinned.extract import Trial

    data = json.loads(
        resources.files("eligibility_pinned").joinpath("fixtures", "ctgov_trials.json").read_text("utf-8")
    )
    trials = [Trial.from_dict(t) for t in data["trials"]]
    assert len(trials) >= 50
    assert all(t.trial_id.startswith("NCT") and t.inclusion for t in trials)
    assert all(t.source == f"https://clinicaltrials.gov/study/{t.trial_id}" for t in trials)
