"""Who loses access to trials because of their records? Measured with monitor-gates.

For each patient and trial, the *label* is whether the patient passes the pre-screen on
their complete record (the truth), and the *score* is whether they pass on the record
as it actually is. Sensitivity (TPR) by group is then "of the patients who should have
been found, how many were". A gap there is a gap in access to trials.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from monitor_gates import Report, Spec, run, spec_from_dict, table_from_rows

from eligibility_pinned.extract import Extraction
from eligibility_pinned.match import Patient, evaluate

EQUITY_SPEC: dict[str, Any] = {
    "model": "trial pre-screen (eligibility-pinned demo)",
    "columns": {"score": "found", "label": "should_be_found", "threshold": 0.5},
    "subgroups": [
        {"column": "setting", "metric": "tpr", "min_n": 50, "actions": [{"at": 0.05, "action": "escalate"}]},
    ],
    "bootstrap": {"samples": 200, "confidence": 0.95, "seed": 3},
    "notes": {
        "label": "passes the pre-screen on the complete record",
        "score": "passes the pre-screen on the record as it is",
    },
}


def equity_rows(cohort: list[tuple[Patient, Patient]], extractions: list[Extraction]) -> list[dict[str, object]]:
    """One row per (patient, trial) where the patient has the trial's diagnosis or no diagnosis rule."""
    rows = []
    for observed, complete in cohort:
        for ext in extractions:
            truth = evaluate(complete, ext).status == "prescreen_pass"
            found = evaluate(observed, ext).status == "prescreen_pass"
            rows.append(
                {
                    "trial": ext.trial.trial_id,
                    "setting": observed.attributes["setting"],
                    "should_be_found": int(truth),
                    "found": int(found),
                }
            )
    return rows


def status_counts(cohort: list[tuple[Patient, Patient]], ext: Extraction) -> dict[str, Counter]:
    """Decision counts per setting for one trial, on the observed records."""
    out: dict[str, Counter] = {}
    for observed, _ in cohort:
        out.setdefault(observed.attributes["setting"], Counter())[evaluate(observed, ext).status] += 1
    return out


def equity_report(rows: list[dict[str, object]]) -> tuple[Report, Spec]:
    """Run the monitor-gates subgroup check on the pooled rows."""
    spec = spec_from_dict(EQUITY_SPEC)
    table = table_from_rows(rows)
    return run(spec, table, table), spec
