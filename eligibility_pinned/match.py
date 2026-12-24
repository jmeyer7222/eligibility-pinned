"""Decide each patient's eligibility in code, citing the record rows behind each answer.

Per criterion the answer is ``met``, ``not_met`` or ``unknown`` (no usable value in the
record). Per patient:

* ``ineligible`` if any inclusion is not met or any exclusion condition holds (cited);
* ``needs_review`` if nothing rules them out but any criterion is unknown;
* ``prescreen_pass`` when every admitted criterion is decided in their favour.

This is a pre-screen, not an eligibility determination. Trial sentences that no admitted
criterion captured (consent, hypersensitivity, "no standard therapy") are listed on every
decision for the trial site to confirm.

Missing data is never read as "fine". That is the point, and it is also where inequity
enters: patients whose records are less complete land in ``needs_review`` more often.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any

from eligibility_pinned.extract import Criterion, Extraction

_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq, "!=": operator.ne}


@dataclass(frozen=True)
class RecordRow:
    """One fact in a patient's record, with where it came from."""

    row_id: str
    field: str
    value: Any
    date: str
    source: str


@dataclass
class Patient:
    """A patient's record plus attributes used only for the equity report."""

    patient_id: str
    rows: list[RecordRow]
    attributes: dict[str, str] = field(default_factory=dict)

    def latest(self, fname: str) -> RecordRow | None:
        """The most recent row for a field (ISO dates sort as strings)."""
        rows = [r for r in self.rows if r.field == fname]
        return max(rows, key=lambda r: r.date) if rows else None


@dataclass(frozen=True)
class CriterionResult:
    """One criterion's answer for one patient, with the row that decided it."""

    criterion: Criterion
    answer: str  # met | not_met | unknown
    row_id: str | None


@dataclass
class Decision:
    """A patient's overall result for one trial and the reasons."""

    patient_id: str
    trial_id: str
    status: str  # prescreen_pass | ineligible | needs_review
    results: list[CriterionResult]
    reasons: list[str]
    site_confirms: list[str] = field(default_factory=list)  # uncaptured trial sentences


def _holds(c: Criterion, value: Any) -> bool:
    if c.op == "in":
        return value in c.value
    return _OPS[c.op](value, c.value)


def evaluate(patient: Patient, ext: Extraction) -> Decision:
    """Evaluate every admitted criterion and combine them into one decision."""
    results, reasons = [], []
    blocked = unknown = False
    for c in ext.criteria:
        row = patient.latest(c.field)
        if row is None:
            results.append(CriterionResult(c, "unknown", None))
            unknown = True
            reasons.append(f"no {c.field} in record ({c.kind}, {', '.join(c.cites)})")
            continue
        condition = _holds(c, row.value)
        ok = condition if c.kind == "inclusion" else not condition
        results.append(CriterionResult(c, "met" if ok else "not_met", row.row_id))
        if not ok:
            blocked = True
            reasons.append(f"{c.kind} {c.field} {c.op} {c.value!r} decided by {row.row_id} ({row.value!r})")
    if blocked:
        status = "ineligible"
    elif unknown:
        status = "needs_review"
    else:
        status = "prescreen_pass"
    sents = ext.trial.sentences()
    confirms = [f"{sid}: {sents[sid]}" for sid in ext.not_captured]
    return Decision(patient.patient_id, ext.trial.trial_id, status, results, reasons, confirms)
