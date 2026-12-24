"""A synthetic oncology cohort with one planted inequity: records are less complete
for rural patients.

Every patient has a full set of true attributes. What reaches the record depends on
setting: biomarker tests and performance-status notes are missing far more often for
rural patients (in this demo, 40% vs 10% and 30% vs 5%). Nothing about their disease
differs. So any gap in who passes the pre-screen comes from the records, not the patients.
"""

from __future__ import annotations

import random

from eligibility_pinned.match import Patient, RecordRow

MISSING = {
    # field: (urban missing rate, rural missing rate)
    "egfr_mutation": (0.10, 0.40),
    "her2": (0.10, 0.40),
    "ecog": (0.05, 0.30),
    "crcl": (0.05, 0.15),
    "anc": (0.05, 0.15),
}


def _truth(rng: random.Random) -> dict[str, object]:
    diagnosis = rng.choices(["nsclc", "breast", "colorectal", "other_solid"], [0.35, 0.35, 0.15, 0.15])[0]
    return {
        "age": rng.randint(35, 85),
        "ecog": rng.choices([0, 1, 2, 3], [0.35, 0.40, 0.18, 0.07])[0],
        "stage": rng.choices([1, 2, 3, 4], [0.10, 0.20, 0.25, 0.45])[0],
        "diagnosis": diagnosis,
        "egfr_mutation": "positive" if diagnosis == "nsclc" and rng.random() < 0.30 else "negative",
        "her2": "positive" if diagnosis == "breast" and rng.random() < 0.25 else "negative",
        "prior_lines": rng.choices([0, 1, 2, 3, 4], [0.30, 0.30, 0.20, 0.12, 0.08])[0],
        "brain_mets": rng.random() < 0.12,
        "crcl": round(rng.gauss(75, 20), 1),
        "anc": round(max(0.3, rng.gauss(3.2, 1.2)), 2),
    }


def _rows(pid: str, truth: dict[str, object], drop: set[str]) -> list[RecordRow]:
    sources = {"egfr_mutation": "pathology", "her2": "pathology", "ecog": "clinic note", "crcl": "lab", "anc": "lab"}
    return [
        RecordRow(f"{pid}:{f}", f, v, "2026-11-01", sources.get(f, "registry"))
        for f, v in truth.items()
        if f not in drop
    ]


def generate(n: int = 2000, seed: int = 11) -> list[tuple[Patient, Patient]]:
    """(observed, complete) record pairs. The complete record is the ground truth."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        pid = f"P{i:05d}"
        setting = "rural" if rng.random() < 0.30 else "urban"
        truth = _truth(rng)
        col = 1 if setting == "rural" else 0
        drop = {f for f, rates in MISSING.items() if rng.random() < rates[col]}
        attrs = {"setting": setting}
        out.append((Patient(pid, _rows(pid, truth, drop), attrs), Patient(pid, _rows(pid, truth, set()), attrs)))
    return out
