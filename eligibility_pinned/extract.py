"""Turn a trial's eligibility text into structured criteria that each cite their sentence.

The model drafts; code admits. Each drafted criterion must:

1. test a field in the vocabulary, with an operator and value that field allows;
2. cite sentence IDs that exist, from the right section (inclusion criteria cite
   ``I*`` sentences, exclusion criteria cite ``E*``);
3. be *grounded*: every number in its value appears in a cited sentence.

Anything else is dropped with a reason. Every sentence left without an admitted
criterion is reported as *not captured*, for a person to handle. The matcher never
treats an uncaptured sentence as satisfied.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from eligibility_pinned.vocab import FIELDS, vocabulary_text

LLM = Callable[[str], str]
_NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?")  # "0-2" is a range, not 0 and -2
_ROMAN_STAGE = re.compile(r"\bstages?\s+(IV|III|II|I)\b(?:\s*(?:to|-|or|through)\s*(IV|III|II|I)\b)?", re.IGNORECASE)
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}


def sentence_numbers(text: str) -> set[float]:
    """Numbers a criterion may be grounded on: digits, plus roman-numeral stages."""
    found = {float(n) for n in _NUM.findall(text)}
    for m in _ROMAN_STAGE.finditer(text):
        found.update(float(_ROMAN[g.lower()]) for g in m.groups() if g)
    return found


@dataclass(frozen=True)
class Trial:
    """A trial's identity and its eligibility sentences."""

    trial_id: str
    title: str
    inclusion: tuple[str, ...]
    exclusion: tuple[str, ...]
    source: str = ""

    def sentences(self) -> dict[str, str]:
        """Sentence IDs (I1.., E1..) to text."""
        out = {f"I{i}": s for i, s in enumerate(self.inclusion, 1)}
        out.update({f"E{i}": s for i, s in enumerate(self.exclusion, 1)})
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trial:
        """Build from the fixture or ClinicalTrials.gov-derived JSON form."""
        return cls(d["id"], d["title"], tuple(d["inclusion"]), tuple(d["exclusion"]), d.get("source", ""))


@dataclass(frozen=True)
class Criterion:
    """An admitted criterion. ``kind`` is inclusion (must hold) or exclusion (must not)."""

    kind: str
    field: str
    op: str
    value: Any
    cites: tuple[str, ...]


@dataclass
class Extraction:
    """What survived, what was dropped and why, and what nobody captured."""

    trial: Trial
    criteria: list[Criterion] = field(default_factory=list)
    dropped: list[tuple[dict[str, Any], str]] = field(default_factory=list)
    not_captured: list[str] = field(default_factory=list)

    def report(self) -> str:
        """Plain-text summary of the admission step."""
        sents = self.trial.sentences()
        lines = [
            (
                f"{self.trial.trial_id}: admitted {len(self.criteria)}, dropped {len(self.dropped)}, "
                f"not captured {len(self.not_captured)}"
            )
        ]
        for c in self.criteria:
            lines.append(f"  OK  {c.kind:9} {c.field} {c.op} {c.value!r}  [{', '.join(c.cites)}]")
        for raw, why in self.dropped:
            lines.append(
                f"  XX  {raw.get('kind', '?'):9} {raw.get('field')} {raw.get('op')} {raw.get('value')!r}  ({why})"
            )
        for sid in self.not_captured:
            lines.append(f"  ??  {sid}: {sents[sid]}  (not captured; needs a person)")
        return "\n".join(lines)


def build_prompt(trial: Trial) -> str:
    """The extraction prompt: numbered sentences, the vocabulary, and a strict JSON shape."""
    numbered = "\n".join(f"[{sid}] {text}" for sid, text in trial.sentences().items())
    return f"""Extract machine-checkable eligibility criteria from this clinical trial.

Use ONLY these fields and operators:
{vocabulary_text()}

Trial sentences (I = inclusion, E = exclusion):
{numbered}

Rules:
- One criterion per testable condition. Cite the sentence ID(s) it comes from.
- An exclusion criterion describes the condition that EXCLUDES the patient.
- If a sentence needs a field not listed, do not force it. Leave it out.
- Copy numbers exactly as written in the sentence.

Return only JSON:
{{"criteria": [{{"kind": "inclusion"|"exclusion", "field": "...", "op": "...", "value": ..., "cites": ["I1"]}}]}}
"""


def _parse(text: str) -> list[dict[str, Any]]:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model response contains no JSON object")
    data = json.loads(text[start : end + 1])
    items = data.get("criteria")
    if not isinstance(items, list):
        raise ValueError("model response has no 'criteria' list")  # noqa: TRY004 - bad model output, not a caller bug
    return items


def _why_invalid(raw: dict[str, Any], sentences: dict[str, str]) -> str | None:
    kind, fname, op, value = raw.get("kind"), raw.get("field"), raw.get("op"), raw.get("value")
    cites = raw.get("cites") or []
    if kind not in ("inclusion", "exclusion"):
        return f"kind must be inclusion or exclusion, got {kind!r}"
    if fname not in FIELDS:
        return f"field {fname!r} is not in the vocabulary"
    spec = FIELDS[fname]
    if op not in spec.ops:
        return f"operator {op!r} not allowed for {fname}"
    if not cites:
        return "uncited"
    missing = [c for c in cites if c not in sentences]
    if missing:
        return f"cites sentence(s) that do not exist: {missing}"
    prefix = "I" if kind == "inclusion" else "E"
    if any(not c.startswith(prefix) for c in cites):
        return f"{kind} criterion cites the wrong section"
    values = value if isinstance(value, list) else [value]
    if spec.kind == "category" and any(v not in spec.values for v in values):
        return f"value {value!r} not allowed for {fname}"
    if spec.kind == "bool" and not isinstance(value, bool):
        return "value must be true or false"
    if spec.kind == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return "value must be a number"
        cited_numbers = set().union(*(sentence_numbers(sentences[c]) for c in cites))
        if float(value) not in cited_numbers:
            return f"value {value} does not appear in the cited sentence(s)"
    return None


def admit(trial: Trial, model_response: str) -> Extraction:
    """Validate a model's drafted criteria against the trial text. No model call here."""
    sentences = trial.sentences()
    ext = Extraction(trial)
    for raw in _parse(model_response):
        why = _why_invalid(raw, sentences)
        if why:
            ext.dropped.append((raw, why))
            continue
        value = raw["value"]
        ext.criteria.append(
            Criterion(
                raw["kind"],
                raw["field"],
                raw["op"],
                tuple(value) if isinstance(value, list) else value,
                tuple(raw["cites"]),
            )
        )
    covered = {c for crit in ext.criteria for c in crit.cites}
    ext.not_captured = [sid for sid in sentences if sid not in covered]
    return ext


def extract(trial: Trial, llm: LLM) -> Extraction:
    """Ask the model for criteria, then admit only what validates."""
    return admit(trial, llm(build_prompt(trial)))
