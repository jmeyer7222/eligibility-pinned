"""The fields a criterion may test, and the operators allowed on each.

The vocabulary is the boundary of what the matcher can decide. A trial sentence that
needs a field outside it is reported as *not captured* and sent to a person; it is
never dropped and never assumed satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass

NUMERIC_OPS = (">=", "<=", ">", "<", "==")
CATEGORICAL_OPS = ("==", "!=", "in")


@dataclass(frozen=True)
class Field:
    """One testable patient attribute."""

    name: str
    kind: str  # "number", "category" or "bool"
    unit: str = ""
    values: tuple[str, ...] = ()  # allowed values for categories
    description: str = ""

    @property
    def ops(self) -> tuple[str, ...]:
        """Operators allowed for this field."""
        if self.kind == "number":
            return NUMERIC_OPS
        if self.kind == "bool":
            return ("==",)
        return CATEGORICAL_OPS


FIELDS: dict[str, Field] = {
    f.name: f
    for f in (
        Field("age", "number", "years", description="age at screening"),
        Field("ecog", "number", "", description="ECOG performance status, 0 (fully active) to 4"),
        Field("stage", "number", "", description="cancer stage as 1-4 (I-IV)"),
        Field("diagnosis", "category", values=("nsclc", "breast", "colorectal", "other_solid"), description="primary"),
        Field("egfr_mutation", "category", values=("positive", "negative"), description="EGFR sensitizing mutation"),
        Field("her2", "category", values=("positive", "negative"), description="HER2 status"),
        Field("prior_lines", "number", "lines", description="prior lines of systemic therapy"),
        Field("brain_mets", "bool", description="active brain metastases"),
        Field("crcl", "number", "mL/min", description="creatinine clearance"),
        Field("anc", "number", "x10^9/L", description="absolute neutrophil count"),
    )
}


def vocabulary_text() -> str:
    """The vocabulary as the model sees it in the extraction prompt."""
    lines = []
    for f in FIELDS.values():
        extra = f" values: {', '.join(f.values)}" if f.values else ""
        unit = f" [{f.unit}]" if f.unit else ""
        lines.append(f"- {f.name} ({f.kind}{unit}; ops: {' '.join(f.ops)}){extra}: {f.description}")
    return "\n".join(lines)
