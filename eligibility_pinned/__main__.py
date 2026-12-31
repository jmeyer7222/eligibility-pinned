"""Command line: ``python -m eligibility_pinned --demo`` (offline, deterministic).

    python -m eligibility_pinned --demo           # hand-written stand-in model responses
    python -m eligibility_pinned --demo --live    # ask Claude (needs ANTHROPIC_API_KEY + evidence-pinned[anthropic])
    python -m eligibility_pinned --demo --live --trials ctgov --limit 5   # real ClinicalTrials.gov trials

Prints: what the admission step kept and dropped per trial, pre-screen outcomes by
setting, and the monitor-gates equity evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources

from monitor_gates import to_markdown

from eligibility_pinned.cohort import generate
from eligibility_pinned.equity import equity_report, equity_rows, status_counts
from eligibility_pinned.extract import Trial, admit, extract


def _fixture(name: str) -> dict:
    return json.loads(resources.files("eligibility_pinned").joinpath("fixtures", name).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Run the demo end to end. Returns the monitor-gates exit code."""
    ap = argparse.ArgumentParser(
        prog="eligibility_pinned", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--demo", action="store_true", required=True)
    ap.add_argument("--live", action="store_true", help="call a real model instead of the stand-in responses")
    ap.add_argument(
        "--trials",
        choices=("illustrative", "ctgov"),
        default="illustrative",
        help="illustrative fixture trials, or the ClinicalTrials.gov snapshot (needs --live)",
    )
    ap.add_argument("--limit", type=int, default=0, help="use only the first N trials")
    args = ap.parse_args(argv)

    if args.trials == "ctgov" and not args.live:
        ap.error("--trials ctgov has no recorded responses; add --live")
    name = "trials.json" if args.trials == "illustrative" else "ctgov_trials.json"
    trials = [Trial.from_dict(t) for t in _fixture(name)["trials"]]
    if args.limit:
        trials = trials[: args.limit]
    if args.live:
        from evidence_pinned.adapters import anthropic_llm  # optional dependency

        llm = anthropic_llm(max_tokens=2048)
        extractions = [extract(t, llm) for t in trials]
    else:
        recorded = _fixture("recorded_responses.json")["responses"]
        extractions = [admit(t, json.dumps(recorded[t.trial_id])) for t in trials]

    out = sys.stdout
    out.write("## 1. Admission: what the model drafted, what code kept\n\n```\n")
    out.write("\n\n".join(e.report() for e in extractions) + "\n```\n\n")

    cohort = generate()
    out.write("## 2. Pre-screen outcomes on the records as they are\n\n")
    out.write("| Trial | Setting | prescreen_pass | needs_review | ineligible |\n|---|---|---:|---:|---:|\n")
    for ext in extractions:
        for setting, counts in sorted(status_counts(cohort, ext).items()):
            out.write(
                f"| {ext.trial.trial_id} | {setting} | {counts['prescreen_pass']} | "
                f"{counts['needs_review']} | {counts['ineligible']} |\n"
            )

    report, spec = equity_report(equity_rows(cohort, extractions))
    out.write("\n## 3. Equity: who should have been found, and was\n\n")
    out.write(to_markdown(report, spec))
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
