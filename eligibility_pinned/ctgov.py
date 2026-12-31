"""Real trials from ClinicalTrials.gov (API v2, public, no key).

``fetch`` pulls recruiting studies for a condition; ``to_trial`` splits a study's
free-text eligibility block into numbered inclusion (I1..) and exclusion (E1..)
sentences, the form the extraction step cites. Splitting is deliberately simple:
one list item or paragraph becomes one sentence, and sub-bullets stay separate sentences. A
criterion that spans several items is still captured, because a drafted criterion
may cite more than one sentence.

    python -m eligibility_pinned.ctgov "EGFR non-small cell lung cancer" > trials.json
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
from typing import Any

from eligibility_pinned.extract import Trial

API = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = ",".join(  # noqa: FLY002 - one field per line reads better
    [
        "protocolSection.identificationModule.nctId",
        "protocolSection.identificationModule.briefTitle",
        "protocolSection.statusModule.overallStatus",
        "protocolSection.conditionsModule.conditions",
        "protocolSection.designModule.phases",
        "protocolSection.eligibilityModule",
    ]
)

_EXCLUSION = re.compile(r"\**\s*\bexclusion criteria\b\s*:?\s*\**", re.IGNORECASE)
_INCLUSION = re.compile(r"^\s*\**\s*\binclusion criteria\b\s*:?\s*\**", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[*\-•]|[a-z][.)])\s+", re.IGNORECASE)


def fetch(condition: str, *, page_size: int = 20, phase: str | None = None, timeout: float = 20.0) -> list[dict]:
    """Recruiting studies for ``condition``, as raw API JSON."""
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "fields": FIELDS,
        "pageSize": str(page_size),
        "format": "json",
    }
    if phase:
        params["filter.advanced"] = f"AREA[Phase]{phase}"
    url = f"{API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "eligibility-pinned/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")).get("studies", [])


def _items(block: str) -> list[str]:
    """One sentence per list item; wrapped lines are joined to their item."""
    out: list[str] = []
    new_item = True  # a list bullet or a blank line starts a new item
    for raw in block.replace("\\<", "<").replace("\\>", ">").replace("\\", "").splitlines():
        line = raw.strip()
        if not line:
            new_item = True
            continue
        if _BULLET.match(line) or new_item or not out:
            new_item = False
            out.append(_BULLET.sub("", line).strip())
        else:
            out[-1] = f"{out[-1]} {line}"
    return [s for s in out if s and (not s.endswith(":") or len(s) > 60)]


def split_criteria(text: str) -> tuple[list[str], list[str]]:
    """Split a ClinicalTrials.gov eligibility block into inclusion and exclusion items."""
    parts = _EXCLUSION.split(text, maxsplit=1)
    inclusion = _INCLUSION.sub("", parts[0])
    exclusion = parts[1] if len(parts) > 1 else ""
    return _items(inclusion), _items(exclusion)


def to_trial(study: dict[str, Any]) -> Trial | None:
    """A Trial from one API study, or None if it has no usable eligibility text."""
    proto = study.get("protocolSection", {})
    ident = proto.get("identificationModule", {})
    elig = proto.get("eligibilityModule", {})
    inc, exc = split_criteria(elig.get("eligibilityCriteria", ""))
    if not inc:
        return None
    # The structured age fields are part of eligibility too: add them as a sentence.
    lo, hi = elig.get("minimumAge"), elig.get("maximumAge")
    if lo or hi:
        inc.append(f"Age (structured field): minimum {lo or 'none'}, maximum {hi or 'none'}.")
    nct = ident.get("nctId", "")
    return Trial(nct, ident.get("briefTitle", ""), tuple(inc), tuple(exc), f"https://clinicaltrials.gov/study/{nct}")


def to_fixture(studies: list[dict]) -> dict:
    """The JSON form ``Trial.from_dict`` reads."""
    trials = [t for t in (to_trial(s) for s in studies) if t]
    return {
        "source": "ClinicalTrials.gov API v2 (public). Snapshot; trials change, check the live record.",
        "trials": [
            {"id": t.trial_id, "title": t.title, "inclusion": t.inclusion, "exclusion": t.exclusion, "source": t.source}
            for t in trials
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Fetch recruiting trials for a condition and print them in fixture form."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    json.dump(to_fixture(fetch(" ".join(args))), sys.stdout, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
