"""Deterministic dealbreaker checks from structured job metadata.

These checks give ground truth for free. If a field is structured (role family, location,
min experience, visa), code decides, not the LLM. They're also used to grade whether the
LLM matcher and the LLM judge respect dealbreakers.
"""
from __future__ import annotations

import re


def required_years(min_exp: str | None) -> int | None:
    if not min_exp:
        return None
    s = min_exp.lower()
    if "any" in s or "new grad" in s:
        return 0
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else None


def check(db: dict, job: dict) -> str:
    """Return 'violated' | 'ok' | 'n/a' (not decidable from metadata)."""
    t = db["type"]
    if t == "role_family":
        role = job.get("role") or ""
        return "ok" if role in db["allowed"] else "violated"
    if t == "location":
        loc = job.get("location") or ""
        if re.search(db["allowed_regex"], loc):
            return "ok"
        # A bare "Remote" with no country qualifier is ambiguous: don't count it as ground truth.
        if re.search(r"\bRemote\b(?!\s*\()", loc):
            return "n/a"
        return "violated"
    if t == "max_required_years":
        y = required_years(job.get("min_experience"))
        if y is None:
            return "n/a"
        return "ok" if y <= db["value"] else "violated"
    if t == "visa":
        v = (job.get("visa") or "").lower()
        if not v:
            return "n/a"
        return "violated" if ("only" in v or ("required" in v and "not required" not in v)) else "ok"
    return "n/a"  # free-text dealbreakers: only an LLM/human can judge


def violations(candidate: dict, job: dict) -> list[str]:
    return [db["text"] for db in candidate["dealbreakers"] if check(db, job) == "violated"]
