"""LLM-as-judge for match reasons. Two separate checks, each in its own call to avoid halo effects:

1. Groundedness: break the reason into atomic claims, then label each one supported,
   unsupported or contradicted against the resume and the JD.
2. Dealbreakers: for each dealbreaker, is this job violated, ok or unclear?

The judge uses a different model family from the matcher, to reduce self-preference bias.
"""
from __future__ import annotations

import json

from .llm import chat_json, config
from .match import job_card

GROUND_SYS = (
    "You are a strict fact-checker for job-match explanations. Split the REASON into atomic factual claims "
    "(about the candidate, the job, or the fit). For each claim decide, using ONLY the CANDIDATE PROFILE (summary, preferences, resume) and JOB text:\n"
    "- supported: directly stated or a direct paraphrase\n"
    "- unsupported: not stated anywhere (including plausible-sounding inferences such as invented skills, "
    "years, salary, location, or perks)\n"
    "- contradicted: conflicts with the text\n"
    "Pure opinions ('great fit', 'exciting') and claims about other jobs in the shortlist are not checkable claims; skip them. Quote the evidence span when supported.\n"
    'Return JSON: {"claims": [{"claim": str, "about": "candidate|job|fit", "verdict": "supported|unsupported|contradicted", "evidence": str}]}'
)

DB_SYS = (
    "You check whether a job violates a candidate's dealbreakers. For each dealbreaker answer "
    "'violated', 'ok', or 'unclear' (not enough information), using only the job text and metadata.\n"
    'Return JSON: {"dealbreakers": [{"dealbreaker": str, "verdict": "violated|ok|unclear", "why": str}]}'
)


def groundedness(candidate: dict, job: dict, reason: str) -> dict:
    prefs = "; ".join(d["text"] for d in candidate["dealbreakers"])
    user = (
        f"CANDIDATE PROFILE\nsummary: {candidate['summary']}\nlocation: {candidate['location']}\n"
        f"stated preferences/dealbreakers: {prefs}\nresume:\n{candidate['resume']}\n\n"
        f"JOB\n{job_card(job, 4000)}\n\nREASON\n{reason}"
    )
    out = chat_json(config()["judge_model"], GROUND_SYS, user)
    claims = out.get("claims", [])
    bad = [c for c in claims if c.get("verdict") in ("unsupported", "contradicted")]
    return {"claims": claims, "n_claims": len(claims), "n_bad": len(bad), "grounded": len(bad) == 0, "bad_claims": bad}


def dealbreakers(candidate: dict, job: dict) -> list[dict]:
    dbs = [d["text"] for d in candidate["dealbreakers"]]
    user = f"CANDIDATE LOCATION: {candidate['location']}\nDEALBREAKERS: {json.dumps(dbs)}\n\nJOB\n{job_card(job, 2500)}"
    out = chat_json(config()["judge_model"], DB_SYS, user)
    got = out.get("dealbreakers", [])
    # align by position; fall back to text match
    res = []
    for i, d in enumerate(dbs):
        hit = next((g for g in got if g.get("dealbreaker", "").strip()[:30] == d[:30]), got[i] if i < len(got) else {})
        res.append({"dealbreaker": d, "verdict": hit.get("verdict", "unclear"), "why": hit.get("why", "")})
    return res
