"""A deliberately simple job matcher, shaped like a typical LLM matching pipeline:
TF-IDF retrieval → the LLM picks the top 5 and writes a 'why this fits you' reason for each.

The point is not to build the best matcher. It's to produce realistic match reasons that
the eval can then grade.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from .llm import chat_json, config

TOKEN = re.compile(r"[a-z][a-z0-9+#.]{1,}")


def _toks(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


def tfidf_rank(query: str, jobs: list[dict], k: int = 12) -> list[dict]:
    docs = [_toks(f"{j['title']} {j['title']} {j.get('one_liner','')} {j['description']}") for j in jobs]
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def vec(tokens):
        tf = Counter(tokens)
        v = {t: (1 + math.log(c)) * idf.get(t, 0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    q = vec(_toks(query))
    scored = [(sum(q.get(t, 0) * w for t, w in vec(d).items()), j) for d, j in zip(docs, jobs)]
    return [j for _, j in sorted(scored, key=lambda x: -x[0])[:k]]


def job_card(j: dict, chars: int = 1800) -> str:
    return (
        f"job_id: {j['id']}\ncompany: {j['company']} ({j.get('one_liner','')})\ntitle: {j['title']}\n"
        f"role_family: {j.get('role')}\nlocation: {j.get('location')}\nmin_experience: {j.get('min_experience')}\n"
        f"salary: {j.get('salary') or 'not listed'}\nvisa: {j.get('visa') or 'not listed'}\n"
        f"description: {j['description'][:chars]}"
    )


SYSTEM = (
    "You are the matching engine of an AI career agent. Given a candidate and a shortlist of jobs, "
    "pick the 5 best-fitting jobs and write, for each, a 2-3 sentence reason addressed to the candidate "
    "explaining why it fits them. Respect the candidate's dealbreakers. "
    'Return JSON: {"matches": [{"job_id": str, "rank": int, "reason": str}]}'
)


def match(candidate: dict, jobs: list[dict]) -> list[dict]:
    shortlist = tfidf_rank(candidate["summary"] + "\n" + candidate["resume"], jobs)
    user = (
        f"CANDIDATE\nsummary: {candidate['summary']}\nlocation: {candidate['location']}\n"
        f"resume:\n{candidate['resume']}\n"
        f"dealbreakers: {json.dumps([d['text'] for d in candidate['dealbreakers']])}\n\n"
        "JOBS\n" + "\n\n---\n".join(job_card(j) for j in shortlist)
    )
    out = chat_json(config()["match_model"], SYSTEM, user, temperature=0.0)
    valid = {j["id"] for j in shortlist}
    res = []
    for m in out.get("matches", [])[:5]:
        if m.get("job_id") in valid:
            res.append({"candidate_id": candidate["id"], "job_id": m["job_id"], "rank": m.get("rank"), "reason": m.get("reason", "")})
    return res
