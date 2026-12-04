"""Near-duplicate job-posting detection with MinHash + LSH (pure Python, no dependencies).

Why: a feed that re-reads postings every day sees the same job reposted, re-titled, or
syndicated with small edits. Exact hashing misses all of these; MinHash over word shingles
catches them cheaply, and LSH banding avoids O(n^2) comparisons at millions of postings.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict

NUM_PERM = 128
BANDS = 32  # 32 bands x 4 rows: candidate pairs from Jaccard of about 0.4 upward
ROWS = NUM_PERM // BANDS
_P = (1 << 61) - 1
_rng = random.Random(42)
_A = [_rng.randrange(1, _P) for _ in range(NUM_PERM)]
_B = [_rng.randrange(0, _P) for _ in range(NUM_PERM)]

BOILERPLATE = re.compile(
    r"(equal opportunity employer.*|we are an equal.*|benefits?:.*|apply now.*)", re.I
)


def normalize(text: str) -> list[str]:
    text = BOILERPLATE.sub(" ", text.lower())
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return text.split()


def shingles(tokens: list[str], k: int = 5) -> set[int]:
    if len(tokens) < k:
        return {hash(" ".join(tokens))}
    return {
        int.from_bytes(hashlib.blake2b(" ".join(tokens[i : i + k]).encode(), digest_size=8).digest(), "big")
        for i in range(len(tokens) - k + 1)
    }


def minhash(sh: set[int]) -> list[int]:
    return [min(((a * x + b) % _P) for x in sh) for a, b in zip(_A, _B)]


def est_jaccard(m1: list[int], m2: list[int]) -> float:
    return sum(x == y for x, y in zip(m1, m2)) / NUM_PERM


def job_text(j: dict) -> str:
    # Company + title + body. Company is included on purpose: two different companies with
    # the same boilerplate JD are not duplicates.
    return f"{j.get('company','')} {j.get('title','')}\n{j.get('description','')}"


LOC_WORDS = {"remote", "india", "in", "us", "usa", "uk", "onsite", "on", "site", "hybrid", "full", "time",
             "fulltime", "part", "contract", "intern", "the", "new", "york", "sf", "bangalore", "bengaluru"}


def title_tokens(t: str) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", (t or "").lower()).split() if w not in LOC_WORDS}


def titles_compatible(a: dict, b: dict, min_j: float = 0.5) -> bool:
    """Same company + similar role title (ignoring location/format words like '(Remote)', '- India')."""
    if (a.get("company") or "").lower() != (b.get("company") or "").lower():
        return False
    ta, tb = title_tokens(a.get("title", "")), title_tokens(b.get("title", ""))
    if not ta or not tb:
        return True
    return len(ta & tb) / len(ta | tb) >= min_j


def find_duplicates(jobs: list[dict], threshold: float = 0.6, title_gate: bool = False) -> list[tuple[str, str, float]]:
    sigs = {j["id"]: minhash(shingles(normalize(job_text(j)))) for j in jobs}
    buckets: dict[tuple, list[str]] = defaultdict(list)
    for jid, sig in sigs.items():
        for b in range(BANDS):
            buckets[(b, tuple(sig[b * ROWS : (b + 1) * ROWS]))].append(jid)
    cand = set()
    for ids in buckets.values():
        for i in range(len(ids)):
            for k in range(i + 1, len(ids)):
                cand.add(tuple(sorted((ids[i], ids[k]))))
    byid = {j["id"]: j for j in jobs}
    out = []
    for a, b in cand:
        s = est_jaccard(sigs[a], sigs[b])
        if title_gate and not titles_compatible(byid[a], byid[b]):
            continue
        if s >= threshold:
            out.append((a, b, round(s, 3)))
    return sorted(out, key=lambda t: -t[2])


# ---------- synthetic near-duplicates, used to measure recall ----------

def make_variants(job: dict, seed: int) -> list[tuple[str, dict]]:
    """Realistic re-post edits. Returns (kind, new_job) pairs."""
    r = random.Random(seed)
    desc = job["description"]
    paras = [p for p in desc.split("\n\n") if p.strip()]
    out = []

    v = dict(job, id=job["id"] + "~retitle", title=job["title"] + " (Remote)")
    out.append(("retitle", v))

    shuffled = paras[:]
    r.shuffle(shuffled)
    out.append(("reorder_paragraphs", dict(job, id=job["id"] + "~reorder", description="\n\n".join(shuffled))))

    trimmed = "\n\n".join(paras[: max(1, int(len(paras) * 0.7))])
    out.append(("truncated_30pct", dict(job, id=job["id"] + "~trunc", description=trimmed)))

    syn = {"build": "create", "team": "group", "experience": "background", "strong": "solid",
           "you will": "you'll", "we are": "we're", "customers": "clients", "work": "collaborate"}
    d2 = desc
    for k, v2 in syn.items():
        d2 = re.sub(rf"\b{k}\b", v2, d2, flags=re.I)
    out.append(("word_swaps", dict(job, id=job["id"] + "~swap", description=d2 + "\n\nBenefits: health, 401k, flexible PTO.")))
    return out
