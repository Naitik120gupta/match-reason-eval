"""Measure near-duplicate detection on real YC postings plus injected re-posts.

Positives: 4 realistic re-post variants of 10 real jobs (so 50 copies form duplicate groups).
Hard negatives: different roles at the SAME company (shared boilerplate), already in the data.
Output: results/dedup.json and a printed table.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.dedup import est_jaccard, find_duplicates, make_variants, minhash, normalize, shingles, job_text  # noqa: E402

jobs = [json.loads(l) for l in (ROOT / "data" / "jobs.jsonl").read_text().splitlines() if l.strip()]
rng = random.Random(3)
sources = rng.sample(jobs, 10)

corpus = list(jobs)
group = {j["id"]: j["id"] for j in jobs}
kinds = {}
for i, s in enumerate(sources):
    for kind, v in make_variants(s, seed=i):
        corpus.append(v)
        group[v["id"]] = s["id"]
        kinds[v["id"]] = kind

truth = {tuple(sorted((a, b))) for a, b in itertools.combinations(group, 2) if group[a] == group[b]}

# hard negatives: same company, different job
by_co: dict[str, list[dict]] = {}
for j in jobs:
    by_co.setdefault(j["company"], []).append(j)
hard_neg = []
for co, js in by_co.items():
    for a, b in itertools.combinations(js, 2):
        sa, sb = (minhash(shingles(normalize(job_text(x)))) for x in (a, b))
        hard_neg.append({"company": co, "a": a["title"], "b": b["title"], "est_jaccard": round(est_jaccard(sa, sb), 3)})

rows = []
for gate, th in itertools.product((False, True), (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    found = {(a, b) for a, b, _ in find_duplicates(corpus, threshold=th, title_gate=gate)}
    fps = sorted({tuple(sorted((group[a], group[b]))) for a, b in found - truth})
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    per_kind = {}
    for k in set(kinds.values()):
        ids = [v for v, kk in kinds.items() if kk == k]
        hit = sum(1 for v in ids if tuple(sorted((v, group[v]))) in found)
        per_kind[k] = f"{hit}/{len(ids)}"
    rows.append({
        "title_gate": gate, "false_positive_source_pairs": [list(p) for p in fps],
        "threshold": th, "pairs_true": len(truth), "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "recall": round(tp / len(truth), 3),
        "variant_to_original_recall_by_kind": per_kind,
    })

out = {"corpus_size": len(corpus), "real_jobs": len(jobs), "injected_variants": len(kinds),
       "by_threshold": rows, "hard_negatives_same_company": hard_neg}
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "dedup.json").write_text(json.dumps(out, indent=2))

print(f"corpus {len(corpus)} = {len(jobs)} real + {len(kinds)} injected re-posts; {len(truth)} true duplicate pairs")
print(f"{'gate':>5} {'th':>4} {'prec':>6} {'recall':>7} {'fp':>4}  per-kind recall (variant↔original)")
for r in rows:
    print(f"{str(r['title_gate']):>5} {r['threshold']:>4} {r['precision']:>6} {r['recall']:>7} {r['fp']:>4}  {r['variant_to_original_recall_by_kind']}")
print("false-positive source pairs (no gate, th=0.4):", next(r for r in rows if not r["title_gate"] and r["threshold"]==0.4)["false_positive_source_pairs"])
print("hard negatives (same company, different role):")
for h in hard_neg:
    print(f"  {h['company']}: '{h['a']}' vs '{h['b']}' → J≈{h['est_jaccard']}")
