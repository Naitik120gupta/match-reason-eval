"""End-to-end match-reason eval.

  python run.py            # real run (needs GROQ_API_KEY or GEMINI_API_KEY in .env)
  python run.py --fake     # offline smoke test of the plumbing with a stub LLM (numbers are meaningless)

Stages (each writes to results/):
  1. matches.json      : the matcher picks the top 5 jobs + a reason for each of 5 synthetic candidates
  2. hard_filters      : do the matches break structured dealbreakers? (checked in code, so this is ground truth)
  3. grounding.json    : the judge breaks each reason into claims and checks each against the resume + JD
  4. judge_recall.json : the judge grades reasons with injected false claims (known ground truth)
  5. db_agreement.json : the LLM's dealbreaker verdicts vs the code checks on 40 balanced pairs
  6. report.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import hard_filters  # noqa: E402
from src import llm as llm_mod  # noqa: E402

RES = ROOT / "results"


def load():
    jobs = [json.loads(l) for l in (ROOT / "data/jobs.jsonl").read_text().splitlines() if l.strip()]
    cands = json.loads((ROOT / "data/candidates.json").read_text())
    return jobs, cands


def install_fake():
    """Stub LLM for testing the plumbing offline."""
    def fake(model, system, user, **kw):
        if "matching engine" in system:
            ids = [l.split(": ", 1)[1] for l in user.splitlines() if l.startswith("job_id: ")]
            return {"matches": [{"job_id": i, "rank": n + 1, "reason": f"Fits because of Python. Stub reason {n}."} for n, i in enumerate(ids[:5])]}
        if "fact-checker" in system:
            reason = user.split("REASON\n", 1)[1]
            bad = any(w in reason for w in ("hands-on", "based in", "years of industry"))
            return {"claims": [{"claim": "x", "about": "fit", "verdict": "unsupported" if bad else "supported", "evidence": ""}]}
        if "dealbreakers" in system:
            dbs = json.loads(user.split("DEALBREAKERS: ", 1)[1].split("\n", 1)[0])
            return {"dealbreakers": [{"dealbreaker": d, "verdict": "ok", "why": "stub"} for d in dbs]}
        return {}
    import src.match as m, src.judge as j
    m.chat_json = j.chat_json = fake


def stage(name):
    print(f"\n== {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    global RES
    if args.fake:
        install_fake()
        RES = ROOT / "results_fake"
    RES.mkdir(exist_ok=True)
    from src.match import match
    from src.judge import groundedness, dealbreakers
    from src.perturb import perturb

    jobs, cands = load()
    jobs_by = {j["id"]: j for j in jobs}
    cand_by = {c["id"]: c for c in cands}
    cfg = llm_mod.config()

    # 1. matches
    stage("1/5 matching")
    matches = []
    for c in cands:
        ms = match(c, jobs)
        print(f"  {c['id']}: {len(ms)} matches")
        matches += ms
    (RES / "matches.json").write_text(json.dumps(matches, indent=2, ensure_ascii=False))

    # 2. hard-filter violations (ground truth from metadata)
    stage("2/5 hard dealbreakers on matcher output")
    for m in matches:
        m["hard_violations"] = hard_filters.violations(cand_by[m["candidate_id"]], jobs_by[m["job_id"]])
    viol = [m for m in matches if m["hard_violations"]]
    print(f"  {len(viol)}/{len(matches)} matches break a structured dealbreaker")

    # 3. groundedness of real reasons
    stage("3/5 groundedness judge on real reasons")
    for i, m in enumerate(matches):
        g = groundedness(cand_by[m["candidate_id"]], jobs_by[m["job_id"]], m["reason"])
        m["grounding"] = g
        print(f"  [{i+1}/{len(matches)}] {'OK ' if g['grounded'] else 'BAD'} {m['candidate_id']} → {jobs_by[m['job_id']]['company']}", flush=True)
    (RES / "grounding.json").write_text(json.dumps(matches, indent=2, ensure_ascii=False))

    # 4. judge recall on injected defects
    stage("4/5 judge recall on injected false claims")
    pert = []
    partial = None
    try:
        for i, m in enumerate(matches):
            c, j = cand_by[m["candidate_id"]], jobs_by[m["job_id"]]
            for kind, text in perturb(m["reason"], c, j, seed=i):
                g = groundedness(c, j, text)
                pert.append({"kind": kind, "candidate_id": c["id"], "job_id": j["id"], "reason": text, "flagged": not g["grounded"], "bad_claims": g["bad_claims"]})
            print(f"  [{i+1}/{len(matches)}]", flush=True)
    except llm_mod.QuotaExhausted:
        partial = f"{len(pert)}/{3 * len(matches)} injected cases judged before the daily API quota ran out; re-run later to finish (cached calls are reused)."
        print("  QUOTA EXHAUSTED: " + partial, flush=True)
    (RES / "judge_recall.json").write_text(json.dumps(pert, indent=2, ensure_ascii=False))

    # 5. LLM dealbreaker verdicts vs code, on balanced pairs
    stage("5/5 dealbreaker judge vs code")
    rng = random.Random(11)
    pools = defaultdict(list)  # (cand, db_index, truth) -> jobs
    for c in cands:
        for di, db in enumerate(c["dealbreakers"]):
            for j in jobs:
                t = hard_filters.check(db, j)
                if t in ("ok", "violated"):
                    pools[t].append((c["id"], di, j["id"]))
    pairs = rng.sample(pools["violated"], min(20, len(pools["violated"]))) + rng.sample(pools["ok"], min(20, len(pools["ok"])))
    agree = []
    try:
      for k, (cid, di, jid) in enumerate(pairs):
          c, j = cand_by[cid], jobs_by[jid]
          verdicts = dealbreakers(c, j)
          llm_v = verdicts[di]["verdict"]
          truth = hard_filters.check(c["dealbreakers"][di], j)
          agree.append({"candidate_id": cid, "job_id": jid, "company": j["company"], "title": j["title"],
                        "dealbreaker": c["dealbreakers"][di]["text"], "code": truth, "llm": llm_v, "why": verdicts[di]["why"],
                        "job_location": j.get("location"), "job_min_exp": j.get("min_experience"), "job_role": j.get("role")})
          print(f"  [{k+1}/{len(pairs)}] code={truth:8s} llm={llm_v}", flush=True)
    except llm_mod.QuotaExhausted:
        partial = (partial or "") + f" Dealbreaker check: {len(agree)}/{len(pairs)} pairs done."
        print("  QUOTA EXHAUSTED during stage 5", flush=True)
    (RES / "db_agreement.json").write_text(json.dumps(agree, indent=2, ensure_ascii=False))

    write_report(matches, pert, agree, jobs_by, cfg, fake=args.fake, partial=partial)
    print(f"\nreport → {RES / 'report.md'}")


def pct(a, b):
    return f"{(100 * a / b):.0f}%" if b else "n/a"


def write_report(matches, pert, agree, jobs_by, cfg, fake=False, partial=None):
    dd = json.loads((ROOT / "results/dedup.json").read_text()) if (ROOT / "results/dedup.json").exists() else None
    n = len(matches)
    ungrounded = [m for m in matches if not m["grounding"]["grounded"]]
    hard = [m for m in matches if m["hard_violations"]]
    claims = [c for m in matches for c in m["grounding"]["claims"]]
    by_about = Counter((c.get("about"), c.get("verdict")) for c in claims)

    kinds = Counter(p["kind"] for p in pert)
    flagged = Counter(p["kind"] for p in pert if p["flagged"])

    tp = sum(1 for a in agree if a["code"] == "violated" and a["llm"] == "violated")
    fn = sum(1 for a in agree if a["code"] == "violated" and a["llm"] != "violated")
    fp = sum(1 for a in agree if a["code"] == "ok" and a["llm"] == "violated")
    tn = sum(1 for a in agree if a["code"] == "ok" and a["llm"] != "violated")
    unclear = sum(1 for a in agree if a["llm"] == "unclear")

    L = []
    L.append("# Match-Reason Eval: results" + (" (FAKE LLM: plumbing test only, numbers meaningless)" if fake else ""))
    L.append(f"\nMatcher: `{cfg['match_model']}` · Judge: `{cfg['judge_model']}` · Jobs: {len(jobs_by)} real, live YC postings (fetched 2026-12-03) · Candidates: 5 synthetic profiles\n")
    if partial:
        L.append(f"> **Partial run:** {partial}\n")
    L.append("## Headline numbers\n")
    L.append("| Metric | Value |\n|---|---|")
    L.append(f"| Match reasons containing ≥1 unsupported/contradicted claim | **{len(ungrounded)}/{n} ({pct(len(ungrounded), n)})** |")
    L.append(f"| Matches that break a *structured* dealbreaker (location / experience / role / visa), checked in code | **{len(hard)}/{n} ({pct(len(hard), n)})** |")
    L.append(f"| Judge recall on injected false claims | **{sum(flagged.values())}/{len(pert)} ({pct(sum(flagged.values()), len(pert))})** |")
    L.append(f"| LLM dealbreaker check vs code ground truth: caught violations | {tp}/{tp+fn} ({pct(tp, tp+fn)}) |")
    L.append(f"| LLM dealbreaker check: false alarms on OK pairs | {fp}/{fp+tn} ({pct(fp, fp+tn)}) |")
    L.append(f"| LLM answered 'unclear' | {unclear}/{len(agree)} |")
    if dd:
        best = next((r for r in dd["by_threshold"] if r["title_gate"] and r["threshold"] == 0.4), None)
        raw = next((r for r in dd["by_threshold"] if not r["title_gate"] and r["threshold"] == 0.4), None)
        if best and raw:
            L.append(f"| Duplicate-posting detection (MinHash, J≥0.4), body only | precision {raw['precision']}, recall {raw['recall']} |")
            L.append(f"| … plus same-company/similar-title gate | precision **{best['precision']}**, recall **{best['recall']}** |")

    L.append("\n## Where reasons go wrong\n")
    L.append("| Claim about | supported | unsupported | contradicted |\n|---|---|---|---|")
    for about in ("candidate", "job", "fit"):
        L.append(f"| {about} | {by_about[(about,'supported')]} | {by_about[(about,'unsupported')]} | {by_about[(about,'contradicted')]} |")

    L.append("\n### Examples of ungrounded claims (judge output; verify by hand before quoting)\n")
    for m in ungrounded[:8]:
        j = jobs_by[m["job_id"]]
        for c in m["grounding"]["bad_claims"][:2]:
            L.append(f"- **{m['candidate_id']} → {j['company']}, {j['title']}**: “{c.get('claim')}” → *{c.get('verdict')}*")

    L.append("\n### Matches that broke a structured dealbreaker\n")
    for m in hard[:10]:
        j = jobs_by[m["job_id"]]
        L.append(f"- **{m['candidate_id']} → {j['company']}, {j['title']}** ({j.get('location')}, min exp {j.get('min_experience')}): {'; '.join(m['hard_violations'])}")
    if not hard:
        L.append("- none")

    L.append("\n## Judge recall by injected defect\n")
    L.append("| Defect | Flagged |\n|---|---|")
    for k in sorted(kinds):
        L.append(f"| {k} | {flagged[k]}/{kinds[k]} ({pct(flagged[k], kinds[k])}) |")

    L.append("\n## LLM dealbreaker misses (code says violated, LLM says otherwise)\n")
    for a in [a for a in agree if a["code"] == "violated" and a["llm"] != "violated"][:8]:
        L.append(f"- {a['candidate_id']} × {a['company']}, {a['title']} ({a['job_location']}, {a['job_min_exp']}, {a['job_role']}). Dealbreaker: “{a['dealbreaker']}” → LLM said *{a['llm']}*")

    hl = ROOT / "data/human_labels.jsonl"
    if hl.exists():
        labels = [json.loads(l) for l in hl.read_text().splitlines() if l.strip()]
        by = {(m["candidate_id"], m["job_id"]): m for m in matches}
        pairs = [(l["grounded"], by[(l["candidate_id"], l["job_id"])]["grounding"]["grounded"]) for l in labels if (l["candidate_id"], l["job_id"]) in by]
        if pairs:
            agree_n = sum(h == j for h, j in pairs)
            po = agree_n / len(pairs)
            ph = sum(h for h, _ in pairs) / len(pairs)
            pj = sum(j for _, j in pairs) / len(pairs)
            pe = ph * pj + (1 - ph) * (1 - pj)
            kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
            L.append(f"\n## Judge vs human labels\n\n{agree_n}/{len(pairs)} agreement ({pct(agree_n, len(pairs))}), Cohen's κ = {kappa:.2f}\n")
    else:
        L.append("\n## Judge vs human labels\n\nNot labelled yet: run `python scripts/label.py`.\n")

    (RES / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
