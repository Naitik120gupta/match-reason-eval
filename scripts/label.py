"""Hand-label match reasons so the judge can be calibrated against a human.

  python scripts/label.py        # labels up to 20 reasons from results/grounding.json
For each reason you see the resume, the job, and the reason (NOT the judge's verdict, to avoid
anchoring). Answer: is every factual claim in the reason supported by the resume or JD? (y/n)
Labels go to data/human_labels.jsonl. Re-run `python run.py` afterwards (it's cached, so free)
to add judge-vs-human agreement and Cohen's kappa to the report.
"""
import json
import random
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
matches = json.loads((ROOT / "results/grounding.json").read_text())
jobs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data/jobs.jsonl").read_text().splitlines() if l.strip()}
cands = {c["id"]: c for c in json.loads((ROOT / "data/candidates.json").read_text())}
out = ROOT / "data/human_labels.jsonl"
done = set()
if out.exists():
    done = {(d["candidate_id"], d["job_id"]) for d in map(json.loads, out.read_text().splitlines())}

todo = [m for m in matches if (m["candidate_id"], m["job_id"]) not in done]
random.Random(5).shuffle(todo)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for i, m in enumerate(todo[: max(0, n - len(done))]):
    c, j = cands[m["candidate_id"]], jobs[m["job_id"]]
    print("\n" + "=" * 90)
    print(f"[{len(done) + i + 1}/{n}]  CANDIDATE {c['name']} ({c['location']})\n{c['resume']}\n")
    print(f"JOB  {j['company']}: {j['title']} | {j['location']} | min exp {j['min_experience']} | {j['salary'] or 'no salary'}")
    print(textwrap.shorten(j["description"], 1800))
    print(f"\nREASON >>> {m['reason']}\n")
    a = ""
    while a not in ("y", "n", "q"):
        a = input("Every factual claim supported? [y/n, q=quit]: ").strip().lower()
    if a == "q":
        break
    note = input("Optional note (which claim is wrong): ").strip()
    with out.open("a") as f:
        f.write(json.dumps({"candidate_id": c["id"], "job_id": j["id"], "grounded": a == "y", "note": note}) + "\n")
print(f"\nSaved → {out}")
