"""Collect real, public job descriptions from the YC job board (ycombinator.com/jobs).

Polite: one request per second, public pages only, nothing behind a login.
Output: data/jobs.jsonl, with one job per line:
{id, company, title, location, type, min_experience, salary, url, one_liner, description}
"""
from __future__ import annotations

import html
import json
import random
import re
import sys
import time
from pathlib import Path

import requests

BASE = "https://www.ycombinator.com"
LIST_PAGES = [
    "/jobs/role/software-engineer",
    "/jobs/role/software-engineer/remote",
    "/jobs/role/software-engineer/india",
    "/jobs/l/remote",
    "/jobs/location/india",
    "/jobs/role/product-manager",
    "/jobs/role/designer",
    "/jobs/role/sales-manager",
    "/jobs/role/operations",
]
UA = {"User-Agent": "Mozilla/5.0 (job-match-eval research script)"}
OUT = Path(__file__).resolve().parent.parent / "data" / "jobs.jsonl"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 40


def page_props(url: str) -> dict | None:
    r = requests.get(url, headers=UA, timeout=30)
    if r.status_code != 200:
        return None
    m = re.search(r'data-page="([^"]+)"', r.text)
    if not m:
        return None
    return json.loads(html.unescape(m.group(1))).get("props", {})


def clean(md: str) -> str:
    md = md.replace("\\\n", "\n").replace("\\", "")
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def main() -> None:
    listings: dict[str, dict] = {}
    for path in LIST_PAGES:
        props = page_props(BASE + path)
        time.sleep(1)
        if not props:
            print(f"skip {path}", file=sys.stderr)
            continue
        for j in props.get("jobPostings") or []:
            listings.setdefault(j["url"], j)
        print(f"{path}: total unique {len(listings)}", file=sys.stderr)

    # Mix: engineering roles first (the interesting matches), plus some non-eng distractors.
    items = list(listings.values())
    random.Random(7).shuffle(items)
    eng = [j for j in items if j.get("role") == "eng"]
    other = [j for j in items if j.get("role") != "eng"]
    picked = eng[: int(TARGET * 0.75)] + other[: TARGET - int(TARGET * 0.75)]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for j in picked:
            props = page_props(BASE + j["url"])
            time.sleep(1)
            if not props or not props.get("job", {}).get("description"):
                continue
            job = props["job"]
            rec = {
                "id": f"yc-{job['id']}",
                "company": job.get("companyName"),
                "batch": job.get("companyBatchName"),
                "title": (job.get("title") or "").strip(),
                "location": job.get("location"),
                "type": job.get("type"),
                "role": job.get("prettyRole"),
                "min_experience": job.get("minExperience"),
                "salary": job.get("salaryRange"),
                "visa": job.get("visa"),
                "url": BASE + job["url"],
                "one_liner": job.get("companyOneLiner"),
                "description": clean(job["description"])[:6000],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            print(f"[{n}] {rec['company']} — {rec['title']}", file=sys.stderr)
    print(f"wrote {n} jobs → {OUT}")


if __name__ == "__main__":
    main()
