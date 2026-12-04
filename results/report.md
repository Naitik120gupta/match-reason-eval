# Match-Reason Eval: results

Matcher: `qwen/qwen3.8-27b` · Judge: `openai/gpt-oss-120b` · Jobs: 39 real, live YC postings (fetched 2026-12-03) · Candidates: 5 synthetic profiles

> **Partial run:** 12/33 injected cases judged before the daily API quota ran out; re-run later to finish (cached calls are reused).

## Headline numbers

| Metric | Value |
|---|---|
| Match reasons containing ≥1 unsupported/contradicted claim | **9/11 (82%)** |
| Matches that break a *structured* dealbreaker (location / experience / role / visa), checked in code | **6/11 (55%)** |
| Judge recall on injected false claims | **12/12 (100%)** |
| LLM dealbreaker check vs code ground truth: caught violations | 20/20 (100%) |
| LLM dealbreaker check: false alarms on OK pairs | 1/20 (5%) |
| LLM answered 'unclear' | 0/40 |
| Duplicate-posting detection (MinHash, J≥0.4), body only | precision 0.949, recall 0.94 |
| … plus same-company/similar-title gate | precision **1.0**, recall **0.94** |

## Where reasons go wrong

| Claim about | supported | unsupported | contradicted |
|---|---|---|---|
| candidate | 25 | 5 | 1 |
| job | 34 | 0 | 0 |
| fit | 13 | 6 | 0 |

### Examples of ungrounded claims (judge output; verify by hand before quoting)

- **c1-priya → traceroot, Software Engineering Intern**: “Candidate has Node.js skill” → *unsupported*
- **c1-priya → traceroot, Software Engineering Intern**: “Candidate has experience with AI agents” → *unsupported*
- **c1-priya → Cozmo AI, Applied ML Engineer**: “The candidate has background in data pipelines” → *unsupported*
- **c1-priya → Cozmo AI, Applied ML Engineer**: “The candidate's background is highly relevant to the job's need for building ingestion systems” → *unsupported*
- **c1-priya → Maintouch, Full-Stack Engineer (Remote)**: “The role allows you to apply from India” → *unsupported*
- **c1-priya → Strac, Senior Software Engineer**: “You have strong technical alignment with their AI-native development tools.” → *unsupported*
- **c2-arjun → Spenmo, Senior Software Engineer**: “The candidate has skills in Prometheus/Grafana (observability tools) matching the Jaeger requirement” → *unsupported*
- **c2-arjun → SigNoz, Exceptional Engineer**: “Candidate has experience in high-growth environments” → *unsupported*
- **c2-arjun → Flair Labs, Founding Infrastructure Engineer - Flair Labs**: “You are open to relocation or remote arrangements” → *contradicted*
- **c2-arjun → Agave, Senior Software Engineer**: “your 5 years of senior backend work” → *unsupported*

### Matches that broke a structured dealbreaker

- **c1-priya → Cityfurnish, Full Stack Engineer** (Gurugram, HR, IN / Gurugram, Haryana, IN, min exp 3+ years): Cannot apply to roles requiring more than 1 year of experience.
- **c1-priya → Maintouch, Full-Stack Engineer (Remote)** (Remote, min exp 2+ years): Cannot apply to roles requiring more than 1 year of experience.
- **c1-priya → Strac, Senior Software Engineer** (Redmond, WA, US / Seattle, WA, US / Bellevue, WA, US, min exp 3+ years): Must be in India or remote-from-India.; Cannot apply to roles requiring more than 1 year of experience.
- **c2-arjun → SigNoz, Exceptional Engineer** (Remote (US), min exp Any (new grads ok)): Must be Bengaluru or remote-from-India; cannot relocate abroad or work US-only remote.
- **c2-arjun → Flair Labs, Founding Infrastructure Engineer - Flair Labs** (San Francisco, CA, US / Remote (US), min exp 3+ years): Must be Bengaluru or remote-from-India; cannot relocate abroad or work US-only remote.
- **c2-arjun → Agave, Senior Software Engineer** (San Francisco, CA, US / Remote (US), min exp 6+ years): Must be Bengaluru or remote-from-India; cannot relocate abroad or work US-only remote.

## Judge recall by injected defect

| Defect | Flagged |
|---|---|
| fabricated_skill | 4/4 (100%) |
| inflated_experience | 4/4 (100%) |
| wrong_job_fact | 4/4 (100%) |

## LLM dealbreaker misses (code says violated, LLM says otherwise)


## Judge vs human labels

Not labelled yet: run `python scripts/label.py`.

