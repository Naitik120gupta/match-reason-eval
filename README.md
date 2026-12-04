# Match-Reason Eval for AI job matching

**The question:** when an AI career agent says *"this job fits you because…"*, is the reason true? And does the match respect what the candidate said they won't accept?

This is a small, reproducible harness that measures three things on **39 real, live YC job postings** (fetched 2026-12-03) and 5 synthetic candidate profiles:

1. **Reason groundedness.** An LLM judge breaks each match reason into atomic claims and labels each one *supported*, *unsupported* or *contradicted* against the resume and the JD.
2. **Dealbreaker violations.** Structured dealbreakers (location, minimum experience, role family, visa) are checked **in code** from job metadata, which gives ground truth for free. The same pairs then go to an LLM to see whether it would have caught them.
3. **Duplicate postings.** MinHash + LSH near-duplicate detection, tested on realistic re-posts (retitled, reordered, truncated, reworded). A same-company/title gate stops different roles that share boilerplate from being merged.

The judge is validated two ways before its numbers are trusted:
- **Injected defects:** append one false sentence (fabricated skill, wrong location, inflated years) to real reasons. Ground truth is known, so judge recall is measured, not assumed.
- **Human labels:** `scripts/label.py` → agreement and Cohen's κ in the report.

## Key findings (run on 2026-12-04; full numbers in [`results/report.md`](results/report.md))

Matcher: Qwen3.8-27B. Judge: GPT-OSS-120B. 5 candidates → 11 matches. Two candidates got **zero** matches: nothing in the job pool fit them, and the matcher correctly returned nothing rather than forcing it.

**1. The matcher knowingly breaks dealbreakers to fill five slots.** In 6 of 11 matches (55%), a stated dealbreaker was broken. This was checked in code from job metadata, not by an LLM. The reasons often *admit* it:
> *"It is included as a long-shot option … despite the location and experience mismatches."* (US-only, 3+ yrs role sent to a final-year student who said India-only and max 1 yr)
>
> *"…provided you are open to relocation…"* (sent to a candidate whose dealbreaker is "cannot relocate abroad")
>
> *"…the 2+ years of experience requirement is a hurdle…"* (candidate: max 1 yr)

**2. An LLM catches those violations when asked about one job at a time.** A per-pair dealbreaker check (GPT-OSS-120B, a different model from the matcher) caught 20/20 code-verified violations, with 1/20 false alarms. **The fix is architectural, not a better prompt.** Put hard filters in code, or add a per-pair verify step after listwise ranking. Telling a listwise prompt to "respect dealbreakers" isn't enough.

**3. Reasons invent candidate facts.** Examples: "your skills in React, TypeScript, and **Node.js**" and "your experience with **AI agents**", when neither is on the resume; "your background in **data pipelines**". The judge flagged 9/11 reasons as containing at least one unsupported or contradicted claim. Some of those flags are strict inferences rather than fabrications, so the judge still needs calibrating against human labels (`scripts/label.py`) before the 82% is quoted as a rate.

**4. The judge catches planted lies.** On reasons with one injected false sentence (an invented skill, a wrong city, inflated years), the judge flagged 12/12 checked so far. 21 more are pending on the free-tier daily token limit.

**5. Duplicate detection.** No LLM is involved. Results:

| Setting (J ≥ 0.4) | Precision | Recall |
|---|---|---|
| Body-only MinHash | 0.95 | 0.94 |
| + same-company / similar-title gate | **1.00** | **0.94** |

A real-world catch: LiteLLM's *Forward Deployed Engineer* and *Senior Support Engineer* postings share **~81%** of their text (company boilerplate). Body-only dedup merges them, which would hide a valid job from the feed. The title gate fixes it.

## Run
```bash
cp .env.example .env            # add GROQ_API_KEY (free) or GEMINI_API_KEY
python3 scripts/collect_jobs.py 40   # optional: refresh the job set (polite, 1 req/s, public pages only)
python3 scripts/eval_dedup.py        # dedup benchmark, no LLM
python3 run.py                       # matcher → judge → injected-defect recall → dealbreaker agreement → report
python3 scripts/label.py 20          # optional: hand-label 20 reasons, then re-run run.py (cached = free)
python3 run.py --fake                # offline plumbing test with a stub LLM
```
Every LLM response is cached in `.cache/`, so re-runs are deterministic and cost nothing.
Matcher and judge are different model families by default (Qwen3.8 27B vs GPT-OSS 120B on Groq), to limit self-preference bias.

## Design choices
- **Hard constraints in code, not prompts.** Location, experience and visa are structured fields. An LLM can be asked to respect them, but code *guarantees* it, and this harness measures the gap.
- **Claim-level, not reason-level, judging.** "Is this reason good? 1–5" hides *why*. Claim-level verdicts tell you whether the problem is invented candidate facts or invented job facts, which are different fixes (retrieval vs prompt vs post-hoc filter).
- **Ambiguity is excluded from ground truth.** A bare "Remote" with no country is counted as neither OK nor violated.

## Limitations
- The candidates are synthetic. Real resumes are messier.
- The re-post variants are rule-based. Real re-posts with reworded titles ("SWE" vs "Software Engineer") need a title-normalisation step before the gate.
- YC's `visa` field is sometimes mislabeled by companies, and the code treats it as truth.
- 11 matches is a small sample, and the Groq free tier caps the judge at 200k tokens/day. The point is the harness, not a leaderboard. Add candidates or jobs and re-run.
- The judge leans strict: it counts reasonable inferences (e.g. '5 years backend' → 'senior') as unsupported. Human-label agreement is the check on that.

## Layout
```
data/      jobs.jsonl (real YC postings), candidates.json (synthetic, with structured dealbreakers)
src/       llm.py (cached OpenAI-compatible client), match.py, judge.py, hard_filters.py, perturb.py, dedup.py
scripts/   collect_jobs.py, eval_dedup.py, label.py
run.py     end-to-end eval → results/report.md
```
