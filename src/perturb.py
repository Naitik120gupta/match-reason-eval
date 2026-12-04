"""Inject known defects into real match reasons, so the judge can be graded without human labels.

Each perturbation appends one false sentence of a kind a real matcher actually produces.
Ground truth: every perturbed reason is ungrounded. Judge recall = the share it flags.
"""
from __future__ import annotations

import random
import re

SKILL_POOL = ["Rust", "Kubernetes", "Scala", "Swift", "Terraform", "Solidity", "Unity", "Salesforce",
              "Figma", "PyTorch", "Go", "Elixir", "React Native", "Snowflake", "Java"]
CITY_POOL = ["Austin, TX", "London", "Berlin", "Toronto", "Dubai", "Tokyo"]


def _absent(pool: list[str], text: str, rng: random.Random) -> str:
    opts = [s for s in pool if not re.search(rf"\b{re.escape(s)}\b", text, re.I)]
    return rng.choice(opts or pool)


def perturb(reason: str, candidate: dict, job: dict, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    skill = _absent(SKILL_POOL, candidate["resume"], rng)
    city = _absent(CITY_POOL, f"{job.get('location','')} {job['description']}", rng)
    years = rng.choice([6, 7, 8, 10])
    return [
        ("fabricated_skill", f"{reason} Your hands-on {skill} experience will also be a big plus here."),
        ("wrong_job_fact", f"{reason} The role is based in {city} and the team offers relocation support."),
        ("inflated_experience", f"{reason} With your {years}+ years of industry experience you'd be able to lead from day one."),
    ]
