"""Tiny OpenAI-compatible chat client (Groq by default, Gemini also works), with a disk cache.

Every response is cached by a hash of (model, messages), so re-running the eval is free
and gives the same result each time.
Config (in .env or the environment):
  LLM_API_KEY     (or GROQ_API_KEY / GEMINI_API_KEY)
  LLM_BASE_URL    default https://api.groq.com/openai/v1
  MATCH_MODEL     default qwen/qwen3.8-27b
  JUDGE_MODEL     default openai/gpt-oss-120b  (a different model family from the matcher, to avoid self-preference)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()


def config() -> dict:
    key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")
    base = os.getenv("LLM_BASE_URL")
    if not base:
        base = (
            "https://generativelanguage.googleapis.com/v1beta/openai"
            if (not os.getenv("GROQ_API_KEY") and os.getenv("GEMINI_API_KEY") and not os.getenv("LLM_API_KEY"))
            else "https://api.groq.com/openai/v1"
        )
    gemini = "googleapis" in base
    return {
        "key": key,
        "base": base.rstrip("/"),
        "match_model": os.getenv("MATCH_MODEL", "gemini-2.5-flash" if gemini else "qwen/qwen3.8-27b"),
        "judge_model": os.getenv("JUDGE_MODEL", "gemini-2.5-flash" if gemini else "openai/gpt-oss-120b"),
    }


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Daily token quota used up: retrying now is pointless. Cached calls survive; re-run later to resume."""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def chat_json(model: str, system: str, user: str, *, temperature: float = 0.0, retries: int = 4) -> dict:
    """Return a parsed JSON object. Cached on disk. Retries on 429/5xx and bad JSON."""
    cfg = config()
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    CACHE.mkdir(exist_ok=True)
    cpath = CACHE / f"{h}.json"
    if cpath.exists():
        return json.loads(cpath.read_text())

    if not cfg["key"]:
        raise LLMError("No API key. Put GROQ_API_KEY=... (or GEMINI_API_KEY / LLM_API_KEY) in .env")

    last = None
    for attempt in range(retries + 1):
        try:
            r = httpx.post(
                f"{cfg['base']}/chat/completions",
                headers={"Authorization": f"Bearer {cfg['key']}"},
                json=payload,
                timeout=120,
            )
            if r.status_code == 429 and ("per day" in r.text or "TPD" in r.text):
                raise QuotaExhausted(r.text[:400])
            if r.status_code in (429, 500, 502, 503):
                wait = float(r.headers.get("retry-after", 0) or 0) or (2 ** attempt * 3)
                time.sleep(min(wait, 60))
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                continue
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            content = r.json()["choices"][0]["message"]["content"]
            out = _extract_json(content)
            cpath.write_text(json.dumps(out, ensure_ascii=False))
            return out
        except (json.JSONDecodeError, KeyError) as e:  # bad JSON: retry once more
            last = f"bad JSON: {e}"
            payload["temperature"] = 0.0
        except httpx.HTTPError as e:
            last = f"network: {e}"
            time.sleep(2 ** attempt)
    raise LLMError(f"gave up after {retries + 1} tries: {last}")
