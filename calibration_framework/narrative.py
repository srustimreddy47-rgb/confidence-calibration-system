"""Plain-English narrative generation over the Advisor's output.

The division of labour here is the whole point, and it is deliberate:

    the rule engine DECIDES        (advisor.py -- deterministic, unit-tested)
    the language model EXPLAINS    (this file -- prose only, never a decision)

The model is handed the *result* of the decision as structured JSON and asked to
narrate it. It cannot change the recommendation, re-rank the methods, or
introduce a number that is not in the payload. If no API key is configured, or
the call fails for any reason, the deterministic explanation from
``AdvisorResult.explain()`` is returned instead -- so a fresh clone of this repo
works with no credentials at all.

The raw dataset never leaves the machine. Only computed metrics are sent.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "NarrativeResult",
    "generate_narrative",
    "build_prompt",
    "SYSTEM_PROMPT",
    "DOMAINS",
]

try:  # optional -- the package works without it
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a convenience, not a requirement
    pass


DOMAINS = {
    "general": "a general business stakeholder",
    "fraud": "a fraud operations lead who sizes an analyst review queue",
    "medical": "a clinician deciding which cases need a specialist review",
    "lending": "a credit risk officer setting an approval cut-off",
    "moderation": "a trust and safety lead routing content for human review",
}

SYSTEM_PROMPT = """\
You are writing the executive summary of a machine learning model calibration report.

A deterministic rule engine has ALREADY chosen the calibration method. Your job is \
only to explain its decision in plain English to a stakeholder who will never open a \
reliability diagram. You must not second-guess, contradict, or re-rank the methods, \
and you must not recommend anything the rule engine did not recommend.

Hard constraints:
- Every number you cite must appear in the supplied JSON. Never estimate or invent one.
- Never suggest a different method than the one in "recommended".
- If the recommendation is to leave the model uncalibrated, say so plainly and explain why.
- If a warning is present, it is the most important thing on the page. Lead with it.

Style: 2-3 short paragraphs of flowing prose. No bullet lists, no headers, no \
preamble, no hedging. Write for someone intelligent who does not know this vocabulary.\
"""

_USER_TEMPLATE = """\
Audience: {audience}
Dataset: {dataset}

Write the summary in three beats:
1. What the model's confidence numbers were doing wrong, in terms this audience cares about.
2. What the recommended action changes, with the concrete before/after figures.
3. If a method was excluded or a warning was raised, why that trade-off was made and what it would have cost.

Report data:
{payload}
"""


@dataclass
class NarrativeResult:
    """The narrative plus where it came from -- provenance is not optional."""

    text: str
    source: str          # "llm" or "fallback"
    model: Optional[str] = None
    error: Optional[str] = None

    @property
    def is_generated(self) -> bool:
        return self.source == "llm"

    def __str__(self) -> str:
        return self.text

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "model": self.model,
            "error": self.error,
        }


# --------------------------------------------------------------------------- #
# Payload construction
# --------------------------------------------------------------------------- #

def _slim(summary: dict) -> dict:
    """Only what the model needs. No raw data, no per-row anything."""
    advisor = summary.get("advisor", {}) or {}
    grades = summary.get("grades", []) or []
    return {
        "recommended": advisor.get("recommended"),
        "baseline_ece": advisor.get("baseline_ece"),
        "recommended_ece": advisor.get("recommended_ece"),
        "recommended_mce": advisor.get("recommended_mce"),
        "improvement_fraction": advisor.get("improvement"),
        "reasoning": advisor.get("reasoning", []),
        "excluded": advisor.get("excluded", {}),
        "warnings": advisor.get("warnings", []),
        "caveats": summary.get("caveats", []),
        "recommended_grade": summary.get("recommended_grade"),
        "methods": [
            {
                "method": g.get("method"),
                "grade": g.get("grade"),
                "ece": g.get("ece"),
                "mce": g.get("mce"),
                "brier": g.get("brier"),
                "resolution": g.get("resolution"),
                "flags": g.get("flags", []),
            }
            for g in grades
        ],
    }


def build_prompt(summary: dict, dataset_name: str, domain: str = "general") -> str:
    """The user-turn text. Exposed so tests and the UI can show exactly what is sent."""
    audience = DOMAINS.get(domain, DOMAINS["general"])
    return _USER_TEMPLATE.format(
        audience=audience,
        dataset=dataset_name,
        payload=json.dumps(_slim(summary), indent=2, default=float),
    )


def _fallback_text(summary: dict) -> str:
    """Deterministic prose assembled from the Advisor's own reasoning."""
    advisor = summary.get("advisor", {}) or {}
    lines = [f"Recommendation: {advisor.get('recommended', 'Uncalibrated')}.", ""]
    lines += [r for r in advisor.get("reasoning", [])]
    excluded = advisor.get("excluded", {}) or {}
    if excluded:
        lines.append("")
        for name, why in excluded.items():
            lines.append(f"{name} was excluded: {why}")
    warnings = advisor.get("warnings", []) or []
    if warnings:
        lines.append("")
        lines += [f"Warning: {w}" for w in warnings]
    for c in summary.get("caveats", []) or []:
        lines.append("")
        lines.append(f"Note: {c}")
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #

#: Small, cheap models -- this task is a few thousand tokens per run, so the
#: cheapest tier is the right one. Model names move; override with
#: ``CALIB_LLM_MODEL`` rather than editing this, and check the provider's
#: current model list if a call 404s.
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
}


def _resolve_provider():
    """(provider, api_key, model) or (None, None, None) when unconfigured."""
    explicit = (os.environ.get("CALIB_LLM_PROVIDER") or "").strip().lower()
    model = (os.environ.get("CALIB_LLM_MODEL") or "").strip() or None

    order = [explicit] if explicit else ["anthropic", "openai"]
    for provider in order:
        if provider == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY")
            if key:
                return "anthropic", key, model or DEFAULT_MODELS["anthropic"]
        elif provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if key:
                return "openai", key, model or DEFAULT_MODELS["openai"]
    return None, None, None


def _call_anthropic(api_key, model, prompt, timeout):
    import httpx

    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 900,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    r.raise_for_status()
    blocks = r.json().get("content", [])
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()


def _call_openai(api_key, model, prompt, timeout):
    import httpx

    r = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 900,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


_CALLERS = {"anthropic": _call_anthropic, "openai": _call_openai}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def generate_narrative(
    summary: dict,
    dataset_name: str = "the dataset",
    domain: str = "general",
    *,
    timeout: float = 40.0,
) -> NarrativeResult:
    """Write a stakeholder summary of a calibration run.

    Always returns a usable ``NarrativeResult``. When no provider is configured,
    or the call fails, ``source`` is ``"fallback"`` and the deterministic
    explanation is returned -- this function never raises for a network reason.
    """
    if not isinstance(summary, dict) or "advisor" not in summary:
        raise ValueError(
            "summary must be the dict returned by full_health_summary() -- "
            "it needs an 'advisor' key."
        )

    fallback = _fallback_text(summary)
    provider, api_key, model = _resolve_provider()
    if provider is None:
        return NarrativeResult(
            text=fallback,
            source="fallback",
            error="No API key configured (set ANTHROPIC_API_KEY or OPENAI_API_KEY).",
        )

    prompt = build_prompt(summary, dataset_name, domain)
    try:
        text = (_CALLERS[provider](api_key, model, prompt, timeout) or "").strip()
        if not text:
            raise RuntimeError("The provider returned an empty response.")
        return NarrativeResult(text=text, source="llm", model=model)
    except Exception as exc:  # noqa: BLE001 - any failure falls back, by design
        return NarrativeResult(
            text=fallback,
            source="fallback",
            model=model,
            error=f"{type(exc).__name__}: {exc}",
        )
