"""Narrative tests. No network: every provider call is mocked."""

import json

import pytest

from calibration_framework import narrative as nar
from calibration_framework.narrative import (
    NarrativeResult,
    build_prompt,
    generate_narrative,
)

KEY_VARS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CALIB_LLM_PROVIDER", "CALIB_LLM_MODEL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in KEY_VARS:
        monkeypatch.delenv(v, raising=False)


@pytest.fixture
def summary():
    return {
        "advisor": {
            "recommended": "Platt Scaling",
            "baseline_ece": 0.0992,
            "recommended_ece": 0.0233,
            "recommended_mce": 0.1078,
            "improvement": 0.765,
            "reasoning": ["Uncalibrated ECE 0.0992 is above the 0.02 threshold."],
            "excluded": {"Isotonic Regression": "worst-case error is unsafe: MCE 0.8083"},
            "warnings": [],
        },
        "grades": [
            {"method": "Uncalibrated", "grade": "C", "ece": 0.0992, "mce": 0.25,
             "brier": 0.10, "resolution": 0.13, "flags": []},
            {"method": "Platt Scaling", "grade": "B", "ece": 0.0233, "mce": 0.1078,
             "brier": 0.09, "resolution": 0.13, "flags": []},
        ],
        "caveats": [],
        "recommended_grade": "B",
        "calib_set_size": 1000,
    }


# --------------------------------------------------------------------------- #
# Fallback behaviour -- the path that must always work
# --------------------------------------------------------------------------- #

def test_no_key_returns_deterministic_fallback(summary):
    out = generate_narrative(summary, "demo")
    assert isinstance(out, NarrativeResult)
    assert out.source == "fallback"
    assert not out.is_generated
    assert "Platt Scaling" in out.text
    assert "Isotonic Regression was excluded" in out.text
    assert "No API key configured" in out.error


def test_api_error_falls_back_and_never_raises(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    def boom(*a, **k):
        raise RuntimeError("upstream exploded")

    monkeypatch.setitem(nar._CALLERS, "anthropic", boom)
    out = generate_narrative(summary, "demo")
    assert out.source == "fallback"
    assert "upstream exploded" in out.error
    assert "Platt Scaling" in out.text


def test_empty_response_falls_back(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setitem(nar._CALLERS, "anthropic", lambda *a, **k: "   ")
    out = generate_narrative(summary, "demo")
    assert out.source == "fallback"
    assert "empty response" in out.error


def test_fallback_surfaces_warnings_and_caveats(summary):
    summary["advisor"]["warnings"] = ["worst bucket is off by 0.81"]
    summary["caveats"] = ["only 114 test samples"]
    out = generate_narrative(summary, "demo")
    assert "worst bucket is off by 0.81" in out.text
    assert "only 114 test samples" in out.text


# --------------------------------------------------------------------------- #
# Successful generation
# --------------------------------------------------------------------------- #

def test_successful_generation_is_marked_as_llm(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setitem(nar._CALLERS, "anthropic", lambda *a, **k: "A written summary.")
    out = generate_narrative(summary, "demo")
    assert out.source == "llm"
    assert out.is_generated
    assert out.text == "A written summary."
    assert out.error is None
    assert out.model


def test_model_override_is_respected(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("CALIB_LLM_MODEL", "some-other-model")
    seen = {}

    def capture(api_key, model, prompt, timeout):
        seen["model"] = model
        return "ok"

    monkeypatch.setitem(nar._CALLERS, "anthropic", capture)
    generate_narrative(summary, "demo")
    assert seen["model"] == "some-other-model"


def test_openai_is_used_when_only_its_key_is_set(summary, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setitem(nar._CALLERS, "openai", lambda *a, **k: "from openai")
    out = generate_narrative(summary, "demo")
    assert out.text == "from openai"


def test_explicit_provider_wins(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-a")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-o")
    monkeypatch.setenv("CALIB_LLM_PROVIDER", "openai")
    monkeypatch.setitem(nar._CALLERS, "openai", lambda *a, **k: "openai wins")
    assert generate_narrative(summary, "demo").text == "openai wins"


def test_explicit_provider_without_its_key_falls_back(summary, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-a")
    monkeypatch.setenv("CALIB_LLM_PROVIDER", "openai")
    out = generate_narrative(summary, "demo")
    assert out.source == "fallback"


# --------------------------------------------------------------------------- #
# The prompt -- what actually leaves the machine
# --------------------------------------------------------------------------- #

def test_prompt_contains_the_decision_and_the_numbers(summary):
    p = build_prompt(summary, "creditcard.csv", "fraud")
    assert "Platt Scaling" in p
    assert "0.0233" in p
    assert "creditcard.csv" in p
    assert "fraud operations lead" in p


def test_prompt_payload_is_valid_json(summary):
    p = build_prompt(summary, "demo")
    payload = p.split("Report data:\n", 1)[1]
    parsed = json.loads(payload)
    assert parsed["recommended"] == "Platt Scaling"
    assert len(parsed["methods"]) == 2


def test_unknown_domain_degrades_to_general(summary):
    assert "general business stakeholder" in build_prompt(summary, "d", "nonsense")


def test_system_prompt_forbids_changing_the_recommendation():
    s = nar.SYSTEM_PROMPT.lower()
    assert "already" in s and "rule engine" in s
    assert "must not" in s


def test_no_raw_data_keys_leak_into_the_payload(summary):
    """The dataset itself must never be in the prompt."""
    summary["y_test"] = [0, 1, 0, 1]
    summary["raw_prob_test"] = [0.1, 0.9, 0.2, 0.8]
    p = build_prompt(summary, "demo")
    assert "y_test" not in p
    assert "raw_prob_test" not in p


# --------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------- #

def test_rejects_something_that_is_not_a_summary():
    with pytest.raises(ValueError, match="full_health_summary"):
        generate_narrative({"nope": 1}, "demo")


def test_to_dict_round_trip(summary):
    d = generate_narrative(summary, "demo").to_dict()
    assert set(d) == {"text", "source", "model", "error"}


def test_str_returns_the_text(summary):
    out = generate_narrative(summary, "demo")
    assert str(out) == out.text
