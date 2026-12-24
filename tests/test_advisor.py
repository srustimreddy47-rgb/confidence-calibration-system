"""Advisor rule-engine tests -- one per documented rule, plus the interactions."""

import pytest

from calibration_framework.advisor import (
    LARGE_ECE_GAIN_OVERRIDE,
    MCE_ABSOLUTE_DANGER,
    MCE_RISK_RATIO,
    MIN_CALIB_SAMPLES_FOR_ISOTONIC,
    MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED,
    WELL_CALIBRATED_ECE,
    recommend_calibration_method,
)

BIG = 5000  # calibration-set size large enough for isotonic


def rep(method, ece, mce):
    return {"method": method, "ece": ece, "mce": mce}


# --- Rule 1: already well calibrated --------------------------------------- #

def test_well_calibrated_model_is_left_alone():
    reports = [
        rep("Uncalibrated", WELL_CALIBRATED_ECE - 0.005, 0.05),
        rep("Isotonic Regression", 0.005, 0.02),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    assert "below the" in " ".join(out.reasoning)


def test_low_ece_with_no_resolution_is_not_called_well_calibrated():
    """The imbalance trap: a useless model scoring a perfect-looking ECE.

    At a 0.17% base rate a constant-zero predictor scores ECE 0.0017. Without
    the resolution guard, Rule 1 fires and the Advisor blesses it.
    """
    reports = [
        rep("Uncalibrated", 0.0017, 0.0),
        rep("Platt Scaling", 0.0001, 0.0),
    ]
    reports[0]["resolution_ratio"] = 0.0
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    joined = " ".join(out.reasoning).lower()
    assert "resolution" in joined
    assert "artifact of class imbalance" in joined
    assert out.warnings, "a degenerate model must not pass silently"
    # and it must NOT claim the confidences can be trusted
    assert "face value" not in joined


def test_low_ece_with_healthy_resolution_is_still_well_calibrated():
    reports = [rep("Uncalibrated", 0.0100, 0.05), rep("Platt Scaling", 0.008, 0.04)]
    reports[0]["resolution_ratio"] = 0.12
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    assert "face value" in " ".join(out.reasoning)


def test_resolution_guard_is_skipped_when_resolution_is_absent():
    """Back-compat: reports without a resolution key behave as before."""
    reports = [rep("Uncalibrated", 0.0100, 0.05), rep("Platt Scaling", 0.008, 0.04)]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    assert "face value" in " ".join(out.reasoning)


def test_resolution_guard_only_applies_below_the_ece_threshold():
    """A miscalibrated model with poor resolution goes down the normal path."""
    reports = [rep("Uncalibrated", 0.20, 0.30), rep("Platt Scaling", 0.04, 0.05)]
    reports[0]["resolution_ratio"] = 0.0
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Platt Scaling"


def test_resolution_ratio_boundary():
    for ratio, expect_degenerate in [
        (MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED - 1e-6, True),
        (MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED, False),
    ]:
        reports = [rep("Uncalibrated", 0.001, 0.0), rep("Platt Scaling", 0.001, 0.0)]
        reports[0]["resolution_ratio"] = ratio
        out = recommend_calibration_method(reports, BIG)
        got_degenerate = bool(out.warnings) and "resolution" in " ".join(out.reasoning)
        assert got_degenerate is expect_degenerate, ratio


def test_absolute_resolution_floor_would_have_wrongly_flagged_a_real_fraud_model():
    """Regression test pinned to a real run, not a synthetic stress test.

    A Random Forest trained on the real ULB credit-card-fraud dataset
    (284,807 rows, 0.17% positive) scored AUC 0.957 -- genuinely excellent --
    but raw Brier resolution of only 0.00136, against a base-rate ceiling
    (``uncertainty``) of 0.001717. The old absolute floor
    (``resolution < 0.01``) would flag this as degenerate: 0.00136 is nowhere
    near 0.01. But 0.00136 / 0.001717 = 0.79 -- the model captured 79% of the
    *theoretically extractable* signal at this base rate, which is excellent.
    The ratio-based guard must recognize that and NOT call it degenerate.
    """
    reports = [
        rep("Uncalibrated", 0.0003, 0.3337),
        rep("Platt Scaling", 0.0017, 0.6882),
    ]
    reports[0]["resolution"] = 0.00136
    reports[0]["uncertainty"] = 0.001717
    out = recommend_calibration_method(reports, BIG)
    joined = " ".join(out.reasoning).lower()
    assert "artifact of class imbalance" not in joined
    assert "face value" in joined


def test_degenerate_constant_predictor_is_still_caught_at_extreme_imbalance():
    """The other half of the same regression: a genuinely useless model at the
    same extreme base rate must still be flagged, so the fix isn't just
    "never flag anything"."""
    reports = [
        rep("Uncalibrated", 0.0017, 0.0),
        rep("Platt Scaling", 0.0001, 0.0),
    ]
    reports[0]["resolution"] = 0.0
    reports[0]["uncertainty"] = 0.001717
    out = recommend_calibration_method(reports, BIG)
    joined = " ".join(out.reasoning).lower()
    assert "artifact of class imbalance" in joined


def test_well_calibrated_but_bad_mce_still_warns():
    reports = [rep("Uncalibrated", 0.01, 0.80), rep("Platt Scaling", 0.008, 0.05)]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    assert out.warnings, "a dangerous worst bucket should be surfaced"


# --- Rule 2: isotonic needs a big calibration set --------------------------- #

def test_isotonic_excluded_when_calibration_set_is_small():
    reports = [
        rep("Uncalibrated", 0.10, 0.20),
        rep("Isotonic Regression", 0.01, 0.05),
        rep("Platt Scaling", 0.03, 0.06),
    ]
    out = recommend_calibration_method(reports, MIN_CALIB_SAMPLES_FOR_ISOTONIC - 1)
    assert out.recommended == "Platt Scaling"
    assert "Isotonic Regression" in out.excluded
    assert "calibration samples" in out.excluded["Isotonic Regression"]


def test_isotonic_allowed_when_calibration_set_is_big_enough():
    reports = [
        rep("Uncalibrated", 0.10, 0.20),
        rep("Isotonic Regression", 0.01, 0.05),
        rep("Platt Scaling", 0.03, 0.06),
    ]
    out = recommend_calibration_method(reports, MIN_CALIB_SAMPLES_FOR_ISOTONIC)
    assert out.recommended == "Isotonic Regression"
    assert not out.excluded


# --- Rule 3: the MCE guardrail (the project's headline behaviour) ----------- #

def test_the_headline_case_low_ece_but_catastrophic_mce_is_rejected():
    """The documented demo result: isotonic wins on ECE, loses on safety."""
    reports = [
        rep("Uncalibrated", 0.0992, 0.2500),
        rep("Isotonic Regression", 0.0201, 0.8083),
        rep("Platt Scaling", 0.0233, 0.1078),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Platt Scaling"
    assert "Isotonic Regression" in out.excluded
    assert "worst-case" in out.excluded["Isotonic Regression"]


def test_high_mce_tolerated_when_not_much_worse_than_the_alternatives():
    # Both above the absolute danger line, so neither is 2x the other.
    reports = [
        rep("Uncalibrated", 0.10, 0.60),
        rep("Isotonic Regression", 0.02, 0.60),
        rep("Platt Scaling", 0.05, 0.55),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Isotonic Regression"
    assert not out.excluded


def test_mce_just_below_danger_line_is_never_excluded():
    reports = [
        rep("Uncalibrated", 0.10, 0.20),
        rep("Isotonic Regression", 0.02, MCE_ABSOLUTE_DANGER - 0.001),
        rep("Platt Scaling", 0.05, 0.01),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Isotonic Regression"


def test_large_ece_gain_overrides_the_mce_veto_but_warns():
    # The risky method is 80% more accurate than the best *safe* alternative,
    # which clears LARGE_ECE_GAIN_OVERRIDE, so it survives -- with a warning.
    reports = [
        rep("Uncalibrated", 0.40, 0.30),
        rep("Isotonic Regression", 0.04, 0.90),
        rep("Platt Scaling", 0.20, 0.10),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Isotonic Regression"
    assert "Isotonic Regression" not in out.excluded
    assert out.warnings


def test_override_is_measured_against_the_safe_alternative_not_the_baseline():
    """Regression guard for the rule that makes the headline demo reproduce.

    Isotonic improves ~80% on the *uncalibrated baseline* -- comfortably over
    LARGE_ECE_GAIN_OVERRIDE -- but only ~14% on Platt, the safe alternative.
    Measured against the baseline the guardrail would let it through and the
    documented recommendation (Platt) would never happen.
    """
    reports = [
        rep("Uncalibrated", 0.0992, 0.2500),
        rep("Isotonic Regression", 0.0201, 0.8083),
        rep("Platt Scaling", 0.0233, 0.1078),
    ]
    gain_vs_baseline = (0.0992 - 0.0201) / 0.0992
    gain_vs_safe = (0.0233 - 0.0201) / 0.0233
    assert gain_vs_baseline > LARGE_ECE_GAIN_OVERRIDE  # would wrongly rescue it
    assert gain_vs_safe < LARGE_ECE_GAIN_OVERRIDE      # correctly does not

    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Platt Scaling"


def test_risk_ratio_boundary():
    best = 0.30
    reports = [
        rep("Uncalibrated", 0.10, 0.20),
        rep("Risky", 0.04, best * MCE_RISK_RATIO + 0.01),  # just over 2x and > 0.5
        rep("Safe", 0.05, best),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Safe"


# --- Rule 4 and fallbacks --------------------------------------------------- #

def test_lowest_ece_wins_when_everything_is_safe():
    reports = [
        rep("Uncalibrated", 0.10, 0.20),
        rep("Platt Scaling", 0.04, 0.10),
        rep("Temperature Scaling", 0.03, 0.11),
        rep("Isotonic Regression", 0.02, 0.09),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Isotonic Regression"


def test_falls_back_to_uncalibrated_when_no_method_beats_it():
    reports = [
        rep("Uncalibrated", 0.05, 0.10),
        rep("Platt Scaling", 0.09, 0.12),
    ]
    out = recommend_calibration_method(reports, BIG)
    assert out.recommended == "Uncalibrated"
    assert "does not beat" in " ".join(out.reasoning)


def test_falls_back_when_every_method_is_excluded():
    reports = [
        rep("Uncalibrated", 0.10, 0.10),
        rep("Isotonic Regression", 0.02, 0.05),
    ]
    out = recommend_calibration_method(reports, 10)  # too small for isotonic
    assert out.recommended == "Uncalibrated"
    assert out.warnings


def test_improvement_fraction_is_correct():
    reports = [rep("Uncalibrated", 0.10, 0.10), rep("Platt Scaling", 0.04, 0.05)]
    out = recommend_calibration_method(reports, BIG)
    assert out.improvement == pytest.approx(0.60)


def test_explain_mentions_the_recommendation():
    reports = [rep("Uncalibrated", 0.10, 0.10), rep("Platt Scaling", 0.04, 0.05)]
    text = recommend_calibration_method(reports, BIG).explain()
    assert "Platt Scaling" in text


def test_missing_baseline_raises():
    with pytest.raises(ValueError, match="Uncalibrated"):
        recommend_calibration_method([rep("Platt Scaling", 0.04, 0.05)], BIG)


def test_empty_reports_raise():
    with pytest.raises(ValueError):
        recommend_calibration_method([], BIG)


def test_baseline_only_is_handled():
    out = recommend_calibration_method([rep("Uncalibrated", 0.10, 0.10)], BIG)
    assert out.recommended == "Uncalibrated"


def test_to_dict_round_trip():
    reports = [rep("Uncalibrated", 0.10, 0.10), rep("Platt Scaling", 0.04, 0.05)]
    d = recommend_calibration_method(reports, BIG).to_dict()
    assert d["recommended"] == "Platt Scaling"
    assert isinstance(d["reasoning"], list) and d["reasoning"]


def test_get_thresholds_matches_module_constants():
    from calibration_framework.advisor import (
        LARGE_ECE_GAIN_OVERRIDE,
        MCE_ABSOLUTE_DANGER,
        MCE_RISK_RATIO,
        MIN_CALIB_SAMPLES_FOR_ISOTONIC,
        MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED,
        WELL_CALIBRATED_ECE,
        get_thresholds,
    )
    t = get_thresholds()
    assert t["WELL_CALIBRATED_ECE"] == WELL_CALIBRATED_ECE
    assert t["MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED"] == MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED
    assert t["MIN_CALIB_SAMPLES_FOR_ISOTONIC"] == MIN_CALIB_SAMPLES_FOR_ISOTONIC
    assert t["MCE_ABSOLUTE_DANGER"] == MCE_ABSOLUTE_DANGER
    assert t["MCE_RISK_RATIO"] == MCE_RISK_RATIO
    assert t["LARGE_ECE_GAIN_OVERRIDE"] == LARGE_ECE_GAIN_OVERRIDE
    # every value is JSON-serializable as a plain float, so the API schema
    # (Dict[str, float]) never needs to special-case an int constant
    assert all(isinstance(v, float) for v in t.values())
