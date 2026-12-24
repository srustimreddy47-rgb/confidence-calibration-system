import pytest

from calibration_framework.health_report import (
    LOW_RESOLUTION_RATIO,
    MCE_FLAG,
    full_health_summary,
    grade_for_ece,
    health_check,
    render_full_summary,
)


def rep(method="Uncalibrated", ece=0.05, mce=0.10, brier=0.15, **extra):
    return {"method": method, "ece": ece, "mce": mce, "brier": brier, **extra}


@pytest.mark.parametrize("ece,expected", [
    (0.000, "A"), (0.019, "A"),
    (0.020, "B"), (0.049, "B"),
    (0.050, "C"), (0.099, "C"),
    (0.100, "D"), (0.199, "D"),
    (0.200, "F"), (0.900, "F"),
])
def test_grade_boundaries(ece, expected):
    assert grade_for_ece(ece)[0] == expected


def test_health_check_returns_the_grade_and_numbers():
    hr = health_check(rep(ece=0.01, mce=0.05, brier=0.09))
    assert hr.grade == "A"
    assert hr.ece == 0.01 and hr.mce == 0.05 and hr.brier == 0.09
    assert not hr.flags


def test_high_mce_flagged_even_with_a_good_grade():
    hr = health_check(rep(ece=0.005, mce=MCE_FLAG + 0.01))
    assert hr.grade == "A"
    assert any("worst-bucket" in f.lower() or "worst" in f.lower() for f in hr.flags)


def test_low_resolution_flagged():
    hr = health_check(rep(ece=0.01, resolution_ratio=LOW_RESOLUTION_RATIO / 2))
    assert any("resolution" in f.lower() for f in hr.flags)


def test_healthy_resolution_not_flagged():
    hr = health_check(rep(ece=0.01, mce=0.05, resolution_ratio=0.79))
    assert not any("resolution" in f.lower() for f in hr.flags)


def test_low_raw_resolution_at_extreme_base_rate_is_not_flagged():
    """The bug this guarded against: raw resolution 0.00136 is far below the
    old absolute 0.01 floor, but at this base rate (uncertainty 0.001717) it's
    79% of the extractable ceiling -- genuinely healthy. Pinned to the real
    Random Forest / ULB fraud numbers (AUC 0.957)."""
    hr = health_check(rep(ece=0.0003, mce=0.33, resolution=0.00136, uncertainty=0.001717))
    assert not any("resolution" in f.lower() for f in hr.flags)


def test_zero_resolution_at_extreme_base_rate_is_still_flagged():
    hr = health_check(rep(ece=0.0017, mce=0.0, resolution=0.0, uncertainty=0.001717))
    assert any("resolution" in f.lower() for f in hr.flags)


def test_overconfidence_flagged_when_dominant():
    hr = health_check(rep(ece=0.10, mce=0.15, overconfidence_ratio=0.95))
    assert any("overconfid" in f.lower() for f in hr.flags)


def test_overconfidence_not_flagged_on_a_well_calibrated_model():
    hr = health_check(rep(ece=0.005, mce=0.05, overconfidence_ratio=0.95))
    assert not any("overconfid" in f.lower() for f in hr.flags)


def test_render_contains_the_grade():
    text = health_check(rep(ece=0.30, mce=0.5)).render()
    assert "Grade: F" in text


def test_full_summary_grades_every_method_and_runs_the_advisor():
    reports = [
        rep("Uncalibrated", ece=0.10, mce=0.20),
        rep("Platt Scaling", ece=0.03, mce=0.08),
        rep("Isotonic Regression", ece=0.02, mce=0.90),
    ]
    s = full_health_summary(reports, calib_set_size=5000)
    assert len(s["grades"]) == 3
    assert s["advisor"]["recommended"] == "Platt Scaling"
    assert s["recommended_grade"] == "B"
    assert s["calib_set_size"] == 5000


def test_render_full_summary_is_a_readable_table():
    reports = [rep("Uncalibrated", ece=0.10, mce=0.20), rep("Platt Scaling", ece=0.03, mce=0.08)]
    text = render_full_summary(full_health_summary(reports, 5000))
    assert "ADVISOR RECOMMENDS" in text
    assert "Platt Scaling" in text
    assert "Uncalibrated" in text


def test_small_test_set_triggers_an_mce_caveat():
    reports = [rep("Uncalibrated", ece=0.05, mce=0.85)]
    s = full_health_summary(reports, 500, n_test=114, n_bins=10)
    assert s["caveats"]
    assert "sampling noise" in s["caveats"][0]


def test_large_test_set_has_no_caveat():
    reports = [rep("Uncalibrated", ece=0.05, mce=0.85)]
    s = full_health_summary(reports, 5000, n_test=5000, n_bins=10)
    assert not s["caveats"]


def test_caveat_is_absent_when_test_size_is_not_supplied():
    s = full_health_summary([rep("Uncalibrated", ece=0.05, mce=0.85)], 500)
    assert s["caveats"] == []


def test_more_bins_need_more_samples():
    from calibration_framework.health_report import mce_is_reliable

    assert mce_is_reliable(400, n_bins=10)
    assert not mce_is_reliable(400, n_bins=30)


def test_caveat_appears_in_the_rendered_summary():
    s = full_health_summary([rep("Uncalibrated", ece=0.05, mce=0.85)], 500, n_test=100)
    assert "NOTE:" in render_full_summary(s)


def test_to_dict_is_json_friendly():
    d = health_check(rep()).to_dict()
    assert set(["method", "grade", "ece", "mce", "brier", "summary", "flags"]).issubset(d)


def test_get_thresholds_matches_module_constants():
    from calibration_framework.health_report import (
        LOW_RESOLUTION_RATIO,
        OVERCONFIDENCE_FLAG,
        get_thresholds,
    )
    t = get_thresholds()
    assert t["MCE_FLAG"] == MCE_FLAG
    assert t["LOW_RESOLUTION_RATIO"] == LOW_RESOLUTION_RATIO
    assert t["OVERCONFIDENCE_FLAG"] == OVERCONFIDENCE_FLAG
    assert all(isinstance(v, float) for v in t.values())
