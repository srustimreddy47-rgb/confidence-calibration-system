"""Conformal prediction tests.

The central property under test is the finite-sample coverage guarantee:
fit on a calibration set, evaluate on a *disjoint* test set, and the observed
coverage should land at or above 1 - alpha (up to sampling noise -- these are
probabilistic guarantees, so tests use a tolerance and a fixed seed rather
than asserting an exact number).
"""

import numpy as np
import pytest

from calibration_framework.conformal import (
    MIN_MONDRIAN_CLASS_SAMPLES,
    conformal_summary,
    evaluate_prediction_sets,
    fit_conformal,
    nonconformity_scores,
    predict_sets,
)


def make_probs_and_labels(n, base_rate, separation=2.5, seed=0):
    """A synthetic, reasonably well-behaved probabilistic classifier: labels
    correlate with the score, but the score itself is imperfect, so both
    singleton and ambiguous prediction sets should occur."""
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < base_rate).astype(int)
    logit = separation * (y - 0.5) + rng.normal(0, 1.0, n)
    probs = 1.0 / (1.0 + np.exp(-logit))
    return probs, y


# --------------------------------------------------------------------------- #
# Nonconformity scores
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("method", ["lac", "aps"])
def test_scores_are_in_unit_interval(method):
    probs, _ = make_probs_and_labels(500, 0.3)
    scores = nonconformity_scores(probs, method=method)
    assert scores.shape == (500, 2)
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_lac_score_is_one_minus_probability():
    probs = np.array([0.9, 0.1, 0.5])
    scores = nonconformity_scores(probs, method="lac")
    # column 0 = score if true class were 0 = 1 - p(0) = p(1) = probs
    assert scores[:, 0] == pytest.approx(probs)
    # column 1 = score if true class were 1 = 1 - p(1) = 1 - probs
    assert scores[:, 1] == pytest.approx(1 - probs)


def test_aps_gives_the_non_top_class_the_worst_score():
    probs = np.array([0.9, 0.2])
    scores = nonconformity_scores(probs, method="aps")
    # point 0: top class is 1 (p=0.9) -> score[1]=0.9, score[0]=1.0 (not top)
    assert scores[0, 1] == pytest.approx(0.9)
    assert scores[0, 0] == pytest.approx(1.0)
    # point 1: top class is 0 (p=0.8) -> score[0]=0.8, score[1]=1.0
    assert scores[1, 0] == pytest.approx(0.8)
    assert scores[1, 1] == pytest.approx(1.0)


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="Unknown conformal method"):
        nonconformity_scores(np.array([0.5]), method="bogus")


def test_out_of_range_probabilities_rejected():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        nonconformity_scores(np.array([1.5]), method="lac")


# --------------------------------------------------------------------------- #
# The coverage guarantee -- the property that actually matters
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("method", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_marginal_coverage_holds_on_held_out_data(method, alpha):
    probs_calib, y_calib = make_probs_and_labels(4000, 0.4, seed=1)
    probs_test, y_test = make_probs_and_labels(4000, 0.4, seed=2)  # disjoint sample
    summary = conformal_summary(probs_calib, y_calib, probs_test, y_test, alpha=alpha, method=method)
    coverage = summary["evaluation"]["coverage"]
    target = 1 - alpha
    # Finite-sample guarantee is marginal + probabilistic, not exact -- allow
    # a few points of slack either side of the target.
    assert coverage >= target - 0.03, (method, alpha, coverage)


def test_smaller_alpha_never_gives_smaller_sets():
    """Tighter coverage requirement (smaller alpha) can only ask for
    equal-or-larger prediction sets, never smaller ones."""
    probs_calib, y_calib = make_probs_and_labels(3000, 0.3, seed=3)
    probs_test, y_test = make_probs_and_labels(1000, 0.3, seed=4)
    sizes = {}
    for alpha in (0.30, 0.10, 0.01):
        summary = conformal_summary(probs_calib, y_calib, probs_test, y_test, alpha=alpha)
        sizes[alpha] = summary["evaluation"]["avg_set_size"]
    assert sizes[0.30] <= sizes[0.10] <= sizes[0.01] + 1e-9


def test_perfect_model_gives_tight_singleton_sets():
    """A model that's always exactly right should need only singleton sets
    to hit high coverage -- conformal prediction shouldn't inflate sets when
    the underlying probabilities are already excellent."""
    rng = np.random.default_rng(5)
    n = 2000
    y = rng.integers(0, 2, n)
    probs = np.where(y == 1, 0.98, 0.02)  # confident and correct
    summary = conformal_summary(probs[: n // 2], y[: n // 2], probs[n // 2:], y[n // 2:], alpha=0.10)
    assert summary["evaluation"]["singleton_rate"] > 0.95
    assert summary["evaluation"]["avg_set_size"] < 1.1


# --------------------------------------------------------------------------- #
# Marginal vs. Mondrian -- the imbalance story
# --------------------------------------------------------------------------- #

def test_marginal_calibration_undercovers_the_minority_class_under_imbalance():
    """The headline finding this feature exists to demonstrate: at fraud-like
    imbalance, a model that's actually *worse* at the minority class still
    gets a single marginal threshold dominated by the majority class, so
    minority-class coverage can fall well short of the 1 - alpha target even
    though overall marginal coverage looks fine."""
    rng = np.random.default_rng(6)
    n = 20000
    base_rate = 0.02
    y = (rng.uniform(size=n) < base_rate).astype(int)
    # Majority class: confident and accurate. Minority class: much noisier
    # probabilities, so the model is relatively unsure about exactly the
    # class that's underrepresented in calibration.
    probs = np.where(
        y == 1,
        np.clip(rng.normal(0.6, 0.25, n), 0.01, 0.99),
        np.clip(rng.normal(0.05, 0.05, n), 0.01, 0.99),
    )
    half = n // 2
    marginal = conformal_summary(probs[:half], y[:half], probs[half:], y[half:], alpha=0.10, mondrian=False)
    mondrian = conformal_summary(probs[:half], y[:half], probs[half:], y[half:], alpha=0.10, mondrian=True)

    marg_minority_cov = marginal["evaluation"]["coverage_by_class"][1]
    mond_minority_cov = mondrian["evaluation"]["coverage_by_class"][1]

    # Marginal calibration should undercover the minority class relative to
    # the 90% target; Mondrian calibration, calibrated on that class alone,
    # should recover it.
    assert marg_minority_cov < 0.90
    assert mond_minority_cov >= marg_minority_cov


def test_mondrian_equalizes_per_class_coverage_better_than_marginal():
    probs_calib, y_calib = make_probs_and_labels(6000, 0.5, separation=1.0, seed=7)
    probs_test, y_test = make_probs_and_labels(3000, 0.5, separation=1.0, seed=8)
    marginal = fit_conformal(probs_calib, y_calib, alpha=0.10, mondrian=False)
    mondrian = fit_conformal(probs_calib, y_calib, alpha=0.10, mondrian=True)
    m_sets = predict_sets(marginal, probs_test)
    d_sets = predict_sets(mondrian, probs_test)
    m_eval = evaluate_prediction_sets(m_sets, y_test)
    d_eval = evaluate_prediction_sets(d_sets, y_test)
    m_gap = abs(m_eval["coverage_by_class"][0] - m_eval["coverage_by_class"][1])
    d_gap = abs(d_eval["coverage_by_class"][0] - d_eval["coverage_by_class"][1])
    assert d_gap <= m_gap + 0.05


def test_mondrian_warns_when_a_class_has_too_few_calibration_points():
    rng = np.random.default_rng(9)
    n = 2000
    y = (rng.uniform(size=n) < 0.001).astype(int)  # ~2 positives expected
    probs = rng.uniform(size=n)
    result = fit_conformal(probs, y, alpha=0.10, mondrian=True)
    if result.n_calib_by_class.get(1, 0) < MIN_MONDRIAN_CLASS_SAMPLES:
        assert result.warnings
        assert any("class 1" in w for w in result.warnings)


def test_marginal_mode_never_warns_about_class_sample_size():
    probs, y = make_probs_and_labels(500, 0.01, seed=10)
    result = fit_conformal(probs, y, alpha=0.10, mondrian=False)
    assert result.warnings == []


# --------------------------------------------------------------------------- #
# Prediction set mechanics
# --------------------------------------------------------------------------- #

def test_predict_sets_shape_and_dtype():
    probs_calib, y_calib = make_probs_and_labels(1000, 0.3, seed=11)
    probs_test, _ = make_probs_and_labels(200, 0.3, seed=12)
    result = fit_conformal(probs_calib, y_calib, alpha=0.10)
    sets = predict_sets(result, probs_test)
    assert sets.shape == (200, 2)
    assert sets.dtype == bool


def test_evaluate_prediction_sets_rejects_shape_mismatch():
    sets = np.ones((5, 2), dtype=bool)
    with pytest.raises(ValueError):
        evaluate_prediction_sets(sets, np.zeros(4))


def test_evaluate_prediction_sets_set_size_accounting():
    sets = np.array([[True, False], [True, True], [False, False]])
    y = np.array([0, 1, 0])
    out = evaluate_prediction_sets(sets, y)
    assert out["singleton_rate"] == pytest.approx(1 / 3)
    assert out["both_rate"] == pytest.approx(1 / 3)
    assert out["empty_rate"] == pytest.approx(1 / 3)
    assert out["avg_set_size"] == pytest.approx((1 + 2 + 0) / 3)
    # true label included: point0 (0 in {0}) yes, point1 (1 in {0,1}) yes, point2 (0 in {}) no
    assert out["coverage"] == pytest.approx(2 / 3)


def test_infinite_threshold_when_calibration_set_too_small_for_alpha():
    """With very few calibration points relative to alpha, the corrected
    quantile level can exceed 1 -- meaning there's not enough data to
    support any finite threshold. The safe fallback is to include every
    class (qhat = inf), never to silently under-cover."""
    probs = np.array([0.9, 0.1, 0.5])
    y = np.array([1, 0, 1])
    result = fit_conformal(probs, y, alpha=0.01)  # 99% target on 3 points
    assert result.qhat == float("inf")
    sets = predict_sets(result, np.array([0.5]))
    assert sets.all()  # both classes included -- trivially valid


def test_to_dict_round_trip_marginal():
    probs, y = make_probs_and_labels(500, 0.3, seed=13)
    result = fit_conformal(probs, y, alpha=0.10, method="aps", mondrian=False)
    d = result.to_dict()
    assert d["method"] == "aps"
    assert d["mondrian"] is False
    assert d["target_coverage"] == pytest.approx(0.90)
    assert isinstance(d["qhat"], float)


def test_to_dict_round_trip_mondrian():
    probs, y = make_probs_and_labels(2000, 0.3, seed=14)
    result = fit_conformal(probs, y, alpha=0.10, mondrian=True)
    d = result.to_dict()
    assert d["mondrian"] is True
    assert set(d["qhat_by_class"].keys()) == {0, 1}
    assert set(d["n_calib_by_class"].keys()) == {0, 1}


def test_labels_must_be_binary():
    with pytest.raises(ValueError, match="0/1"):
        fit_conformal(np.array([0.5, 0.5, 0.5]), np.array([0, 1, 2]))


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="Expected"):
        fit_conformal(np.array([0.5, 0.5]), np.array([0, 1, 1]))
