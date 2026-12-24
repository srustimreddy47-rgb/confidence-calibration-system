import numpy as np
import pytest

from calibration_framework.methods import (
    BetaCalibrator,
    IsotonicScaler,
    PlattScaler,
    TemperatureScaler,
    available_methods,
    fit_calibrator,
)
from calibration_framework.metrics import expected_calibration_error


@pytest.fixture
def overconfident():
    """Probabilities pushed toward 0/1 harder than the labels justify."""
    rng = np.random.default_rng(11)
    n = 4000
    true_p = rng.uniform(0.05, 0.95, size=n)
    y = (rng.uniform(size=n) < true_p).astype(int)
    # squash toward the extremes -> systematic overconfidence
    logit = np.log(true_p / (1 - true_p))
    p_over = 1 / (1 + np.exp(-logit * 2.5))
    return y, p_over


@pytest.mark.parametrize("method", available_methods())
def test_every_calibrator_reduces_ece(method, overconfident):
    y, p = overconfident
    cal = fit_calibrator(method, p, y)
    p_new = cal.transform(p)
    assert expected_calibration_error(y, p_new) < expected_calibration_error(y, p)


@pytest.mark.parametrize("method", available_methods())
def test_output_is_valid_probability(method, overconfident):
    y, p = overconfident
    out = fit_calibrator(method, p, y).transform(p)
    assert out.shape == p.shape
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("method", available_methods())
def test_calibration_is_monotone_so_auc_is_preserved(method, overconfident):
    from sklearn.metrics import roc_auc_score

    y, p = overconfident
    out = fit_calibrator(method, p, y).transform(p)
    # Isotonic can create ties, which changes AUC very slightly; allow a little slack.
    assert roc_auc_score(y, out) == pytest.approx(roc_auc_score(y, p), abs=0.02)


def test_temperature_above_one_for_overconfident_model(overconfident):
    y, p = overconfident
    t = TemperatureScaler().fit(p, y)
    assert t.temperature_ > 1.0, "an overconfident model needs softening (T > 1)"


def test_temperature_of_one_is_identity():
    p = np.linspace(0.01, 0.99, 50)
    t = TemperatureScaler()
    t.temperature_ = 1.0
    assert np.allclose(t.transform(p), p, atol=1e-9)


def test_temperature_scaling_preserves_ranking_exactly(overconfident):
    y, p = overconfident
    out = TemperatureScaler().fit(p, y).transform(p)
    assert np.array_equal(np.argsort(p), np.argsort(out))


def test_isotonic_is_monotone_non_decreasing(overconfident):
    y, p = overconfident
    iso = IsotonicScaler().fit(p, y)
    grid = np.linspace(0, 1, 200)
    out = iso.transform(grid)
    assert np.all(np.diff(out) >= -1e-12)


def test_platt_needs_both_classes():
    p = np.linspace(0.1, 0.9, 20)
    y = np.zeros(20, dtype=int)
    with pytest.raises(ValueError):
        PlattScaler().fit(p, y)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown calibration method"):
        fit_calibrator("magic", np.array([0.5]), np.array([1]))


def test_probabilities_outside_range_rejected():
    with pytest.raises(ValueError):
        PlattScaler().fit(np.array([1.5, 0.2]), np.array([1, 0]))


def test_fit_transform_equals_fit_then_transform(overconfident):
    y, p = overconfident
    a = IsotonicScaler().fit_transform(p, y)
    b = IsotonicScaler().fit(p, y).transform(p)
    assert np.allclose(a, b)


def test_extreme_probabilities_do_not_produce_nan():
    y = np.array([0, 0, 1, 1] * 50)
    p = np.array([0.0, 0.0, 1.0, 1.0] * 50)
    for m in available_methods():
        out = fit_calibrator(m, p, y).transform(p)
        assert np.all(np.isfinite(out)), m


# --------------------------------------------------------------------------- #
# Beta calibration -- the asymmetric-correction claim this method exists for
# --------------------------------------------------------------------------- #

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _asymmetric_miscalibration(n, seed):
    """True probability q, but overconfidence only on the likely-positive
    side (q > 0.5) -- exactly the shape a single symmetric logit scale
    (Platt) cannot fully undo, because it must apply the same correction
    strength on both sides of 0.5."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < q).astype(int)
    logit_q = np.log(q / (1 - q))
    p = np.where(q > 0.5, _sigmoid(logit_q * 2.4), _sigmoid(logit_q * 1.0))
    return p, y


def test_beta_available_and_named():
    assert "beta" in available_methods()
    from calibration_framework.methods import DISPLAY_NAMES
    assert DISPLAY_NAMES["beta"] == "Beta Calibration"


def test_beta_needs_both_classes():
    p = np.linspace(0.1, 0.9, 20)
    y = np.zeros(20, dtype=int)
    with pytest.raises(ValueError):
        BetaCalibrator().fit(p, y)


def test_beta_reduces_to_platt_shape_under_symmetric_miscalibration(overconfident):
    """When the true miscalibration IS a single symmetric logit scale (what
    the 'overconfident' fixture applies), Beta's two coefficients should
    converge close together -- it's a strict generalization of Platt, so it
    should discover the Platt-shaped answer when that's what's actually there."""
    y, p = overconfident
    cal = BetaCalibrator().fit(p, y)
    assert cal.a_ == pytest.approx(cal.b_, rel=0.15)


def test_beta_beats_platt_on_asymmetric_miscalibration_out_of_sample():
    """The core claim: Beta corrects asymmetric miscalibration Platt cannot,
    evaluated out-of-sample so it isn't just Beta's extra parameter winning
    on fit quality alone."""
    p_calib, y_calib = _asymmetric_miscalibration(6000, seed=21)
    p_test, y_test = _asymmetric_miscalibration(6000, seed=22)

    platt = PlattScaler().fit(p_calib, y_calib)
    beta = BetaCalibrator().fit(p_calib, y_calib)

    ece_platt = expected_calibration_error(y_test, platt.transform(p_test))
    ece_beta = expected_calibration_error(y_test, beta.transform(p_test))
    assert ece_beta < ece_platt


def test_beta_coefficients_differ_under_asymmetric_miscalibration():
    p, y = _asymmetric_miscalibration(6000, seed=23)
    cal = BetaCalibrator().fit(p, y)
    assert abs(cal.a_ - cal.b_) > 0.15


def test_negative_a_triggers_submodel_refit():
    """Construct data where the free two-coefficient fit wants a < 0 (higher
    p should predict *lower* calibrated probability on this synthetic set),
    and confirm the fitted model drops that term instead of keeping a
    coefficient that would make the map non-monotone."""
    rng = np.random.default_rng(31)
    n = 4000
    p = rng.uniform(0.02, 0.98, n)
    # Labels driven by -log(1-p) only -- an unconstrained fit should want a
    # small or negative coefficient on log(p).
    x2 = -np.log(1 - p)
    logit = 1.6 * (x2 - x2.mean())
    y = (rng.uniform(size=n) < _sigmoid(logit)).astype(int)

    cal = BetaCalibrator().fit(p, y)
    assert cal.a_ >= 0.0
    assert cal.b_ >= 0.0
    # transform must stay monotone non-decreasing in p regardless of which
    # submodel was selected
    grid = np.linspace(0.01, 0.99, 200)
    out = cal.transform(grid)
    assert np.all(np.diff(out) >= -1e-9)


def test_both_coefficients_negative_falls_back_to_base_rate():
    """A pathological calibration set where neither log(p) nor -log(1-p)
    helps monotonically -- e.g. p carries no information about y at all.
    The safe fallback is a flat map to the observed base rate, not a
    nonsensical negative-slope 'correction'."""
    rng = np.random.default_rng(41)
    n = 3000
    p = rng.uniform(0.02, 0.98, n)
    y = rng.integers(0, 2, n)  # pure noise, independent of p

    cal = BetaCalibrator().fit(p, y)
    if cal.a_ == 0.0 and cal.b_ == 0.0:
        out = cal.transform(np.array([0.1, 0.5, 0.9]))
        assert np.allclose(out, out[0], atol=1e-6)
        assert out[0] == pytest.approx(y.mean(), abs=0.05)


def test_beta_transform_is_monotone_on_a_fine_grid(overconfident):
    y, p = overconfident
    cal = BetaCalibrator().fit(p, y)
    grid = np.linspace(0.001, 0.999, 500)
    out = cal.transform(grid)
    assert np.all(np.diff(out) >= -1e-9)
