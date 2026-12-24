"""Metrics tests, including hand-computed cross-checks that do not reuse the
implementation's own binning code."""

import numpy as np
import pytest

from calibration_framework.metrics import (
    adaptive_calibration_error,
    brier_decomposition,
    brier_score,
    calibration_report,
    equal_mass_bins,
    equal_width_bins,
    expected_calibration_error,
    maximum_calibration_error,
    overconfidence_ratio,
)


# --------------------------------------------------------------------------- #
# Hand-computed ground truth
# --------------------------------------------------------------------------- #

def test_ece_matches_hand_computation():
    # Two bins only, chosen so the arithmetic is checkable on paper.
    #  bin [0.0,0.1): p=0.05 x4, of which 1 positive -> conf .05, acc .25, gap .20
    #  bin [0.9,1.0]: p=0.95 x4, of which 3 positive -> conf .95, acc .75, gap .20
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p = np.array([0.05] * 4 + [0.95] * 4)
    # every bin gap is 0.20, weights are equal -> ECE = 0.20
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.20)


def test_ece_weighted_by_bin_population():
    #  bin [0.0,0.1): 8 samples, conf .05, 0 positives -> gap .05
    #  bin [0.9,1.0]: 2 samples, conf .95, 0 positives -> gap .95
    y = np.array([0] * 10)
    p = np.array([0.05] * 8 + [0.95] * 2)
    expected = (8 * 0.05 + 2 * 0.95) / 10
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(expected)
    # MCE takes the worst bin regardless of how few samples are in it.
    assert maximum_calibration_error(y, p, n_bins=10) == pytest.approx(0.95)


def test_mce_min_bin_count_suppresses_tiny_bins():
    y = np.array([0] * 10)
    p = np.array([0.05] * 9 + [0.95])
    assert maximum_calibration_error(y, p, n_bins=10) == pytest.approx(0.95)
    # ignoring bins with <2 samples drops the single-sample 0.95 bin
    assert maximum_calibration_error(y, p, n_bins=10, min_bin_count=2) == pytest.approx(0.05)


def test_brier_matches_hand_computation():
    y = np.array([1, 0])
    p = np.array([0.75, 0.25])
    assert brier_score(y, p) == pytest.approx(((0.25) ** 2 + (0.25) ** 2) / 2)


def test_perfect_calibration_gives_zero_error():
    rng = np.random.default_rng(0)
    # Draw labels from the stated probabilities, so calibration is perfect in
    # expectation; with 200k samples the empirical error must be tiny.
    p = rng.uniform(0.05, 0.95, size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert expected_calibration_error(y, p, n_bins=10) < 0.01
    assert maximum_calibration_error(y, p, n_bins=10) < 0.02


def test_maximally_wrong_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(y, p) == pytest.approx(1.0)
    assert maximum_calibration_error(y, p) == pytest.approx(1.0)
    assert brier_score(y, p) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Binning
# --------------------------------------------------------------------------- #

def test_equal_width_bins_partition_all_samples():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=1000)
    y = rng.integers(0, 2, size=1000)
    bins = equal_width_bins(y, p, n_bins=10)
    assert len(bins) == 10
    assert sum(b.count for b in bins) == 1000


def test_boundary_probabilities_land_in_real_bins():
    y = np.array([0, 1, 0])
    p = np.array([0.0, 1.0, 0.5])
    bins = equal_width_bins(y, p, n_bins=10)
    assert sum(b.count for b in bins) == 3
    assert bins[0].count == 1   # p=0.0
    assert bins[-1].count == 1  # p=1.0


def test_equal_mass_bins_are_balanced():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=1000)
    y = rng.integers(0, 2, size=1000)
    bins = equal_mass_bins(y, p, n_bins=10)
    counts = [b.count for b in bins]
    assert sum(counts) == 1000
    assert max(counts) - min(counts) <= 1


def test_adaptive_ece_beats_plain_ece_on_clustered_probabilities():
    # Almost everything sits in one equal-width bin, which is exactly the case
    # plain ECE handles badly and adaptive ECE was invented for.
    rng = np.random.default_rng(3)
    p = np.clip(rng.normal(0.5, 0.01, size=5000), 0, 1)
    y = rng.integers(0, 2, size=5000)
    plain = expected_calibration_error(y, p, n_bins=10)
    adaptive = adaptive_calibration_error(y, p, n_bins=10)
    assert adaptive >= plain  # adaptive resolves structure the single bin hides
    assert np.isfinite(adaptive)


# --------------------------------------------------------------------------- #
# Brier decomposition
# --------------------------------------------------------------------------- #

def test_brier_decomposition_reconstructs_brier():
    rng = np.random.default_rng(4)
    p = rng.uniform(size=20_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    d = brier_decomposition(y, p, n_bins=20)
    reconstructed = d["reliability"] - d["resolution"] + d["uncertainty"]
    assert reconstructed == pytest.approx(d["brier"], abs=1e-3)
    assert abs(d["residual"]) < 1e-3


def test_uncertainty_is_base_rate_variance():
    y = np.array([1] * 30 + [0] * 70)
    p = np.full(100, 0.3)
    d = brier_decomposition(y, p)
    assert d["base_rate"] == pytest.approx(0.30)
    assert d["uncertainty"] == pytest.approx(0.30 * 0.70)


def test_constant_prediction_has_zero_resolution():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, size=1000)
    p = np.full(1000, float(y.mean()))
    d = brier_decomposition(y, p)
    assert d["resolution"] == pytest.approx(0.0, abs=1e-9)
    assert d["reliability"] == pytest.approx(0.0, abs=1e-9)
    assert d["resolution_ratio"] == pytest.approx(0.0, abs=1e-9)


def test_resolution_ratio_is_scale_free_across_base_rates():
    """The bug this exists to prevent: raw resolution shrinks with the base
    rate, so a fixed absolute threshold on it means something different at
    every base rate. resolution_ratio should read the same regardless of
    base rate for an equally-good model, because it's normalized by the
    base-rate ceiling (uncertainty) rather than reported in raw units."""
    rng = np.random.default_rng(7)
    n = 20_000
    ratios = []
    for base_rate in (0.5, 0.05, 0.01, 0.0017):
        y = (rng.uniform(size=n) < base_rate).astype(int)
        # A genuinely informative model: its score correlates with y.
        p = np.clip(base_rate + (y - base_rate) * 0.6 + rng.normal(0, 0.01, n), 1e-6, 1 - 1e-6)
        d = brier_decomposition(y, p, n_bins=20)
        ratios.append(d["resolution_ratio"])
    # All comparably strong -- unlike raw resolution, which would span
    # several orders of magnitude across these base rates.
    assert all(r > 0.3 for r in ratios), ratios


def test_resolution_ratio_matches_raw_resolution_over_uncertainty():
    rng = np.random.default_rng(8)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    d = brier_decomposition(y, p, n_bins=10)
    assert d["resolution_ratio"] == pytest.approx(d["resolution"] / d["uncertainty"])


# --------------------------------------------------------------------------- #
# Overconfidence and the summary report
# --------------------------------------------------------------------------- #

def test_overconfidence_ratio_detects_pure_overconfidence():
    y = np.array([0] * 100)
    p = np.full(100, 0.9)  # claims 90% positive, never right -> all overconfidence
    assert overconfidence_ratio(y, p) == pytest.approx(1.0)


def test_overconfidence_ratio_detects_pure_underconfidence():
    y = np.array([1] * 100)
    p = np.full(100, 0.6)  # always right, claims only 60%
    assert overconfidence_ratio(y, p) == pytest.approx(0.0)


def test_calibration_report_has_every_key():
    rng = np.random.default_rng(6)
    p = rng.uniform(size=500)
    y = (rng.uniform(size=500) < p).astype(int)
    rep = calibration_report(y, p)
    for key in ("ece", "adaptive_ece", "mce", "brier", "reliability", "resolution",
                "uncertainty", "resolution_ratio", "base_rate", "overconfidence_ratio",
                "accuracy", "auc", "log_loss"):
        assert key in rep, key
        assert np.isfinite(rep[key]), key


def test_auc_is_nan_for_single_class_without_crashing():
    y = np.zeros(50, dtype=int)
    p = np.linspace(0.1, 0.9, 50)
    rep = calibration_report(y, p)
    assert np.isnan(rep["auc"])
    assert np.isfinite(rep["ece"])


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("bad", [
    (np.array([0, 1]), np.array([0.5])),          # shape mismatch
    (np.array([], dtype=int), np.array([])),      # empty
    (np.array([0, 2]), np.array([0.1, 0.9])),     # non-binary labels
    (np.array([0, 1]), np.array([-0.1, 0.9])),    # probability out of range
    (np.array([0, 1]), np.array([0.1, 1.9])),
])
def test_invalid_inputs_raise(bad):
    y, p = bad
    with pytest.raises(ValueError):
        expected_calibration_error(y, p)
