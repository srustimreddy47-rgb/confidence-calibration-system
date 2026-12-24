"""Calibration metrics.

All metrics operate on (y_true, y_prob) where y_true is 0/1 and y_prob is the
predicted probability of the positive class.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np


# --------------------------------------------------------------------------- #
# Binning helpers
# --------------------------------------------------------------------------- #

@dataclass
class Bin:
    """One bin of a reliability diagram."""
    lower: float
    upper: float
    count: int
    mean_confidence: float
    mean_accuracy: float

    @property
    def gap(self) -> float:
        """Signed gap: positive = overconfident, negative = underconfident."""
        return self.mean_confidence - self.mean_accuracy

    @property
    def abs_gap(self) -> float:
        return abs(self.gap)


def _validate(y_true, y_prob):
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true and y_prob must have the same shape, got "
            f"{y_true.shape} and {y_prob.shape}"
        )
    if y_true.size == 0:
        raise ValueError("Cannot compute calibration metrics on an empty array.")
    uniq = set(np.unique(y_true).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0/1, found {sorted(uniq)}")
    if np.any(y_prob < 0) or np.any(y_prob > 1):
        raise ValueError("y_prob must lie in [0, 1].")
    return y_true.astype(int), y_prob


def equal_width_bins(y_true, y_prob, n_bins: int = 10) -> List[Bin]:
    """Standard ECE binning: n_bins equal-width intervals over [0, 1]."""
    y_true, y_prob = _validate(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize with right=True puts p==0 in bin 0 rather than a phantom bin.
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)
    out: List[Bin] = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            out.append(Bin(edges[b], edges[b + 1], 0, float("nan"), float("nan")))
        else:
            out.append(
                Bin(
                    lower=float(edges[b]),
                    upper=float(edges[b + 1]),
                    count=n,
                    mean_confidence=float(y_prob[mask].mean()),
                    mean_accuracy=float(y_true[mask].mean()),
                )
            )
    return out


def equal_mass_bins(y_true, y_prob, n_bins: int = 10) -> List[Bin]:
    """Adaptive binning: each bin holds (approximately) the same number of points.

    This is what Adaptive ECE uses. It avoids the classic failure of equal-width
    binning, where nearly every prediction lands in one or two extreme bins and
    the remaining bins contribute nothing.
    """
    y_true, y_prob = _validate(y_true, y_prob)
    n = y_prob.size
    order = np.argsort(y_prob, kind="mergesort")
    splits = np.array_split(order, min(n_bins, n))
    out: List[Bin] = []
    for chunk in splits:
        if chunk.size == 0:
            continue
        p = y_prob[chunk]
        out.append(
            Bin(
                lower=float(p.min()),
                upper=float(p.max()),
                count=int(chunk.size),
                mean_confidence=float(p.mean()),
                mean_accuracy=float(y_true[chunk].mean()),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Scalar metrics
# --------------------------------------------------------------------------- #

def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE: sample-weighted mean absolute gap between confidence and accuracy."""
    bins = equal_width_bins(y_true, y_prob, n_bins)
    total = sum(b.count for b in bins)
    return float(sum(b.count * b.abs_gap for b in bins if b.count) / total)


def adaptive_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Adaptive ECE: same as ECE but with equal-mass bins."""
    bins = equal_mass_bins(y_true, y_prob, n_bins)
    total = sum(b.count for b in bins)
    return float(sum(b.count * b.abs_gap for b in bins) / total)


def maximum_calibration_error(
    y_true, y_prob, n_bins: int = 10, min_bin_count: int = 1
) -> float:
    """MCE: the worst gap across bins.

    ``min_bin_count`` ignores bins with fewer than that many samples. The default
    of 1 keeps every non-empty bin, which is the strict definition -- and the
    reason MCE can look alarming when a calibrator produces a tiny, badly-placed
    bin. Raise it if you want a noise-tolerant variant.
    """
    bins = equal_width_bins(y_true, y_prob, n_bins)
    gaps = [b.abs_gap for b in bins if b.count >= max(1, min_bin_count)]
    return float(max(gaps)) if gaps else 0.0


def brier_score(y_true, y_prob) -> float:
    """Mean squared error of the probability forecast. Lower is better."""
    y_true, y_prob = _validate(y_true, y_prob)
    return float(np.mean((y_prob - y_true) ** 2))


def brier_decomposition(y_true, y_prob, n_bins: int = 10) -> Dict[str, float]:
    """Murphy's three-term decomposition of the Brier score.

    Brier ~= reliability - resolution + uncertainty

    * reliability  -- miscalibration (lower is better)
    * resolution   -- how far bin accuracies stray from the base rate, i.e. how
                      much signal the model has (higher is better)
    * uncertainty  -- irreducible difficulty of the problem, base_rate*(1-base_rate)

    The identity holds exactly for the *binned* forecast; with continuous
    probabilities there is a small residual, reported as ``residual``.

    Note on scale: ``resolution`` is capped at ``uncertainty`` -- a model
    cannot separate bin accuracies more widely than the base rate allows. At a
    50% base rate that ceiling is 0.25; at a 0.17% base rate (credit-card
    fraud levels) it is ~0.0017. A fixed absolute threshold on ``resolution``
    is therefore meaningless across datasets with different base rates -- see
    ``resolution_ratio``, which normalizes for this.
    """
    y_true, y_prob = _validate(y_true, y_prob)
    n = y_true.size
    base_rate = float(y_true.mean())
    bins = equal_width_bins(y_true, y_prob, n_bins)

    reliability = 0.0
    resolution = 0.0
    for b in bins:
        if not b.count:
            continue
        w = b.count / n
        reliability += w * (b.mean_confidence - b.mean_accuracy) ** 2
        resolution += w * (b.mean_accuracy - base_rate) ** 2

    uncertainty = base_rate * (1.0 - base_rate)
    # Fraction of the theoretically extractable resolution the model actually
    # captured. 0 = no discriminative power at all; 1 = bins are as far from
    # the base rate as they could possibly be. Meaningful at any base rate,
    # unlike the raw ``resolution`` value.
    resolution_ratio = float(resolution / uncertainty) if uncertainty > 0 else 0.0
    bs = brier_score(y_true, y_prob)
    return {
        "brier": bs,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "resolution_ratio": resolution_ratio,
        "residual": float(bs - (reliability - resolution + uncertainty)),
        "base_rate": base_rate,
    }


def resolution_ratio_from_report(report: Dict) -> "float | None":
    """Best-effort ``resolution_ratio`` for a metric report dict.

    Prefers a precomputed ``resolution_ratio`` (what ``calibration_report``
    emits). Falls back to deriving it from ``resolution`` and ``uncertainty``
    if both are present. Returns ``None`` if there isn't enough information --
    callers should treat that as "cannot assess", not as "assume healthy".
    """
    if report.get("resolution_ratio") is not None:
        return float(report["resolution_ratio"])
    resolution = report.get("resolution")
    uncertainty = report.get("uncertainty")
    if resolution is None or uncertainty is None:
        return None
    uncertainty = float(uncertainty)
    if uncertainty <= 0:
        return 0.0
    return float(resolution) / uncertainty


def overconfidence_ratio(y_true, y_prob, n_bins: int = 10) -> float:
    """Share of the total calibration error that comes from overconfidence.

    1.0 = every miscalibrated bin is overconfident (model claims more certainty
    than it earns). 0.0 = purely underconfident. ~0.5 = mixed.
    """
    bins = equal_width_bins(y_true, y_prob, n_bins)
    over = sum(b.count * b.gap for b in bins if b.count and b.gap > 0)
    total = sum(b.count * b.abs_gap for b in bins if b.count)
    return float(over / total) if total > 0 else 0.0


def calibration_report(y_true, y_prob, n_bins: int = 10) -> Dict[str, float]:
    """Every scalar metric in one dict, ready for a results table."""
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    y_true, y_prob = _validate(y_true, y_prob)
    decomp = brier_decomposition(y_true, y_prob, n_bins)
    out = {
        "ece": expected_calibration_error(y_true, y_prob, n_bins),
        "adaptive_ece": adaptive_calibration_error(y_true, y_prob, n_bins),
        "mce": maximum_calibration_error(y_true, y_prob, n_bins),
        "brier": decomp["brier"],
        "reliability": decomp["reliability"],
        "resolution": decomp["resolution"],
        "uncertainty": decomp["uncertainty"],
        "resolution_ratio": decomp["resolution_ratio"],
        "base_rate": decomp["base_rate"],
        "overconfidence_ratio": overconfidence_ratio(y_true, y_prob, n_bins),
        "accuracy": float(accuracy_score(y_true, (y_prob >= 0.5).astype(int))),
    }
    # AUC is undefined for a single-class target; keep the table intact anyway.
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    eps = 1e-15
    # labels=[0, 1] keeps log-loss defined when the slice happens to be one class.
    out["log_loss"] = float(
        log_loss(y_true, np.clip(y_prob, eps, 1 - eps), labels=[0, 1])
    )
    return out


def bins_to_records(bins: List[Bin]) -> List[dict]:
    """Bins as plain dicts, for CSV export or the dashboard tables."""
    return [asdict(b) | {"gap": b.gap, "abs_gap": b.abs_gap} for b in bins]
