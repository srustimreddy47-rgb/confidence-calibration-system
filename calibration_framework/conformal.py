"""Split conformal prediction for binary classifiers.

Calibration (Platt/Isotonic/Temperature) answers "is 80% actually 80%?" but
still hands back a point probability with no guarantee attached. Conformal
prediction answers a different question: "give me a *set* of labels that
provably contains the true label at least (1 - alpha) of the time" -- a
finite-sample, distribution-free coverage guarantee that holds regardless of
whether the underlying model or its probabilities are any good.

This module implements split conformal prediction, reusing the exact
train/calibration/test split the rest of the framework already does -- the
calibration set nonconformity scores are used only to pick a threshold, and
all reported coverage comes from the untouched test set.

Two nonconformity scores are supported:

* ``"lac"``  -- Least Ambiguous set-valued Classifier (Sadinle, Lei & Wasserman
  2019). Score for class c is ``1 - p(c)``. Simple, and tends to produce the
  smallest average set size, but can undercover locally (its guarantee is
  marginal, not conditional on x).
* ``"aps"``  -- Adaptive Prediction Sets (Romano, Sesia & Candes 2020). Score
  for class c is the cumulative predicted probability of every class at least
  as likely as c. Adapts set size to how uncertain the model is at each x, at
  the cost of larger average sets.

Both support two calibration modes:

* Marginal (the default) -- one threshold fit on the whole calibration set.
  Guarantees coverage *averaged over the whole population*.
* Mondrian / class-conditional (``mondrian=True``) -- a separate threshold
  per true class. Guarantees coverage *within each class*, which marginal
  calibration does not.

Why that distinction matters here specifically: on heavily imbalanced data
(this project's running fraud example, ~0.17% positive) a marginal threshold
is estimated almost entirely from majority-class calibration points, because
there are so few minority-class ones. The result is a set of thresholds that
comfortably covers the majority class while systematically undercovering the
minority class -- exactly the class you built the model to catch. Mondrian
calibration fixes this by estimating the minority-class threshold from
minority-class points only, at the cost of a wider, noisier threshold when
there are very few of them (see ``MIN_MONDRIAN_CLASS_SAMPLES``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

#: Below this many calibration points *for a single class*, a Mondrian
#: per-class threshold is estimated from too little data to trust. Same
#: spirit as the Advisor's isotonic-sample-size guard: a threshold fit on a
#: handful of points is a coin flip dressed up as a guarantee.
MIN_MONDRIAN_CLASS_SAMPLES = 30

_METHODS = ("lac", "aps")


def _check_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float).ravel()
    if probs.size == 0:
        raise ValueError("Empty probability array.")
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Probabilities must lie in [0, 1].")
    return probs


def _check_labels(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y).ravel().astype(int)
    if y.size != n:
        raise ValueError(f"Expected {n} labels, got {y.size}.")
    if not set(np.unique(y).tolist()).issubset({0, 1}):
        raise ValueError("Labels must be 0/1 for binary conformal prediction.")
    return y


def nonconformity_scores(probs: np.ndarray, method: str = "lac") -> np.ndarray:
    """Score every point *as if* each class were the true label.

    Returns an (n, 2) array where column c is the nonconformity score for
    class c: how badly class c would fit this point's prediction, on a scale
    where 0 = perfect fit and 1 = worst possible fit. Lower is better.
    """
    probs = _check_probs(probs)
    p1 = probs
    p0 = 1.0 - probs
    method = str(method).lower()
    if method not in _METHODS:
        raise ValueError(f"Unknown conformal method {method!r}. Available: {_METHODS}")

    if method == "lac":
        # Score for class c is simply 1 - p(c): if the model gave class c
        # high probability, "class c is the true label" is a comfortable fit.
        return np.stack([1.0 - p0, 1.0 - p1], axis=1)

    # APS (deterministic, no tie-breaking randomization): the score for the
    # model's top-ranked class is that class's own probability mass; the
    # score for the other class is 1.0 (you only "reach" it by accumulating
    # the whole probability simplex). This is the binary-case simplification
    # of the general cumulative-sum APS score.
    top_is_1 = p1 >= p0
    top_prob = np.where(top_is_1, p1, p0)
    scores = np.empty((probs.size, 2), dtype=float)
    scores[:, 1] = np.where(top_is_1, top_prob, 1.0)
    scores[:, 0] = np.where(top_is_1, 1.0, top_prob)
    return scores


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """The conformal-corrected (1 - alpha) quantile of calibration scores.

    Using ``ceil((n + 1) * (1 - alpha)) / n`` rather than a plain quantile is
    what makes the finite-sample guarantee exact rather than asymptotic. If
    that level exceeds 1 (possible when n is very small relative to alpha),
    there isn't enough calibration data to support any threshold below the
    max score -- return +inf so every class is included and coverage is
    trivially satisfied, rather than silently under-covering.
    """
    n = scores.size
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level >= 1.0:
        return float("inf")
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class ConformalResult:
    """A fitted split-conformal calibrator: everything needed to build
    prediction sets on new data, plus enough to explain the guarantee."""

    alpha: float
    method: str
    mondrian: bool
    qhat: Optional[float] = None  # marginal mode
    qhat_by_class: Dict[int, float] = field(default_factory=dict)  # mondrian mode
    n_calib: int = 0
    n_calib_by_class: Dict[int, int] = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def threshold_for_class(self, c: int) -> float:
        if self.mondrian:
            return self.qhat_by_class.get(c, float("inf"))
        return self.qhat if self.qhat is not None else float("inf")

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "target_coverage": 1.0 - self.alpha,
            "method": self.method,
            "mondrian": self.mondrian,
            "qhat": self.qhat,
            "qhat_by_class": dict(self.qhat_by_class),
            "n_calib": self.n_calib,
            "n_calib_by_class": dict(self.n_calib_by_class),
            "warnings": list(self.warnings),
        }


def fit_conformal(
    probs_calib,
    y_calib,
    alpha: float = 0.10,
    method: str = "lac",
    mondrian: bool = False,
) -> ConformalResult:
    """Fit a split-conformal threshold on a held-out calibration set.

    ``alpha`` is the miss rate you're willing to accept: alpha=0.10 targets
    90% coverage. ``probs_calib``/``y_calib`` must be genuinely held-out --
    the same calibration set used for Platt/Isotonic/Temperature is the right
    choice, never the training set the model has memorised.
    """
    probs_calib = _check_probs(probs_calib)
    y_calib = _check_labels(y_calib, probs_calib.size)
    scores = nonconformity_scores(probs_calib, method=method)
    true_scores = scores[np.arange(len(y_calib)), y_calib]

    result = ConformalResult(
        alpha=alpha, method=method, mondrian=mondrian, n_calib=int(y_calib.size)
    )

    if not mondrian:
        result.qhat = _finite_sample_quantile(true_scores, alpha)
        return result

    for c in (0, 1):
        mask = y_calib == c
        n_c = int(mask.sum())
        result.n_calib_by_class[c] = n_c
        if n_c < MIN_MONDRIAN_CLASS_SAMPLES:
            result.warnings.append(
                f"Only {n_c} calibration points for class {c} -- below "
                f"{MIN_MONDRIAN_CLASS_SAMPLES}, so this class's per-class threshold "
                f"is unreliable. Its coverage guarantee should not be trusted; "
                f"consider marginal calibration instead, or collecting more "
                f"minority-class data."
            )
        result.qhat_by_class[c] = _finite_sample_quantile(true_scores[mask], alpha)
    return result


def predict_sets(result: ConformalResult, probs) -> np.ndarray:
    """Build the (n, 2) boolean prediction-set matrix for new data.

    ``sets[i, c]`` is True iff class c is included in point i's prediction
    set. A row can be ``{0}``, ``{1}``, ``{0, 1}`` (the model is genuinely
    unsure), or in rare edge cases ``{}`` (both classes scored worse than
    their threshold -- a signal the point is an outlier relative to the
    calibration distribution, reported via ``empty_rate`` in evaluation).
    """
    probs = _check_probs(probs)
    scores = nonconformity_scores(probs, method=result.method)
    included = np.empty_like(scores, dtype=bool)
    for c in (0, 1):
        included[:, c] = scores[:, c] <= result.threshold_for_class(c)
    return included


def evaluate_prediction_sets(sets: np.ndarray, y_test) -> dict:
    """Coverage and efficiency of a set of prediction sets against ground truth.

    * ``coverage``            -- fraction of test points whose true label was
                                  in the predicted set (the marginal guarantee
                                  targets >= 1 - alpha here, asymptotically).
    * ``coverage_by_class``   -- the same, split by true class. This is what
                                  exposes marginal calibration's blind spot on
                                  the minority class.
    * ``avg_set_size``        -- mean number of labels per prediction set.
                                  1.0 is maximally informative; 2.0 means
                                  every prediction is "could be either" --
                                  valid but useless.
    * ``singleton_rate``      -- fraction of points where the set had exactly
                                  one label (the efficient, actionable case).
    * ``empty_rate``          -- fraction of points with an empty set.
    """
    sets = np.asarray(sets, dtype=bool)
    y_test = np.asarray(y_test).ravel().astype(int)
    if sets.shape[0] != y_test.size:
        raise ValueError("sets and y_test must have the same number of rows.")

    n = y_test.size
    included_true = sets[np.arange(n), y_test]
    set_sizes = sets.sum(axis=1)

    coverage_by_class = {}
    for c in (0, 1):
        mask = y_test == c
        coverage_by_class[c] = float(included_true[mask].mean()) if mask.any() else float("nan")

    return {
        "n": n,
        "coverage": float(included_true.mean()),
        "coverage_by_class": coverage_by_class,
        "avg_set_size": float(set_sizes.mean()),
        "singleton_rate": float((set_sizes == 1).mean()),
        "empty_rate": float((set_sizes == 0).mean()),
        "both_rate": float((set_sizes == 2).mean()),
    }


def conformal_summary(
    probs_calib,
    y_calib,
    probs_test,
    y_test,
    alpha: float = 0.10,
    method: str = "lac",
    mondrian: bool = False,
) -> dict:
    """Fit + evaluate in one call -- the entry point the pipeline/CLI use."""
    result = fit_conformal(probs_calib, y_calib, alpha=alpha, method=method, mondrian=mondrian)
    sets = predict_sets(result, probs_test)
    out = result.to_dict()
    out["evaluation"] = evaluate_prediction_sets(sets, y_test)
    return out


def render_conformal_table(by_method: Dict[str, dict]) -> str:
    """A CLI/report-friendly table: one row per calibration method, showing
    the conformal coverage/efficiency on top of each one's probabilities."""
    if not by_method:
        return ""
    any_summary = next(iter(by_method.values()))
    target = any_summary["target_coverage"]
    mondrian = any_summary["mondrian"]
    method = any_summary["method"].upper()

    lines = [
        f"CONFORMAL PREDICTION ({method}, {'Mondrian / class-conditional' if mondrian else 'marginal'}, "
        f"target coverage {target:.0%})",
        "=" * 78,
        f"{'Method':<22}{'Coverage':>10}{'Cov(0)':>9}{'Cov(1)':>9}{'AvgSetSz':>10}{'Singleton%':>12}",
        "-" * 78,
    ]
    for name, summary in by_method.items():
        ev = summary["evaluation"]
        cov0 = ev["coverage_by_class"].get(0, float("nan"))
        cov1 = ev["coverage_by_class"].get(1, float("nan"))
        lines.append(
            f"{name:<22}{ev['coverage']:>10.1%}{cov0:>9.1%}{cov1:>9.1%}"
            f"{ev['avg_set_size']:>10.3f}{ev['singleton_rate']:>12.1%}"
        )
    warnings = [w for s in by_method.values() for w in s.get("warnings", [])]
    if warnings:
        lines += ["", "Warnings:"]
        lines += [f"  ! {w}" for w in dict.fromkeys(warnings)]  # de-duplicate, keep order
    return "\n".join(lines)
