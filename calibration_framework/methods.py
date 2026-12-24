"""Calibration methods.

Each calibrator takes uncalibrated probabilities produced on a *held-out
calibration set* and learns a mapping to better-calibrated probabilities. None
of them ever sees the test set.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


class BaseCalibrator:
    """Common interface: fit(probs, labels) -> self; transform(probs) -> probs."""

    name = "base"

    def fit(self, prob, y):  # pragma: no cover - abstract
        raise NotImplementedError

    def transform(self, prob):  # pragma: no cover - abstract
        raise NotImplementedError

    def fit_transform(self, prob, y):
        return self.fit(prob, y).transform(prob)

    @staticmethod
    def _check(prob):
        prob = np.asarray(prob, dtype=float).ravel()
        if prob.size == 0:
            raise ValueError("Empty probability array.")
        if np.any(prob < 0) or np.any(prob > 1):
            raise ValueError("Probabilities must lie in [0, 1].")
        return prob


class PlattScaler(BaseCalibrator):
    """Platt scaling: fit a 1-D logistic regression on the raw scores.

    Parametric and low-variance -- it can only apply a monotone sigmoid squash,
    so it cannot chase noise in a small calibration set. That rigidity is
    exactly why it tends to win on MCE even when it loses on ECE.
    """

    name = "platt"

    def __init__(self):
        self._lr = LogisticRegression(solver="lbfgs", C=1e10)

    def fit(self, prob, y):
        prob = self._check(prob)
        y = np.asarray(y).ravel().astype(int)
        # Fit in log-odds space so the transform is a proper sigmoid recalibration.
        z = _logit(prob).reshape(-1, 1)
        if len(np.unique(y)) < 2:
            raise ValueError("Platt scaling needs both classes in the calibration set.")
        self._lr.fit(z, y)
        return self

    def transform(self, prob):
        prob = self._check(prob)
        z = _logit(prob).reshape(-1, 1)
        return self._lr.predict_proba(z)[:, 1]


class IsotonicScaler(BaseCalibrator):
    """Isotonic regression: fit a free-form monotone step function.

    Non-parametric, so it fits the calibration set very closely -- great average
    ECE. The cost is variance: with a small calibration set it can produce a
    narrow step supported by a handful of samples, and that step is where a
    catastrophic MCE comes from.
    """

    name = "isotonic"

    def __init__(self):
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, prob, y):
        prob = self._check(prob)
        y = np.asarray(y).ravel().astype(float)
        self._iso.fit(prob, y)
        return self

    def transform(self, prob):
        prob = self._check(prob)
        return np.clip(self._iso.predict(prob), 0.0, 1.0)


class TemperatureScaler(BaseCalibrator):
    """Temperature scaling: divide the logits by a single learned scalar T.

    The most constrained option -- one parameter for the whole model. T > 1
    softens overconfident predictions; T < 1 sharpens underconfident ones. It
    cannot change the ranking of predictions at all, so AUC is preserved exactly.
    """

    name = "temperature"

    def __init__(self, bounds=(0.05, 20.0)):
        self.bounds = bounds
        self.temperature_ = 1.0

    def fit(self, prob, y):
        prob = self._check(prob)
        y = np.asarray(y).ravel().astype(float)
        z = _logit(prob)

        def nll(log_t):
            t = np.exp(log_t)
            p = _sigmoid(z / t)
            p = np.clip(p, _EPS, 1 - _EPS)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        lo, hi = np.log(self.bounds[0]), np.log(self.bounds[1])
        res = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
        self.temperature_ = float(np.exp(res.x))
        return self

    def transform(self, prob):
        prob = self._check(prob)
        return _sigmoid(_logit(prob) / self.temperature_)


class BetaCalibrator(BaseCalibrator):
    """Beta calibration (Kull, Silva Filho & Flach, 2017): fits

        logit(calibrated) = a * log(p) - b * log(1 - p) + c

    Platt scaling is the special case a == b (a single coefficient on
    logit(p)), which forces the correction to be symmetric around p=0.5.
    Beta calibration frees a and b separately, so it can correct a model
    that is, say, overconfident on the positive class but well-calibrated on
    the negative one -- the kind of asymmetric miscalibration Platt cannot
    represent at all. Still fully parametric (3 numbers, not a lookup table),
    so it shares Platt's low-variance safety on small calibration sets rather
    than Isotonic's tendency to overfit into a catastrophic MCE.

    The map is only guaranteed monotone increasing in p when a >= 0 and
    b >= 0 (Kull et al., section 3.2). Rather than accept a coefficient that
    would make "more confident in the positive class" sometimes *decrease*
    the calibrated probability, a negative coefficient is dropped and the
    reduced submodel is refit -- the same three-way submodel selection the
    paper specifies, not an ad-hoc clamp.
    """

    name = "beta"

    def __init__(self):
        self.a_ = 1.0
        self.b_ = 1.0
        self.c_ = 0.0

    def fit(self, prob, y):
        prob = self._check(prob)
        y = np.asarray(y).ravel().astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("Beta calibration needs both classes in the calibration set.")

        x1 = np.log(np.clip(prob, _EPS, 1 - _EPS))          # coefficient a
        x2 = -np.log(np.clip(1 - prob, _EPS, 1 - _EPS))     # coefficient b

        lr = LogisticRegression(solver="lbfgs", C=1e10)
        lr.fit(np.column_stack([x1, x2]), y)
        a, b = (float(v) for v in lr.coef_[0])
        c = float(lr.intercept_[0])

        if a < 0 and b < 0:
            # Neither term is usable monotonically -- fall back to a flat
            # recalibration to the observed base rate (no shape correction).
            base_rate = np.clip(y.mean(), _EPS, 1 - _EPS)
            a, b, c = 0.0, 0.0, float(np.log(base_rate / (1 - base_rate)))
        elif a < 0:
            lr2 = LogisticRegression(solver="lbfgs", C=1e10)
            lr2.fit(x2.reshape(-1, 1), y)
            a, b, c = 0.0, float(lr2.coef_[0, 0]), float(lr2.intercept_[0])
        elif b < 0:
            lr2 = LogisticRegression(solver="lbfgs", C=1e10)
            lr2.fit(x1.reshape(-1, 1), y)
            a, b, c = float(lr2.coef_[0, 0]), 0.0, float(lr2.intercept_[0])

        self.a_, self.b_, self.c_ = a, b, c
        return self

    def transform(self, prob):
        prob = self._check(prob)
        x1 = np.log(np.clip(prob, _EPS, 1 - _EPS))
        x2 = -np.log(np.clip(1 - prob, _EPS, 1 - _EPS))
        return _sigmoid(self.a_ * x1 + self.b_ * x2 + self.c_)


_REGISTRY = {
    "platt": PlattScaler,
    "isotonic": IsotonicScaler,
    "temperature": TemperatureScaler,
    "beta": BetaCalibrator,
}

DISPLAY_NAMES = {
    "platt": "Platt Scaling",
    "isotonic": "Isotonic Regression",
    "temperature": "Temperature Scaling",
    "beta": "Beta Calibration",
}


def available_methods():
    return list(_REGISTRY)


def fit_calibrator(method: str, prob, y) -> BaseCalibrator:
    """Fit and return the named calibrator. ``method`` is platt/isotonic/temperature."""
    key = str(method).strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown calibration method {method!r}. "
            f"Available: {', '.join(sorted(_REGISTRY))}"
        )
    return _REGISTRY[key]().fit(prob, y)


# --------------------------------------------------------------------------- #

def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))
