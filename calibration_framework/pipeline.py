"""The shared engine. The CLI, the dashboard and the demo all call in here, so
there is exactly one implementation of train -> calibrate -> evaluate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .methods import DISPLAY_NAMES, fit_calibrator
from .metrics import calibration_report
from .conformal import conformal_summary

def _logistic(seed):
    """Logistic regression with feature scaling baked in.

    Without the scaler, lbfgs fails to converge on unscaled real datasets
    (Breast Cancer Wisconsin has features spanning six orders of magnitude),
    which quietly degrades both the probabilities and the calibration numbers
    computed from them.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
    )


AVAILABLE_MODELS = {
    "logistic_regression": _logistic,
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=seed, n_jobs=-1
    ),
    "gradient_boosting": lambda seed: GradientBoostingClassifier(random_state=seed),
}

DEFAULT_METHODS = ("platt", "isotonic", "temperature", "beta")
UNCALIBRATED_NAME = "Uncalibrated"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def make_synthetic_dataset(n_samples: int = 5000, random_state: int = 42):
    """A deliberately non-linear binary problem that tree ensembles overfit,
    which is what makes their raw probabilities miscalibrated."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        n_clusters_per_class=3,
        weights=[0.7, 0.3],
        flip_y=0.05,
        class_sep=0.8,
        random_state=random_state,
    )
    cols = [f"feature_{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="target")


def load_csv_dataset(csv_path: str, target_column: str):
    """Load a CSV into (X, y), handling the usual real-world messiness.

    * the target must have exactly two distinct values; they are coerced to 0/1
    * non-numeric feature columns are one-hot encoded
    * numeric NaNs are filled with the column median
    """
    df = pd.read_csv(csv_path)
    if target_column not in df.columns:
        raise ValueError(
            f"Target column {target_column!r} not found. "
            f"Available columns: {', '.join(map(str, df.columns))}"
        )
    return prepare_frame(df, target_column)


def prepare_frame(df: pd.DataFrame, target_column: str):
    """The preprocessing half of ``load_csv_dataset``, usable on an in-memory frame."""
    df = df.dropna(subset=[target_column]).copy()
    y_raw = df[target_column]
    X = df.drop(columns=[target_column])

    uniques = sorted(pd.unique(y_raw).tolist(), key=str)
    if len(uniques) != 2:
        raise ValueError(
            f"This framework is binary-classification only. Target column "
            f"{target_column!r} has {len(uniques)} distinct values: "
            f"{uniques[:10]}"
        )
    # Map the "larger" / truthier value to 1 so 0/1 and False/True behave naturally.
    positive = uniques[1]
    y = (y_raw == positive).astype(int)
    y.name = target_column

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        X = pd.get_dummies(X, columns=non_numeric, drop_first=True, dtype=float)
    if X.shape[1] == 0:
        raise ValueError("No feature columns left after preprocessing.")
    X = X.astype(float)
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0.0)
    return X, y


def load_breast_cancer_dataset():
    """UCI Breast Cancer Wisconsin, via sklearn. No download required.

    Note the label convention: sklearn encodes malignant=0, benign=1. We keep it
    as-is, so "positive class" means benign.
    """
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer(as_frame=True)
    X = data.data.astype(float)
    y = data.target.astype(int)
    y.name = "target"
    return X, y


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class PipelineResult:
    model: object
    model_name: str
    feature_names: List[str]
    y_train: np.ndarray
    y_calib: np.ndarray
    y_test: np.ndarray
    raw_prob_train: np.ndarray
    raw_prob_calib: np.ndarray
    raw_prob_test: np.ndarray
    calibrators: Dict[str, object] = field(default_factory=dict)
    calibrated_prob_test: Dict[str, np.ndarray] = field(default_factory=dict)
    reports: List[dict] = field(default_factory=list)
    calib_set_size: int = 0
    n_bins: int = 10
    conformal: Dict[str, Dict[str, dict]] = field(default_factory=dict)

    def get_probs(self, method: str) -> np.ndarray:
        """Test-set probabilities for a method's display name, or 'Uncalibrated'."""
        if method == UNCALIBRATED_NAME:
            return self.raw_prob_test
        if method in self.calibrated_prob_test:
            return self.calibrated_prob_test[method]
        # also accept the short key, e.g. "platt"
        display = DISPLAY_NAMES.get(str(method).lower())
        if display and display in self.calibrated_prob_test:
            return self.calibrated_prob_test[display]
        raise KeyError(
            f"No probabilities for {method!r}. "
            f"Available: {[UNCALIBRATED_NAME] + list(self.calibrated_prob_test)}"
        )

    def report_by_name(self, name: str) -> dict:
        for r in self.reports:
            if r["method"] == name:
                return r
        raise KeyError(f"No report named {name!r}.")

    @property
    def method_names(self) -> List[str]:
        return [r["method"] for r in self.reports]

    def reports_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.reports)

    def run_conformal(
        self, alpha: float = 0.10, method: str = "lac", mondrian: bool = False
    ) -> Dict[str, dict]:
        """Fit + evaluate split conformal prediction for every method in this
        result, using the same calibration set already carved out.

        Caveat, stated plainly rather than hidden: for the "Uncalibrated"
        probabilities this is fully rigorous -- the calibration set is
        genuinely unseen by the trained model. For a calibrated method
        (Platt/Isotonic/Temperature) the *same* calibration points were used
        to fit that calibrator, so its calibration-set nonconformity scores
        are mildly optimistic (most of all for Isotonic, which is
        non-parametric and can nearly interpolate the points it was fit on).
        In practice this is a common, low-cost simplification -- Platt and
        Temperature have too little capacity to overfit meaningfully, and by
        the time Isotonic is allowed at all it has cleared the Advisor's
        1000+ calibration-sample bar, which limits the damage. Treat
        calibrated-method coverage numbers as a good estimate, not a
        certificate; "Uncalibrated" is the one with the clean guarantee.

        Returns a dict keyed by method display name (including
        "Uncalibrated"), each holding the conformal summary: threshold(s),
        coverage, average set size, and per-class coverage.
        """
        out: Dict[str, dict] = {}
        for name in [UNCALIBRATED_NAME] + list(self.calibrators):
            if name == UNCALIBRATED_NAME:
                p_ca = self.raw_prob_calib
                p_te = self.raw_prob_test
            else:
                calibrator = self.calibrators[name]
                p_ca = np.asarray(calibrator.transform(self.raw_prob_calib), dtype=float)
                p_te = self.calibrated_prob_test[name]
            out[name] = conformal_summary(
                p_ca, self.y_calib, p_te, self.y_test, alpha=alpha, method=method, mondrian=mondrian
            )
        key = f"{method}_{'mondrian' if mondrian else 'marginal'}"
        self.conformal[key] = out
        return out


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #

def three_way_split(
    X, y, test_size: float = 0.2, calib_size: float = 0.2, random_state: int = 42
):
    """train / calibration / test, stratified.

    ``calib_size`` is a fraction of the *whole* dataset, not of the remainder,
    so the three fractions add to 1 as a reader would expect.
    """
    if not 0 < test_size < 1 or not 0 < calib_size < 1:
        raise ValueError("test_size and calib_size must each be in (0, 1).")
    if test_size + calib_size >= 1:
        raise ValueError("test_size + calib_size must leave room for a training set.")

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    calib_fraction_of_rest = calib_size / (1.0 - test_size)
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_rest,
        y_rest,
        test_size=calib_fraction_of_rest,
        random_state=random_state,
        stratify=y_rest,
    )
    return X_train, X_calib, X_test, y_train, y_calib, y_test


def run_pipeline(
    X,
    y,
    model_name: str = "random_forest",
    methods: Sequence[str] = DEFAULT_METHODS,
    *,
    test_size: float = 0.2,
    calib_size: float = 0.2,
    random_state: int = 42,
    n_bins: int = 10,
) -> PipelineResult:
    """Train, calibrate, and evaluate -- all metrics on an untouched test set."""
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model {model_name!r}. "
            f"Available: {', '.join(sorted(AVAILABLE_MODELS))}"
        )
    X = pd.DataFrame(X)
    y = pd.Series(np.asarray(y).ravel()).astype(int)

    Xtr, Xca, Xte, ytr, yca, yte = three_way_split(
        X, y, test_size=test_size, calib_size=calib_size, random_state=random_state
    )

    model = AVAILABLE_MODELS[model_name](random_state)
    model.fit(Xtr, ytr)

    p_tr = model.predict_proba(Xtr)[:, 1]
    p_ca = model.predict_proba(Xca)[:, 1]
    p_te = model.predict_proba(Xte)[:, 1]

    result = PipelineResult(
        model=model,
        model_name=model_name,
        feature_names=list(X.columns),
        y_train=np.asarray(ytr),
        y_calib=np.asarray(yca),
        y_test=np.asarray(yte),
        raw_prob_train=p_tr,
        raw_prob_calib=p_ca,
        raw_prob_test=p_te,
        calib_set_size=int(len(yca)),
        n_bins=n_bins,
    )

    baseline = calibration_report(result.y_test, p_te, n_bins=n_bins)
    baseline["method"] = UNCALIBRATED_NAME
    result.reports.append(baseline)

    for key in methods:
        key = str(key).lower()
        display = DISPLAY_NAMES.get(key, key.title())
        # Calibrators are fit on the calibration set only -- never on train
        # (the model has memorised it) and never on test (that would leak).
        calibrator = fit_calibrator(key, p_ca, result.y_calib)
        p_cal_te = np.asarray(calibrator.transform(p_te), dtype=float)
        result.calibrators[display] = calibrator
        result.calibrated_prob_test[display] = p_cal_te
        rep = calibration_report(result.y_test, p_cal_te, n_bins=n_bins)
        rep["method"] = display
        if key == "temperature":
            rep["temperature"] = float(getattr(calibrator, "temperature_", float("nan")))
        result.reports.append(rep)

    # method first, for readable tables
    result.reports = [
        {"method": r.pop("method"), **r} for r in result.reports
    ]
    return result


def run_leaderboard(
    X,
    y,
    model_names: Optional[Sequence[str]] = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    **kwargs,
) -> List[dict]:
    """Run the pipeline across several models; rows sorted by best ECE-after."""
    model_names = list(model_names or AVAILABLE_MODELS)
    rows = []
    for name in model_names:
        res = run_pipeline(X, y, model_name=name, methods=methods, **kwargs)
        base = res.report_by_name(UNCALIBRATED_NAME)
        # Route the choice through the Advisor rather than taking min(ECE)
        # directly, so the leaderboard cannot crown a method the Advisor would
        # refuse to recommend on safety grounds. Without this the two
        # interfaces disagree: the leaderboard would name a method with a
        # catastrophic MCE as "best" while the single-model view rejected it.
        from .advisor import recommend_calibration_method

        advice = recommend_calibration_method(res.reports, res.calib_set_size)
        best = res.report_by_name(advice.recommended)
        cal_reports = [r for r in res.reports if r["method"] != UNCALIBRATED_NAME]
        raw_best = min(cal_reports, key=lambda r: r["ece"]) if cal_reports else base
        rows.append(
            {
                "model": name,
                "auc": base["auc"],
                "accuracy": base["accuracy"],
                "ece_before": base["ece"],
                "mce_before": base["mce"],
                "brier_before": base["brier"],
                "best_method": best["method"],
                "ece_after": best["ece"],
                "mce_after": best["mce"],
                "brier_after": best["brier"],
                "ece_improvement": (
                    (base["ece"] - best["ece"]) / base["ece"] if base["ece"] else 0.0
                ),
                # What plain min(ECE) would have picked, so the cost of the
                # safety rules is visible rather than hidden.
                "lowest_ece_method": raw_best["method"],
                "lowest_ece": raw_best["ece"],
                "advisor_overrode_lowest_ece": raw_best["method"] != best["method"],
            }
        )
    return sorted(rows, key=lambda r: r["ece_after"])
