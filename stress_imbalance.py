"""Stress-test the pipeline at fraud-like class imbalance.

Real fraud data is extremely imbalanced (the public ULB credit-card fraud data is
roughly 0.17% positive). This script generates synthetic data at four target
positive rates and shows where calibration metrics stay trustworthy and where
they break.

Note: ``make_classification(flip_y=0.01)`` randomly flips 1% of labels, which
pushes the *realised* positive rate above the requested one (the rarest case
lands near 0.7%, not 0.17%). The script prints the realised rate for every case,
and that printed number is the one to quote.

Run:  python stress_imbalance.py      (takes a few minutes; trains 4 random forests)
"""
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from calibration_framework.health_report import full_health_summary
from calibration_framework.pipeline import run_pipeline

CASES = [
    ("moderate   (target 10% positive)", 20000, 0.10),
    ("imbalanced (target 2% positive)", 40000, 0.02),
    ("fraud-like (target 0.5% positive)", 60000, 0.005),
    ("extreme    (target 0.17% positive)", 80000, 0.0017),
]


def make(n, pos_rate, seed=42):
    X, y = make_classification(
        n_samples=n, n_features=28, n_informative=10, n_redundant=5,
        n_clusters_per_class=2, weights=[1 - pos_rate, pos_rate],
        flip_y=0.01, class_sep=1.2, random_state=seed,
    )
    return pd.DataFrame(X, columns=[f"V{i}" for i in range(X.shape[1])]), pd.Series(y)


for label, n, rate in CASES:
    print("=" * 70)
    print(f"{label}   n={n:,}")
    X, y = make(n, rate)
    n_pos = int(y.sum())
    print(f"  realised positives: {n_pos} ({y.mean():.2%})")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_pipeline(X, y, "random_forest",
                             methods=["platt", "isotonic", "temperature"])
        n_pos_test = int(np.sum(r.y_test))
        print(f"  test set: {len(r.y_test):,} rows, {n_pos_test} positives")
        s = full_health_summary(r.reports, r.calib_set_size,
                                n_test=len(r.y_test))
        print()
        for rep in r.reports:
            print(f"    {rep['method']:<22} ECE {rep['ece']:.5f}  "
                  f"MCE {rep['mce']:.4f}  Brier {rep['brier']:.5f}  "
                  f"AUC {rep['auc']:.4f}  res {rep['resolution']:.5f}  "
                  f"res_ratio {rep['resolution_ratio']:.2%}")
        adv = s["advisor"]
        print(f"\n    ADVISOR -> {adv['recommended']}")
        for w in adv["warnings"]:
            print(f"      ! {w}")
        for c in s["caveats"]:
            print(f"      NOTE: {c}")
    except Exception:
        print("  *** CRASHED ***")
        traceback.print_exc()
    print()
