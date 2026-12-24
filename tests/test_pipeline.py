import numpy as np
import pandas as pd
import pytest

from calibration_framework.pipeline import (
    AVAILABLE_MODELS,
    UNCALIBRATED_NAME,
    load_breast_cancer_dataset,
    load_csv_dataset,
    make_synthetic_dataset,
    prepare_frame,
    run_leaderboard,
    run_pipeline,
    three_way_split,
)


@pytest.fixture(scope="module")
def small():
    return make_synthetic_dataset(n_samples=1500, random_state=7)


# --------------------------------------------------------------------------- #
# Splitting -- the project's headline methodological claim
# --------------------------------------------------------------------------- #

def test_three_way_split_sizes_add_up(small):
    X, y = small
    Xtr, Xca, Xte, ytr, yca, yte = three_way_split(X, y, test_size=0.2, calib_size=0.2)
    assert len(Xtr) + len(Xca) + len(Xte) == len(X)
    assert len(Xte) == pytest.approx(0.2 * len(X), abs=2)
    assert len(Xca) == pytest.approx(0.2 * len(X), abs=2)


def test_three_way_split_is_disjoint(small):
    X, y = small
    Xtr, Xca, Xte, *_ = three_way_split(X, y)
    itr, ica, ite = set(Xtr.index), set(Xca.index), set(Xte.index)
    assert not (itr & ica) and not (itr & ite) and not (ica & ite)


def test_three_way_split_preserves_class_balance(small):
    X, y = small
    _, _, _, ytr, yca, yte = three_way_split(X, y)
    base = y.mean()
    for part in (ytr, yca, yte):
        assert part.mean() == pytest.approx(base, abs=0.03)


@pytest.mark.parametrize("test_size,calib_size", [(0.6, 0.5), (0.0, 0.2), (0.2, 1.0)])
def test_invalid_split_fractions_raise(small, test_size, calib_size):
    X, y = small
    with pytest.raises(ValueError):
        three_way_split(X, y, test_size=test_size, calib_size=calib_size)


# --------------------------------------------------------------------------- #
# run_pipeline
# --------------------------------------------------------------------------- #

def test_pipeline_reports_baseline_plus_each_method(small):
    X, y = small
    r = run_pipeline(X, y, "logistic_regression", methods=["platt", "temperature"])
    assert [rep["method"] for rep in r.reports] == [
        UNCALIBRATED_NAME, "Platt Scaling", "Temperature Scaling",
    ]


def test_pipeline_test_set_is_untouched_by_calibrators(small):
    X, y = small
    r = run_pipeline(X, y, "logistic_regression", methods=["platt"])
    # The calibrator was fit on the calibration split only.
    assert r.calib_set_size == len(r.y_calib)
    assert len(r.y_test) + len(r.y_calib) + len(r.y_train) == len(y)


def test_pipeline_is_deterministic(small):
    X, y = small
    a = run_pipeline(X, y, "logistic_regression", methods=["platt"], random_state=3)
    b = run_pipeline(X, y, "logistic_regression", methods=["platt"], random_state=3)
    assert a.report_by_name("Platt Scaling")["ece"] == pytest.approx(
        b.report_by_name("Platt Scaling")["ece"]
    )


def test_calibration_improves_ece_on_a_random_forest(small):
    X, y = small
    r = run_pipeline(X, y, "random_forest", methods=["platt", "isotonic", "temperature"])
    base = r.report_by_name(UNCALIBRATED_NAME)["ece"]
    best = min(rep["ece"] for rep in r.reports if rep["method"] != UNCALIBRATED_NAME)
    assert best < base


def test_get_probs_accepts_display_and_short_names(small):
    X, y = small
    r = run_pipeline(X, y, "logistic_regression", methods=["platt"])
    assert np.allclose(r.get_probs("Platt Scaling"), r.get_probs("platt"))
    assert np.allclose(r.get_probs(UNCALIBRATED_NAME), r.raw_prob_test)


def test_get_probs_rejects_unknown_method(small):
    X, y = small
    r = run_pipeline(X, y, "logistic_regression", methods=["platt"])
    with pytest.raises(KeyError):
        r.get_probs("nope")


def test_temperature_value_is_recorded(small):
    X, y = small
    r = run_pipeline(X, y, "random_forest", methods=["temperature"])
    assert "temperature" in r.report_by_name("Temperature Scaling")


def test_unknown_model_raises(small):
    X, y = small
    with pytest.raises(ValueError, match="Unknown model"):
        run_pipeline(X, y, "svm")


@pytest.mark.parametrize("model", sorted(AVAILABLE_MODELS))
def test_every_model_runs(small, model):
    X, y = small
    r = run_pipeline(X, y, model, methods=["platt"])
    assert np.isfinite(r.report_by_name(UNCALIBRATED_NAME)["ece"])


# --------------------------------------------------------------------------- #
# Conformal prediction integration
# --------------------------------------------------------------------------- #

def test_run_conformal_covers_every_method(small):
    X, y = small
    r = run_pipeline(X, y, "random_forest", methods=["platt", "isotonic"])
    out = r.run_conformal(alpha=0.10)
    assert set(out) == {UNCALIBRATED_NAME, "Platt Scaling", "Isotonic Regression"}
    for summary in out.values():
        assert 0.0 <= summary["evaluation"]["coverage"] <= 1.0
        assert summary["target_coverage"] == pytest.approx(0.90)


def test_run_conformal_uses_the_real_test_and_calib_split(small):
    """Coverage must be evaluated on the untouched test set, same discipline
    as every other metric in this project -- not on data the calibrator or
    conformal threshold ever saw."""
    X, y = small
    r = run_pipeline(X, y, "logistic_regression", methods=["platt"])
    out = r.run_conformal(alpha=0.10)
    assert out["Uncalibrated"]["evaluation"]["n"] == len(r.y_test)


def test_run_conformal_stores_results_on_the_pipeline_result(small):
    X, y = small
    r = run_pipeline(X, y, "random_forest", methods=["platt"])
    r.run_conformal(alpha=0.10, method="lac", mondrian=False)
    r.run_conformal(alpha=0.10, method="lac", mondrian=True)
    assert "lac_marginal" in r.conformal
    assert "lac_mondrian" in r.conformal


def test_run_conformal_mondrian_reports_per_class_thresholds(small):
    X, y = small
    r = run_pipeline(X, y, "random_forest", methods=["platt"])
    out = r.run_conformal(alpha=0.10, mondrian=True)
    assert set(out["Uncalibrated"]["qhat_by_class"].keys()) == {0, 1}


# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #

def test_leaderboard_is_sorted_by_ece_after(small):
    X, y = small
    rows = run_leaderboard(X, y, ["logistic_regression", "random_forest"], ["platt"])
    assert [r["ece_after"] for r in rows] == sorted(r["ece_after"] for r in rows)
    assert {r["model"] for r in rows} == {"logistic_regression", "random_forest"}


# --------------------------------------------------------------------------- #
# Data loading and messy-CSV handling
# --------------------------------------------------------------------------- #

def test_prepare_frame_coerces_a_two_valued_string_target():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "label": ["yes", "no", "yes", "no"]})
    X, y = prepare_frame(df, "label")
    assert set(y.unique()) == {0, 1}
    assert list(X.columns) == ["a"]


def test_prepare_frame_one_hot_encodes_categoricals():
    df = pd.DataFrame({
        "colour": ["red", "blue", "red", "green"],
        "n": [1.0, 2.0, 3.0, 4.0],
        "y": [0, 1, 0, 1],
    })
    X, _ = prepare_frame(df, "y")
    assert "colour" not in X.columns
    assert any(c.startswith("colour_") for c in X.columns)
    assert X.dtypes.apply(lambda d: np.issubdtype(d, np.number)).all()


def test_prepare_frame_fills_numeric_nans_with_median():
    df = pd.DataFrame({"a": [1.0, 3.0, np.nan, 5.0], "y": [0, 1, 0, 1]})
    X, _ = prepare_frame(df, "y")
    assert not X.isna().any().any()
    assert X["a"].iloc[2] == pytest.approx(3.0)  # median of 1, 3, 5


def test_prepare_frame_rejects_multiclass_targets():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [0, 1, 2]})
    with pytest.raises(ValueError, match="binary"):
        prepare_frame(df, "y")


def test_prepare_frame_drops_rows_with_missing_target():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [0, 1, np.nan]})
    X, y = prepare_frame(df, "y")
    assert len(y) == 2


def test_load_csv_dataset_round_trip(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "x", "y"], "t": [0, 1, 0, 1]})
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    X, y = load_csv_dataset(str(path), "t")
    assert len(X) == 4 and set(y.unique()) == {0, 1}


def test_load_csv_dataset_reports_a_missing_target_column(tmp_path):
    path = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2], "t": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not found"):
        load_csv_dataset(str(path), "missing")


def test_breast_cancer_loads_as_binary():
    X, y = load_breast_cancer_dataset()
    assert X.shape == (569, 30)
    assert set(y.unique()) == {0, 1}


def test_synthetic_dataset_shape_and_balance():
    X, y = make_synthetic_dataset(n_samples=800, random_state=1)
    assert X.shape[0] == 800
    assert 0.1 < y.mean() < 0.9
