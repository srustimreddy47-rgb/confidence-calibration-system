import json
import os

import pandas as pd
import pytest
from click.testing import CliRunner

from calibration_framework.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def tiny_csv(tmp_path):
    from calibration_framework.pipeline import make_synthetic_dataset

    X, y = make_synthetic_dataset(n_samples=800, random_state=2)
    df = X.copy()
    df["target"] = y.values
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_help_lists_both_commands(runner):
    res = runner.invoke(cli, ["--help"])
    assert res.exit_code == 0
    assert "run" in res.output and "leaderboard" in res.output


def test_version(runner):
    res = runner.invoke(cli, ["--version"])
    assert res.exit_code == 0


def test_run_on_synthetic(runner, tmp_path):
    res = runner.invoke(cli, [
        "run", "--n-samples", "800", "--model", "logistic_regression",
        "--methods", "platt", "--output-dir", str(tmp_path), "--no-pdf", "--no-plots",
    ])
    assert res.exit_code == 0, res.output
    assert "ADVISOR RECOMMENDS" in res.output
    assert os.path.exists(tmp_path / "metrics.csv")


def test_run_writes_pdf_and_figures(runner, tmp_path):
    res = runner.invoke(cli, [
        "run", "--n-samples", "600", "--model", "logistic_regression",
        "--methods", "platt", "--output-dir", str(tmp_path),
    ])
    assert res.exit_code == 0, res.output
    assert os.path.exists(tmp_path / "calibration_report.pdf")
    assert os.path.exists(tmp_path / "reliability_uncalibrated.png")


def test_run_json_output_is_parseable(runner, tmp_path):
    res = runner.invoke(cli, [
        "run", "--n-samples", "600", "--methods", "platt",
        "--model", "logistic_regression", "--output-dir", str(tmp_path),
        "--no-pdf", "--no-plots", "--json-out",
    ])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["model"] == "logistic_regression"
    assert payload["summary"]["advisor"]["recommended"]


def test_run_on_a_csv(runner, tiny_csv, tmp_path):
    res = runner.invoke(cli, [
        "run", "--csv", tiny_csv, "--target", "target",
        "--model", "logistic_regression", "--methods", "platt",
        "--output-dir", str(tmp_path), "--no-pdf", "--no-plots",
    ])
    assert res.exit_code == 0, res.output


def test_csv_without_target_is_a_usage_error(runner, tiny_csv, tmp_path):
    res = runner.invoke(cli, ["run", "--csv", tiny_csv, "--output-dir", str(tmp_path)])
    assert res.exit_code != 0
    assert "--target" in res.output


def test_run_on_breast_cancer(runner, tmp_path):
    res = runner.invoke(cli, [
        "run", "--dataset", "breast_cancer", "--model", "logistic_regression",
        "--methods", "platt", "--output-dir", str(tmp_path), "--no-pdf", "--no-plots",
    ])
    assert res.exit_code == 0, res.output
    assert "Breast Cancer" in res.output


def test_invalid_model_is_rejected(runner, tmp_path):
    res = runner.invoke(cli, ["run", "--model", "svm", "--output-dir", str(tmp_path)])
    assert res.exit_code != 0


def test_leaderboard_writes_a_csv(runner, tmp_path):
    res = runner.invoke(cli, [
        "leaderboard", "--n-samples", "600",
        "--models", "logistic_regression,random_forest",
        "--methods", "platt", "--output-dir", str(tmp_path),
    ])
    assert res.exit_code == 0, res.output
    out = tmp_path / "leaderboard.csv"
    assert out.exists()
    df = pd.read_csv(out)
    assert len(df) == 2
    assert df["ece_after"].is_monotonic_increasing


def test_multiclass_target_is_refused_with_a_clean_message(runner, tmp_path):
    """Binary-only is a design limit; the user should read why, not a traceback."""
    path = tmp_path / "three.csv"
    pd.DataFrame({"x": range(60), "y": ["a", "b", "c"] * 20}).to_csv(path, index=False)
    res = runner.invoke(cli, ["run", "--csv", str(path), "--target", "y", "--no-pdf", "--no-plots"])
    assert res.exit_code != 0
    assert "binary-classification only" in res.output
    assert "Traceback" not in res.output
    assert isinstance(res.exception, SystemExit)  # a handled error, not a crash


def test_missing_csv_is_refused_with_a_clean_message(runner, tmp_path):
    res = runner.invoke(cli, ["run", "--csv", str(tmp_path / "nope.csv"), "--target", "y"])
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert isinstance(res.exception, SystemExit)
