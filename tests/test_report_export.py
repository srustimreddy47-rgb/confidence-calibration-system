import os

import pandas as pd
import pytest

from calibration_framework.pipeline import make_synthetic_dataset, run_pipeline
from calibration_framework.report_export import export_csv, export_pdf
from calibration_framework.visualization import (
    plot_before_after,
    plot_confidence_histogram,
    plot_metric_comparison,
    plot_reliability_diagram,
    save_all_figures,
)


@pytest.fixture(scope="module")
def result():
    X, y = make_synthetic_dataset(n_samples=1200, random_state=5)
    return run_pipeline(X, y, "logistic_regression", methods=["platt", "isotonic"])


def test_export_csv_has_a_row_per_method(result, tmp_path):
    path = export_csv(result, str(tmp_path / "m.csv"))
    df = pd.read_csv(path)
    assert len(df) == len(result.reports)
    assert list(df.columns)[0] == "method"
    assert {"ece", "mce", "brier"}.issubset(df.columns)


def test_export_csv_creates_missing_directories(result, tmp_path):
    path = export_csv(result, str(tmp_path / "deep" / "nested" / "m.csv"))
    assert os.path.exists(path)


def test_export_pdf_produces_a_real_pdf(result, tmp_path):
    path = export_pdf(result, str(tmp_path / "r.pdf"), dataset_name="test")
    assert os.path.exists(path)
    assert os.path.getsize(path) > 3000
    with open(path, "rb") as fh:
        assert fh.read(5) == b"%PDF-"


def test_export_pdf_embeds_figures(result, tmp_path):
    figs = save_all_figures(result, str(tmp_path / "figs"))
    plain = export_pdf(result, str(tmp_path / "plain.pdf"))
    withfigs = export_pdf(result, str(tmp_path / "figs.pdf"), figure_paths=figs)
    assert os.path.getsize(withfigs) > os.path.getsize(plain)


def test_export_pdf_survives_markup_in_text(result, tmp_path):
    # Advisor text is escaped before it reaches reportlab's mini-HTML parser.
    path = export_pdf(result, str(tmp_path / "x.pdf"), dataset_name="<b>a & b</b>")
    assert os.path.exists(path)


def test_save_all_figures_writes_one_png_per_method(result, tmp_path):
    paths = save_all_figures(result, str(tmp_path))
    assert "reliability_uncalibrated" in paths
    assert "reliability_platt_scaling" in paths
    assert "confidence_histogram" in paths
    assert "metric_comparison" in paths
    for p in paths.values():
        assert os.path.getsize(p) > 1000


def test_plot_helpers_return_figures(result):
    import matplotlib.pyplot as plt

    for fig in (
        plot_reliability_diagram(result.y_test, result.raw_prob_test),
        plot_confidence_histogram(result.y_test, result.raw_prob_test),
        plot_metric_comparison(result.reports),
        plot_before_after(result.y_test, result.raw_prob_test, result.get_probs("platt")),
    ):
        assert fig is not None
        plt.close(fig)


def test_reliability_diagram_handles_empty_bins(result):
    import matplotlib.pyplot as plt
    import numpy as np

    y = np.array([0, 1, 0, 1])
    p = np.array([0.01, 0.99, 0.02, 0.98])  # eight of ten bins are empty
    fig = plot_reliability_diagram(y, p, n_bins=10)
    assert fig is not None
    plt.close(fig)
