"""End-to-end demo, driven entirely through the public API.

    python examples/demo.py                 # synthetic dataset
    python examples/demo.py breast_cancer   # UCI Breast Cancer Wisconsin
"""

import os
import sys

# Run straight from a clone without installing the package first.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration_framework.health_report import (  # noqa: E402
    full_health_summary,
    render_full_summary,
)
from calibration_framework.pipeline import (
    load_breast_cancer_dataset,
    make_synthetic_dataset,
    run_leaderboard,
    run_pipeline,
)
from calibration_framework.report_export import export_csv, export_pdf
from calibration_framework.visualization import save_all_figures

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main(which="synthetic"):
    if which == "breast_cancer":
        X, y = load_breast_cancer_dataset()
        name = "Breast Cancer Wisconsin (UCI)"
    else:
        X, y = make_synthetic_dataset(n_samples=5000, random_state=42)
        name = "synthetic"

    outdir = os.path.join(OUT, which)
    print(f"Dataset: {name}  ({X.shape[0]} rows x {X.shape[1]} features)\n")

    result = run_pipeline(X, y, model_name="random_forest")
    print(f"Split: train {len(result.y_train)} / calib {len(result.y_calib)} "
          f"/ test {len(result.y_test)}")
    print("All metrics below are on the test set, which no calibrator ever saw.\n")

    summary = full_health_summary(
        result.reports, result.calib_set_size, n_test=len(result.y_test)
    )
    print(render_full_summary(summary))

    figs = save_all_figures(result, outdir)
    csv_path = export_csv(result, os.path.join(outdir, "metrics.csv"))
    pdf_path = export_pdf(
        result, os.path.join(outdir, "calibration_report.pdf"),
        dataset_name=name, figure_paths=figs,
    )

    print("\n" + "-" * 52)
    print("MODEL LEADERBOARD (ranked by ECE after the best fix)\n")
    for row in run_leaderboard(X, y):
        print(f"  {row['model']:<22} AUC {row['auc']:.4f}  "
              f"ECE {row['ece_before']:.4f} -> {row['ece_after']:.4f}  "
              f"via {row['best_method']}")

    print(f"\nWrote {csv_path}")
    print(f"Wrote {pdf_path}")
    for p in figs.values():
        print(f"Wrote {p}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
