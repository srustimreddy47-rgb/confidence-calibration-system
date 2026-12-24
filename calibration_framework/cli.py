"""Command-line interface: ``calib-framework run`` and ``calib-framework leaderboard``."""

from __future__ import annotations

import json
import os
import sys

import click

from . import __version__
from .health_report import full_health_summary, render_full_summary
from .methods import available_methods
from .narrative import DOMAINS, generate_narrative
from .conformal import render_conformal_table
from .pipeline import (
    AVAILABLE_MODELS,
    DEFAULT_METHODS,
    load_breast_cancer_dataset,
    load_csv_dataset,
    make_synthetic_dataset,
    run_leaderboard,
    run_pipeline,
)
from .report_export import export_csv, export_pdf
from .visualization import save_all_figures


def _load(csv, target, dataset, n_samples, seed):
    if csv:
        if not target:
            raise click.UsageError("--target is required when --csv is given.")
        try:
            X, y = load_csv_dataset(csv, target)
        except (ValueError, KeyError, OSError) as exc:
            # A bad file or target is a user error: report it, do not dump a traceback.
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise click.ClickException(msg) from exc
        return X, y, os.path.basename(csv)
    if dataset == "breast_cancer":
        X, y = load_breast_cancer_dataset()
        return X, y, "Breast Cancer Wisconsin (UCI)"
    X, y = make_synthetic_dataset(n_samples=n_samples, random_state=seed)
    return X, y, "synthetic"


@click.group()
@click.version_option(__version__, prog_name="calib-framework")
def cli():
    """Measure, fix, and prove confidence calibration for binary classifiers."""


@cli.command()
@click.option("--csv", type=click.Path(exists=True, dir_okay=False), help="Input CSV.")
@click.option("--target", help="Target column name (required with --csv).")
@click.option(
    "--dataset",
    type=click.Choice(["synthetic", "breast_cancer"]),
    default="synthetic",
    show_default=True,
    help="Built-in dataset to use when --csv is not given.",
)
@click.option("--n-samples", default=5000, show_default=True, type=int)
@click.option(
    "--model",
    type=click.Choice(sorted(AVAILABLE_MODELS)),
    default="random_forest",
    show_default=True,
)
@click.option(
    "--methods",
    default=",".join(DEFAULT_METHODS),
    show_default=True,
    help=f"Comma-separated. Available: {', '.join(available_methods())}",
)
@click.option("--output-dir", type=click.Path(file_okay=False), default="./results", show_default=True)
@click.option("--n-bins", default=10, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--no-plots", is_flag=True, help="Skip figure generation.")
@click.option("--no-pdf", is_flag=True, help="Skip the PDF report.")
@click.option("--json-out", is_flag=True, help="Print machine-readable JSON instead of a table.")
@click.option("--narrative", is_flag=True, help="Also write a plain-English executive summary.")
@click.option("--domain", type=click.Choice(sorted(DOMAINS)), default="general", show_default=True,
              help="Frames the narrative for this audience.")
@click.option("--conformal", is_flag=True, help="Also compute conformal prediction sets.")
@click.option("--conformal-alpha", default=0.10, show_default=True, type=float,
              help="Miss rate for conformal prediction sets (0.10 = 90% target coverage).")
@click.option("--conformal-method", type=click.Choice(["lac", "aps"]), default="lac",
              show_default=True, help="Nonconformity score: lac (tightest sets) or aps (adaptive).")
@click.option("--conformal-mondrian", is_flag=True,
              help="Class-conditional thresholds instead of one marginal threshold -- "
                   "use on imbalanced data to check per-class coverage.")
def run(csv, target, dataset, n_samples, model, methods, output_dir, n_bins, seed, no_plots, no_pdf,
        json_out, narrative, domain, conformal, conformal_alpha, conformal_method, conformal_mondrian):
    """Train, calibrate and evaluate a single model."""
    method_list = [m.strip() for m in methods.split(",") if m.strip()]
    X, y, name = _load(csv, target, dataset, n_samples, seed)

    if not json_out:
        click.echo(f"Dataset : {name}  ({X.shape[0]} rows x {X.shape[1]} features)")
        click.echo(f"Model   : {model}")
        click.echo(f"Methods : {', '.join(method_list)}\n")

    result = run_pipeline(
        X, y, model_name=model, methods=method_list, random_state=seed, n_bins=n_bins
    )
    summary = full_health_summary(
        result.reports, result.calib_set_size, n_test=len(result.y_test), n_bins=n_bins
    )

    os.makedirs(output_dir, exist_ok=True)
    csv_path = export_csv(result, os.path.join(output_dir, "metrics.csv"))
    figs = {} if no_plots else save_all_figures(result, output_dir, n_bins=n_bins)
    pdf_path = None
    if not no_pdf:
        pdf_path = export_pdf(
            result,
            os.path.join(output_dir, "calibration_report.pdf"),
            dataset_name=name,
            figure_paths=figs,
        )

    story = None
    if narrative:
        story = generate_narrative(summary, dataset_name=name, domain=domain)

    conformal_out = None
    if conformal:
        conformal_out = result.run_conformal(
            alpha=conformal_alpha, method=conformal_method, mondrian=conformal_mondrian
        )

    if json_out:
        click.echo(json.dumps({
            "dataset": name,
            "model": model,
            "reports": result.reports,
            "summary": summary,
            "narrative": story.to_dict() if story else None,
            "conformal": conformal_out,
            "artifacts": {"csv": csv_path, "pdf": pdf_path, "figures": figs},
        }, indent=2, default=float))
        return

    click.echo(render_full_summary(summary))
    if story is not None:
        click.echo("")
        click.echo("-" * 52)
        click.echo("EXECUTIVE SUMMARY" + ("" if story.is_generated else "  (deterministic fallback)"))
        click.echo("")
        click.echo(story.text)
        if story.error:
            click.echo("")
            click.echo(f"  [no model used: {story.error}]")
    if conformal_out is not None:
        click.echo("")
        click.echo(render_conformal_table(conformal_out))
    click.echo("")
    click.echo(f"Wrote metrics -> {csv_path}")
    if pdf_path:
        click.echo(f"Wrote report  -> {pdf_path}")
    for p in figs.values():
        click.echo(f"Wrote figure  -> {p}")


@cli.command()
@click.option("--csv", type=click.Path(exists=True, dir_okay=False))
@click.option("--target")
@click.option(
    "--dataset",
    type=click.Choice(["synthetic", "breast_cancer"]),
    default="synthetic",
    show_default=True,
)
@click.option("--n-samples", default=5000, show_default=True, type=int)
@click.option("--models", default=",".join(sorted(AVAILABLE_MODELS)), show_default=True)
@click.option("--methods", default=",".join(DEFAULT_METHODS), show_default=True)
@click.option("--output-dir", type=click.Path(file_okay=False), default="./results", show_default=True)
@click.option("--seed", default=42, show_default=True, type=int)
def leaderboard(csv, target, dataset, n_samples, models, methods, output_dir, seed):
    """Compare every model, ranked by calibration after the best fix."""
    import pandas as pd

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    method_list = [m.strip() for m in methods.split(",") if m.strip()]
    X, y, name = _load(csv, target, dataset, n_samples, seed)

    click.echo(f"Dataset : {name}  ({X.shape[0]} rows x {X.shape[1]} features)")
    click.echo(f"Models  : {', '.join(model_list)}\n")

    rows = run_leaderboard(X, y, model_list, method_list, random_state=seed)
    df = pd.DataFrame(rows)
    show = ["model", "auc", "ece_before", "ece_after", "best_method", "mce_after", "ece_improvement"]
    with pd.option_context("display.width", 160, "display.max_columns", 50):
        click.echo(df[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "leaderboard.csv")
    df.to_csv(out, index=False)
    click.echo(f"\nWrote leaderboard -> {out}")


def main(argv=None):  # pragma: no cover
    return cli.main(args=argv if argv is not None else sys.argv[1:], standalone_mode=True)


if __name__ == "__main__":  # pragma: no cover
    main()
