"""Matplotlib figures: reliability diagrams, confidence histograms, comparisons."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import (  # noqa: E402
    equal_width_bins,
    expected_calibration_error,
    maximum_calibration_error,
)

_OK = "#2b7a78"
_BAD = "#c1443c"
_GREY = "#8a8f98"


def plot_reliability_diagram(
    y_true,
    y_prob,
    n_bins: int = 10,
    title: str = "Reliability Diagram",
    ax=None,
    show_gap: bool = True,
):
    """The core picture: predicted confidence (x) vs observed accuracy (y).

    Perfect calibration is the diagonal. Bars below it mean overconfidence.
    Bar width is fixed; the histogram underneath shows how many samples actually
    fall in each bin, which is what stops a two-sample bin from looking as
    important as a two-thousand-sample one.
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.2, 5.6))
    else:
        fig = ax.figure

    bins = equal_width_bins(y_true, y_prob, n_bins)
    centres = [(b.lower + b.upper) / 2 for b in bins]
    width = 1.0 / n_bins
    accs = [b.mean_accuracy if b.count else 0.0 for b in bins]
    counts = np.array([b.count for b in bins], dtype=float)

    ax.plot([0, 1], [0, 1], "--", color=_GREY, lw=1.4, label="Perfect calibration", zorder=1)
    colors = [
        _BAD if (b.count and b.abs_gap > 0.1) else _OK for b in bins
    ]
    ax.bar(
        centres, accs, width=width * 0.92, color=colors, alpha=0.85,
        edgecolor="white", lw=0.8, label="Observed accuracy", zorder=2,
    )
    if show_gap:
        for b, c, a in zip(bins, centres, accs):
            if not b.count:
                continue
            ax.plot([c, c], [a, b.mean_confidence], color="#333", lw=1.0, alpha=0.55, zorder=3)

    # sample-count histogram along the bottom
    if counts.sum() > 0:
        scaled = 0.16 * counts / counts.max()
        ax.bar(
            centres, scaled, width=width * 0.92, bottom=0.0,
            color="#1b1b1b", alpha=0.16, zorder=0,
        )

    ece = expected_calibration_error(y_true, y_prob, n_bins)
    mce = maximum_calibration_error(y_true, y_prob, n_bins)
    ax.text(
        0.03, 0.95, f"ECE  {ece:.4f}\nMCE  {mce:.4f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=10,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#d0d0d0", alpha=0.92),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.grid(alpha=0.18, lw=0.7)
    if created:
        fig.tight_layout()
    return fig


def plot_confidence_histogram(
    y_true, y_prob, n_bins: int = 20, title: str = "Confidence Distribution", ax=None
):
    """Where the model's probabilities actually pile up, split by true outcome."""
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
    else:
        fig = ax.figure

    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    ax.hist(
        y_prob[y_true == 0], bins=edges, alpha=0.62, color=_GREY,
        label="True negatives (y=0)", edgecolor="white", lw=0.5,
    )
    ax.hist(
        y_prob[y_true == 1], bins=edges, alpha=0.72, color=_OK,
        label="True positives (y=1)", edgecolor="white", lw=0.5,
    )
    ax.set_xlabel("Predicted probability of the positive class")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.18, lw=0.7, axis="y")
    if created:
        fig.tight_layout()
    return fig


def plot_metric_comparison(
    reports: List[dict], metrics: Sequence[str] = ("ece", "mce", "brier"),
    title: str = "Calibration Methods Compared", ax=None,
):
    """Grouped bars, one cluster per metric, one bar per method. Lower is better."""
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
    else:
        fig = ax.figure

    names = [r["method"] for r in reports]
    n_m = len(metrics)
    n_s = len(names)
    x = np.arange(n_m, dtype=float)
    width = 0.8 / max(n_s, 1)
    cmap = plt.get_cmap("tab10")

    for i, (name, rep) in enumerate(zip(names, reports)):
        vals = [float(rep.get(m, np.nan)) for m in metrics]
        offset = (i - (n_s - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width * 0.94, label=name, color=cmap(i % 10))
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylabel("Value (lower is better)")
    ax.set_title(title)
    ax.legend(fontsize=8.5, ncol=min(n_s, 4))
    ax.grid(alpha=0.18, lw=0.7, axis="y")
    ax.margins(y=0.22)
    if created:
        fig.tight_layout()
    return fig


def plot_before_after(
    y_true, prob_before, prob_after, n_bins: int = 10,
    labels=("Before calibration", "After calibration"),
):
    """Two reliability diagrams side by side -- the money shot for a README."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6))
    plot_reliability_diagram(y_true, prob_before, n_bins, labels[0], ax=axes[0])
    plot_reliability_diagram(y_true, prob_after, n_bins, labels[1], ax=axes[1])
    fig.tight_layout()
    return fig


def save_all_figures(result, outdir: str, n_bins: Optional[int] = None) -> Dict[str, str]:
    """Write every standard figure for a PipelineResult. Returns {name: path}."""
    import os

    os.makedirs(outdir, exist_ok=True)
    n_bins = n_bins or getattr(result, "n_bins", 10)
    paths: Dict[str, str] = {}

    fig = plot_reliability_diagram(
        result.y_test, result.raw_prob_test, n_bins, "Uncalibrated"
    )
    p = os.path.join(outdir, "reliability_uncalibrated.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["reliability_uncalibrated"] = p

    for display, probs in result.calibrated_prob_test.items():
        slug = display.lower().replace(" ", "_")
        fig = plot_reliability_diagram(result.y_test, probs, n_bins, display)
        p = os.path.join(outdir, f"reliability_{slug}.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths[f"reliability_{slug}"] = p

    fig = plot_confidence_histogram(result.y_test, result.raw_prob_test)
    p = os.path.join(outdir, "confidence_histogram.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["confidence_histogram"] = p

    fig = plot_metric_comparison(result.reports)
    p = os.path.join(outdir, "metric_comparison.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["metric_comparison"] = p
    return paths
