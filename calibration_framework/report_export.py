"""CSV and PDF export of a pipeline run."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd

from .advisor import recommend_calibration_method
from .health_report import full_health_summary

_METRIC_COLUMNS = [
    "method", "ece", "adaptive_ece", "mce", "brier",
    "reliability", "resolution", "uncertainty",
    "overconfidence_ratio", "accuracy", "auc", "log_loss",
]


def export_csv(result, path: str) -> str:
    """Write the metrics table to CSV. Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    df = pd.DataFrame(result.reports)
    cols = [c for c in _METRIC_COLUMNS if c in df.columns]
    cols += [c for c in df.columns if c not in cols]
    df[cols].to_csv(path, index=False)
    return path


def export_pdf(
    result,
    path: str,
    *,
    title: str = "Calibration Report",
    dataset_name: str = "dataset",
    figure_paths: Optional[Dict[str, str]] = None,
) -> str:
    """Render a self-contained PDF: metrics table, Advisor reasoning, figures."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    styles = getSampleStyleSheet()
    h1 = styles["Title"]
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("body", parent=styles["BodyText"], leading=14)
    mono = ParagraphStyle("mono", parent=styles["BodyText"], fontName="Courier", fontSize=8.5)

    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title=title,
    )
    story: List = []

    story.append(Paragraph(title, h1))
    story.append(Paragraph(
        f"Model: <b>{result.model_name}</b> &nbsp;|&nbsp; Dataset: <b>{dataset_name}</b> "
        f"&nbsp;|&nbsp; Test set: <b>{len(result.y_test)}</b> samples "
        f"&nbsp;|&nbsp; Calibration set: <b>{result.calib_set_size}</b> samples",
        body,
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "All metrics below are computed on a held-out test set that no calibrator "
        "ever saw. Calibrators were fit on a separate calibration split, never on "
        "the training data the model had already memorised.", body,
    ))

    # ---- metrics table ---------------------------------------------------- #
    story.append(Paragraph("Metrics", h2))
    show = ["method", "ece", "adaptive_ece", "mce", "brier", "accuracy", "auc"]
    df = pd.DataFrame(result.reports)
    show = [c for c in show if c in df.columns]
    header = ["Method", "ECE", "Adapt. ECE", "MCE", "Brier", "Acc", "AUC"][: len(show)]
    rows = [header]
    for _, r in df[show].iterrows():
        rows.append(
            [str(r["method"])]
            + [f"{float(r[c]):.4f}" if pd.notna(r[c]) else "-" for c in show[1:]]
        )
    tbl = Table(rows, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b7a78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8c8c8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f5")]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)

    # ---- advisor ---------------------------------------------------------- #
    advice = recommend_calibration_method(result.reports, result.calib_set_size)
    story.append(Paragraph("Advisor recommendation", h2))
    story.append(Paragraph(f"<b>{advice.recommended}</b>", body))
    for r in advice.reasoning:
        story.append(Paragraph(f"&bull; {_esc(r)}", body))
    if advice.excluded:
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Excluded from consideration</b>", body))
        for k, v in advice.excluded.items():
            story.append(Paragraph(f"&bull; <b>{_esc(k)}</b>: {_esc(v)}", body))
    if advice.warnings:
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Warnings</b>", body))
        for w in advice.warnings:
            story.append(Paragraph(f"&bull; {_esc(w)}", body))

    # ---- health grades ---------------------------------------------------- #
    summary = full_health_summary(result.reports, result.calib_set_size)
    story.append(Paragraph("Health grades", h2))
    grows = [["Method", "Grade", "ECE", "MCE", "Notes"]]
    for g in summary["grades"]:
        grows.append([
            g["method"], g["grade"], f"{g['ece']:.4f}", f"{g['mce']:.4f}",
            Paragraph(_esc(g["summary"]), mono),
        ])
    gt = Table(grows, colWidths=[3.1 * cm, 1.4 * cm, 2.0 * cm, 2.0 * cm, 8.0 * cm], hAlign="LEFT")
    gt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3a4750")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8c8c8")),
    ]))
    story.append(gt)

    # ---- figures ---------------------------------------------------------- #
    if figure_paths:
        story.append(PageBreak())
        story.append(Paragraph("Figures", h2))
        for name, fpath in figure_paths.items():
            if not os.path.exists(fpath):
                continue
            story.append(Paragraph(name.replace("_", " ").title(), body))
            story.append(Image(fpath, width=15.5 * cm, height=15.5 * cm * 0.62))
            story.append(Spacer(1, 10))

    doc.build(story)
    return path


def _esc(text: str) -> str:
    return (
        str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
