"""Calibration Health Report -- an A-F grade plus the caveats behind it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .advisor import (
    MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED,
    AdvisorResult,
    recommend_calibration_method,
)
from .metrics import resolution_ratio_from_report

# Grade boundaries on ECE. Lower is better.
GRADE_THRESHOLDS = [
    (0.02, "A", "Excellent — stated confidences can be taken at face value."),
    (0.05, "B", "Good — minor miscalibration, fine for most uses."),
    (0.10, "C", "Fair — noticeably miscalibrated; calibrate before relying on probabilities."),
    (0.20, "D", "Poor — confidence numbers are substantially misleading."),
]
FAIL_GRADE = ("F", "Failing — the probability outputs should not be trusted at all.")
#: Worst-bucket error above this gets flagged even under an otherwise good grade.
MCE_FLAG = 0.20

#: Resolution ratio below this means the model barely separates the two
#: classes, so perfect calibration would still leave it useless. Shared with
#: the Advisor's Rule 1 guard (see the note there) so the dashboard/CLI grade
#: and the Advisor's recommendation can never disagree about what counts as
#: "degenerate". This is a ratio of the base-rate-scaled ceiling, not a raw
#: resolution value -- see ``resolution_ratio`` in metrics.py.
LOW_RESOLUTION_RATIO = MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED

#: Share of calibration error coming from overconfidence, above which we say so.
OVERCONFIDENCE_FLAG = 0.70


def get_thresholds() -> dict:
    """This module's tunable constants, for display -- same rationale as
    ``advisor.get_thresholds()``: a hardcoded copy in a UI is a copy that can
    silently go stale the next time someone tunes a threshold here."""
    return {
        "MCE_FLAG": MCE_FLAG,
        "LOW_RESOLUTION_RATIO": LOW_RESOLUTION_RATIO,
        "OVERCONFIDENCE_FLAG": OVERCONFIDENCE_FLAG,
    }


@dataclass
class HealthReport:
    grade: str
    ece: float
    mce: float
    brier: float
    summary: str
    flags: List[str] = field(default_factory=list)
    method: str = "Uncalibrated"
    resolution: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "grade": self.grade,
            "ece": self.ece,
            "mce": self.mce,
            "brier": self.brier,
            "resolution": self.resolution,
            "summary": self.summary,
            "flags": list(self.flags),
        }

    def render(self) -> str:
        lines = [
            f"Calibration Health Report -- {self.method}",
            "=" * 46,
            f"Grade: {self.grade}",
            f"  ECE   {self.ece:.4f}   (average confidence error)",
            f"  MCE   {self.mce:.4f}   (worst-bucket confidence error)",
            f"  Brier {self.brier:.4f}   (overall probability accuracy)",
            "",
            self.summary,
        ]
        if self.flags:
            lines += ["", "Flags:"]
            lines += [f"  ! {f}" for f in self.flags]
        return "\n".join(lines)


def grade_for_ece(ece: float):
    for threshold, letter, blurb in GRADE_THRESHOLDS:
        if ece < threshold:
            return letter, blurb
    return FAIL_GRADE


def health_check(report: dict) -> HealthReport:
    """Grade a single metric report (one row from ``PipelineResult.reports``)."""
    ece = float(report["ece"])
    mce = float(report["mce"])
    brier = float(report["brier"])
    resolution = report.get("resolution")
    ratio = resolution_ratio_from_report(report)
    letter, blurb = grade_for_ece(ece)

    hr = HealthReport(
        grade=letter,
        ece=ece,
        mce=mce,
        brier=brier,
        summary=blurb,
        method=report.get("method", "Uncalibrated"),
        resolution=None if resolution is None else float(resolution),
    )

    if mce > MCE_FLAG:
        hr.flags.append(
            f"Worst-bucket error is {mce:.4f}. Average calibration may look "
            f"acceptable while one confidence band is badly off -- check the "
            f"reliability diagram before trusting individual predictions."
        )
    if ratio is not None and ratio < LOW_RESOLUTION_RATIO:
        detail = ""
        uncertainty = report.get("uncertainty")
        if resolution is not None and uncertainty is not None:
            detail = (
                f" (raw resolution {float(resolution):.5f} against a base-rate "
                f"ceiling of {float(uncertainty):.5f})"
            )
        hr.flags.append(
            f"Resolution ratio is only {ratio:.0%}{detail}. The model barely "
            f"separates the two classes, so calibration cannot rescue it -- it "
            f"is a modelling problem, not a calibration problem."
        )
    over = report.get("overconfidence_ratio")
    if over is not None and float(over) > OVERCONFIDENCE_FLAG and ece >= 0.02:
        hr.flags.append(
            f"{float(over):.0%} of the calibration error is overconfidence -- the "
            f"model systematically claims more certainty than it earns."
        )
    return hr


#: Samples per reliability bin below which MCE is mostly sampling noise.
#: With 10 bins and 114 test samples a bin can hold two points, and a single
#: unlucky one drives MCE to ~0.9 without meaning anything.
MIN_SAMPLES_PER_BIN_FOR_MCE = 30


def mce_is_reliable(n_test: int, n_bins: int = 10) -> bool:
    """Is the test set big enough for MCE to mean anything?"""
    return n_test >= MIN_SAMPLES_PER_BIN_FOR_MCE * n_bins


def full_health_summary(
    reports: List[dict],
    calib_set_size: int,
    n_test: Optional[int] = None,
    n_bins: int = 10,
) -> dict:
    """Grade every method, run the Advisor, and bundle it all together.

    Pass ``n_test`` to get a warning when the test set is too small for the
    worst-bucket metric to be trustworthy.
    """
    graded = [health_check(r) for r in reports]
    caveats: List[str] = []
    if n_test is not None and not mce_is_reliable(int(n_test), n_bins):
        per_bin = int(n_test) / max(n_bins, 1)
        caveats.append(
            f"Only {int(n_test)} test samples across {n_bins} bins (~{per_bin:.0f} "
            f"per bin). MCE is dominated by sampling noise at this size -- treat the "
            f"worst-bucket numbers as indicative, not as measurements. ECE, which is "
            f"population-weighted, holds up much better."
        )
    advice: AdvisorResult = recommend_calibration_method(reports, calib_set_size)
    chosen = next(
        (g for g in graded if g.method == advice.recommended), graded[0] if graded else None
    )
    return {
        "grades": [g.to_dict() for g in graded],
        "advisor": advice.to_dict(),
        "recommended_grade": chosen.grade if chosen else None,
        "calib_set_size": calib_set_size,
        "caveats": caveats,
    }


def render_full_summary(summary: dict) -> str:
    lines = ["CALIBRATION HEALTH SUMMARY", "=" * 46, ""]
    lines.append(f"{'Method':<24}{'Grade':<8}{'ECE':>10}{'MCE':>10}")
    lines.append("-" * 52)
    for g in summary["grades"]:
        lines.append(f"{g['method']:<24}{g['grade']:<8}{g['ece']:>10.4f}{g['mce']:>10.4f}")
    adv = summary["advisor"]
    lines += ["", "-" * 52, "", f"ADVISOR RECOMMENDS: {adv['recommended']}", ""]
    lines += [f"  - {r}" for r in adv["reasoning"]]
    if adv["excluded"]:
        lines += ["", "  Excluded:"]
        lines += [f"    - {k}: {v}" for k, v in adv["excluded"].items()]
    if adv["warnings"]:
        lines += ["", "  Warnings:"]
        lines += [f"    ! {w}" for w in adv["warnings"]]
    for c in summary.get("caveats", []):
        lines += ["", f"  NOTE: {c}"]
    return "\n".join(lines)
