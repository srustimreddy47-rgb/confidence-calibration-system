"""The Calibration Advisor.

A rule engine, deliberately not ``min(ece)``. Every threshold below is a named
constant so the recommendation can be defended rather than hand-waved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .metrics import resolution_ratio_from_report

# --------------------------------------------------------------------------- #
# Tunable thresholds -- all named, all documented.
# --------------------------------------------------------------------------- #

#: Below this ECE the model is already trustworthy; calibrating adds risk for
#: no measurable gain.
WELL_CALIBRATED_ECE = 0.02

#: Rule 1's guard, expressed as a *fraction of the theoretically extractable
#: resolution* (see ``resolution_ratio`` in metrics.py), not an absolute
#: value. Below this ratio the model has essentially no discriminative power,
#: and a low ECE means nothing -- see the comment on Rule 1 in
#: ``recommend_calibration_method``.
#:
#: This used to be an absolute floor on raw Brier resolution
#: (``MIN_RESOLUTION_FOR_WELL_CALIBRATED = 0.01``). That was wrong: raw
#: resolution is capped at ``base_rate * (1 - base_rate)``, so at a 0.17%
#: base rate (credit-card-fraud levels) the ceiling itself is ~0.0017 --
#: *below* the old floor. Every model, however good, failed the guard.
#: Verified on the real ULB fraud dataset: a Random Forest with AUC 0.957
#: scored raw resolution 0.00136 and was wrongly flagged "barely separates
#: the two classes". Its resolution_ratio is 0.79 (79% of the extractable
#: signal captured) -- correctly read as excellent once normalized.
MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED = 0.10

#: Isotonic regression is non-parametric and overfits sparse calibration data.
#: Below this many calibration samples we refuse to consider it.
MIN_CALIB_SAMPLES_FOR_ISOTONIC = 1000

#: An MCE above this is dangerous in absolute terms: some confidence bucket is
#: off by more than half.
MCE_ABSOLUTE_DANGER = 0.5

#: ...but only exclude the method if it is also this many times worse than the
#: best available alternative. A uniformly-bad field shouldn't leave us with
#: nothing to recommend.
MCE_RISK_RATIO = 2.0

#: Escape hatch: if a "risky" method still improves ECE by more than this
#: fraction, allow it through with a loud warning rather than discarding it.
LARGE_ECE_GAIN_OVERRIDE = 0.60

UNCALIBRATED_NAME = "Uncalibrated"


def get_thresholds() -> Dict[str, float]:
    """The Advisor's tunable constants, for surfaces (dashboard, API, docs)
    that want to display them rather than hardcode a copy that can drift out
    of sync -- which is exactly how the old absolute resolution floor ended
    up hardcoded in a stale, incorrect form in this project's own frontend."""
    return {
        "WELL_CALIBRATED_ECE": WELL_CALIBRATED_ECE,
        "MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED": MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED,
        "MIN_CALIB_SAMPLES_FOR_ISOTONIC": float(MIN_CALIB_SAMPLES_FOR_ISOTONIC),
        "MCE_ABSOLUTE_DANGER": MCE_ABSOLUTE_DANGER,
        "MCE_RISK_RATIO": MCE_RISK_RATIO,
        "LARGE_ECE_GAIN_OVERRIDE": LARGE_ECE_GAIN_OVERRIDE,
    }


@dataclass
class AdvisorResult:
    """The recommendation plus the full reasoning trail that produced it."""

    recommended: str
    reasoning: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    excluded: Dict[str, str] = field(default_factory=dict)
    considered: List[str] = field(default_factory=list)
    baseline_ece: Optional[float] = None
    recommended_ece: Optional[float] = None
    recommended_mce: Optional[float] = None

    @property
    def improvement(self) -> Optional[float]:
        """Fractional ECE improvement over the uncalibrated baseline."""
        if not self.baseline_ece or self.recommended_ece is None:
            return None
        return (self.baseline_ece - self.recommended_ece) / self.baseline_ece

    def explain(self) -> str:
        """Plain-English write-up, suitable for a report or the dashboard."""
        lines = [f"Recommendation: {self.recommended}", ""]
        lines += [f"  - {r}" for r in self.reasoning]
        if self.excluded:
            lines += ["", "Excluded from consideration:"]
            lines += [f"  - {k}: {v}" for k, v in self.excluded.items()]
        if self.warnings:
            lines += ["", "Warnings:"]
            lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "recommended": self.recommended,
            "reasoning": list(self.reasoning),
            "warnings": list(self.warnings),
            "excluded": dict(self.excluded),
            "considered": list(self.considered),
            "baseline_ece": self.baseline_ece,
            "recommended_ece": self.recommended_ece,
            "recommended_mce": self.recommended_mce,
            "improvement": self.improvement,
        }


def recommend_calibration_method(
    reports: List[dict], calib_set_size: int, *, verbose: bool = False
) -> AdvisorResult:
    """Pick the best calibration method from a list of metric reports.

    ``reports`` is a list of dicts, each with at least ``method`` (display name),
    ``ece`` and ``mce``. Exactly one entry should be named ``"Uncalibrated"``.
    """
    if not reports:
        raise ValueError("No reports supplied to the advisor.")

    by_name = {r["method"]: r for r in reports}
    baseline = by_name.get(UNCALIBRATED_NAME)
    if baseline is None:
        raise ValueError(
            f"Reports must include an {UNCALIBRATED_NAME!r} baseline row."
        )

    candidates = {k: v for k, v in by_name.items() if k != UNCALIBRATED_NAME}
    result = AdvisorResult(
        recommended=UNCALIBRATED_NAME,
        baseline_ece=float(baseline["ece"]),
        considered=sorted(candidates),
    )
    base_ece = float(baseline["ece"])

    # -- Rule 1: already good enough -------------------------------------- #
    #
    # Guarded on resolution_ratio, not raw resolution. On heavily imbalanced
    # data a low ECE is not evidence of a trustworthy model: at a 0.17% base
    # rate a classifier that predicts a constant zero -- never flagging
    # anything -- scores ECE 0.0017 and would sail through this rule. ECE is
    # population-weighted, so the huge mass of near-zero predictions that
    # happen to be right drowns out everything else.
    #
    # Brier resolution is the term that catches a model with no
    # discriminative power -- but raw resolution is capped at
    # base_rate * (1 - base_rate), which shrinks with the base rate itself.
    # A fixed absolute floor is therefore only meaningful at one base rate.
    # resolution_ratio (resolution / that cap) is scale-free: it asks "what
    # fraction of the extractable signal did the model actually capture?",
    # which stays comparable whether the base rate is 50% or 0.17%.
    base_ratio = resolution_ratio_from_report(baseline)
    degenerate = (
        base_ratio is not None and base_ratio < MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED
    )

    if base_ece < WELL_CALIBRATED_ECE and degenerate:
        result.recommended = UNCALIBRATED_NAME
        result.recommended_ece = base_ece
        result.recommended_mce = float(baseline["mce"])
        result.reasoning.append(
            f"ECE is {base_ece:.4f}, which looks excellent -- but the model "
            f"captured only {base_ratio:.0%} of the resolution that was "
            f"theoretically extractable at this base rate "
            f"(resolution_ratio {base_ratio:.4f}, floor "
            f"{MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED:.0%}). The model barely "
            f"separates the two classes, so that low ECE is an artifact of class "
            f"imbalance rather than evidence of trustworthy confidence."
        )
        result.reasoning.append(
            "A model that predicts close to the base rate for every row is "
            "perfectly calibrated and completely useless. Calibration cannot fix "
            "this -- it is a modelling problem, not a calibration problem."
        )
        result.warnings.append(
            "Do not read the grade on this run as a pass. Fix discrimination "
            "first (features, class weighting, resampling), then re-check "
            "calibration."
        )
        return result

    if base_ece < WELL_CALIBRATED_ECE:
        result.recommended = UNCALIBRATED_NAME
        result.recommended_ece = base_ece
        result.recommended_mce = float(baseline["mce"])
        result.reasoning.append(
            f"The uncalibrated model already has ECE {base_ece:.4f}, below the "
            f"{WELL_CALIBRATED_ECE} threshold at which calibration is worth doing. "
            f"Its stated confidences can be taken at face value."
        )
        result.reasoning.append(
            "Recalibrating a well-calibrated model mostly adds variance and an "
            "extra moving part to maintain, so the recommendation is to leave it alone."
        )
        if float(baseline["mce"]) > MCE_ABSOLUTE_DANGER:
            result.warnings.append(
                f"Average calibration is fine, but the worst bucket is off by "
                f"{float(baseline['mce']):.4f} (MCE). Check the reliability diagram "
                f"before trusting individual high-stakes predictions."
            )
        return result

    if not candidates:
        result.recommended_ece = base_ece
        result.recommended_mce = float(baseline["mce"])
        result.reasoning.append("No calibration methods were supplied to compare.")
        return result

    result.reasoning.append(
        f"The uncalibrated model has ECE {base_ece:.4f}, above the "
        f"{WELL_CALIBRATED_ECE} threshold, so calibration is worth attempting."
    )

    # -- Rule 2: isotonic needs data --------------------------------------- #
    for name in list(candidates):
        if "isotonic" in name.lower() and calib_set_size < MIN_CALIB_SAMPLES_FOR_ISOTONIC:
            del candidates[name]
            result.excluded[name] = (
                f"only {calib_set_size} calibration samples available "
                f"(needs {MIN_CALIB_SAMPLES_FOR_ISOTONIC}+). Isotonic regression is "
                f"non-parametric and overfits sparse calibration data."
            )

    # -- Rule 3: MCE danger check ------------------------------------------ #
    #
    # A method is "risky" when its worst bucket is bad in absolute terms AND
    # much worse than the safest option available. Risky methods are dropped --
    # unless one is so much more accurate than the safe fallback that the
    # trade is worth making, which is what LARGE_ECE_GAIN_OVERRIDE decides.
    #
    # Note the comparison for the override is against the best *safe
    # alternative*, not against the uncalibrated baseline. The question the
    # escape hatch answers is "is this risky method dramatically better than
    # the safe option I would otherwise pick?" -- measuring against doing
    # nothing would rescue almost any method on a badly miscalibrated model
    # and would make the guardrail nearly inert.
    if candidates:
        best_mce = min(float(r["mce"]) for r in candidates.values())
        risky = [
            name for name, r in candidates.items()
            if float(r["mce"]) > MCE_ABSOLUTE_DANGER
            and float(r["mce"]) > best_mce * MCE_RISK_RATIO
        ]
        safe_eces = [
            float(r["ece"]) for name, r in candidates.items() if name not in risky
        ]
        best_safe_ece = min(safe_eces) if safe_eces else None

        for name in risky:
            mce = float(candidates[name]["mce"])
            ece = float(candidates[name]["ece"])
            if best_safe_ece is None:
                # Nothing safe to fall back on; keep it, but say so loudly.
                result.warnings.append(
                    f"{name} has a dangerous worst-case error (MCE {mce:.4f}), but "
                    f"no safer method is available, so it stays under consideration. "
                    f"Inspect its reliability diagram before deploying."
                )
                continue
            gain_vs_safe = (
                (best_safe_ece - ece) / best_safe_ece if best_safe_ece else 0.0
            )
            if gain_vs_safe > LARGE_ECE_GAIN_OVERRIDE:
                result.warnings.append(
                    f"{name} has a dangerous worst-case error (MCE {mce:.4f}) but is "
                    f"{gain_vs_safe:.0%} more accurate than the best safe alternative, "
                    f"so it is still on the table. Inspect its reliability diagram "
                    f"before deploying."
                )
                continue
            del candidates[name]
            result.excluded[name] = (
                f"worst-case error is unsafe: MCE {mce:.4f} exceeds the "
                f"{MCE_ABSOLUTE_DANGER} danger line and is more than "
                f"{MCE_RISK_RATIO:g}x the best alternative's {best_mce:.4f}. "
                f"Its average ECE ({ece:.4f}) only beats the safest option "
                f"({best_safe_ece:.4f}) by {gain_vs_safe:.0%}, which does not justify "
                f"the risk -- at least one confidence bucket is badly wrong."
            )

    # -- Rule 4: lowest ECE among survivors -------------------------------- #
    if not candidates:
        result.recommended = UNCALIBRATED_NAME
        result.recommended_ece = base_ece
        result.recommended_mce = float(baseline["mce"])
        result.reasoning.append(
            "Every calibration method was excluded as unsafe or unsupported, so "
            "the uncalibrated model stands by default."
        )
        result.warnings.append(
            "The model is miscalibrated and nothing safe fixed it. Consider "
            "collecting a larger calibration set."
        )
        return result

    best = min(candidates, key=lambda k: float(candidates[k]["ece"]))
    best_report = candidates[best]
    best_ece = float(best_report["ece"])
    best_mce_val = float(best_report["mce"])

    if best_ece >= base_ece:
        result.recommended = UNCALIBRATED_NAME
        result.recommended_ece = base_ece
        result.recommended_mce = float(baseline["mce"])
        result.reasoning.append(
            f"The best surviving method ({best}, ECE {best_ece:.4f}) does not beat "
            f"the uncalibrated baseline ({base_ece:.4f}), so calibration is not "
            f"buying anything here."
        )
        return result

    result.recommended = best
    result.recommended_ece = best_ece
    result.recommended_mce = best_mce_val
    gain = (base_ece - best_ece) / base_ece if base_ece else 0.0
    result.reasoning.append(
        f"{best} gives the lowest ECE among the methods that passed the safety "
        f"checks: {best_ece:.4f}, down from {base_ece:.4f}, an improvement of {gain:.0%}."
    )
    result.reasoning.append(
        f"Its worst-case bucket error (MCE {best_mce_val:.4f}) is within safe "
        f"limits, so no single confidence band is badly misleading."
    )
    if verbose:
        print(result.explain())
    return result
