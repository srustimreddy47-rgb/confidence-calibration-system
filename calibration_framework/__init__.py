"""Confidence Calibration Framework.

When a classifier says it is 80% confident, is it right 80% of the time?
This package measures that, fixes it, and proves the fix worked.
"""

__version__ = "2.1.0"

from .metrics import (  # noqa: F401
    calibration_report,
    expected_calibration_error,
    adaptive_calibration_error,
    maximum_calibration_error,
    brier_score,
    brier_decomposition,
)
from .methods import (  # noqa: F401
    fit_calibrator,
    PlattScaler,
    IsotonicScaler,
    TemperatureScaler,
)
from .pipeline import (  # noqa: F401
    run_pipeline,
    run_leaderboard,
    load_csv_dataset,
    make_synthetic_dataset,
    load_breast_cancer_dataset,
    AVAILABLE_MODELS,
    PipelineResult,
)
from .advisor import recommend_calibration_method, AdvisorResult  # noqa: F401
from .health_report import health_check, full_health_summary  # noqa: F401
from .narrative import generate_narrative, NarrativeResult  # noqa: F401

__all__ = [
    "__version__",
    "calibration_report",
    "expected_calibration_error",
    "adaptive_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "brier_decomposition",
    "fit_calibrator",
    "PlattScaler",
    "IsotonicScaler",
    "TemperatureScaler",
    "run_pipeline",
    "run_leaderboard",
    "load_csv_dataset",
    "make_synthetic_dataset",
    "load_breast_cancer_dataset",
    "AVAILABLE_MODELS",
    "PipelineResult",
    "recommend_calibration_method",
    "AdvisorResult",
    "health_check",
    "full_health_summary",
    "generate_narrative",
    "NarrativeResult",
]
