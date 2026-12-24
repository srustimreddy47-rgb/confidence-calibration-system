"""Pydantic request/response models. These are the API contract."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Capabilities(BaseModel):
    models: List[str]
    methods: List[str]
    domains: List[str]
    builtin_datasets: List[str]
    narrative_provider: Optional[str] = Field(
        None, description="Which LLM provider is configured, or null for fallback-only."
    )
    advisor_thresholds: Dict[str, float] = Field(
        default_factory=dict,
        description="The Advisor's tunable constants, for display -- never hardcode a copy.",
    )
    health_thresholds: Dict[str, float] = Field(
        default_factory=dict,
        description="The Health Report's tunable constants, for display -- never hardcode a copy.",
    )


class DatasetOut(BaseModel):
    id: str
    name: str
    n_rows: int
    n_cols: int
    columns: List[str]
    created_at: Optional[str] = None


class RunCreate(BaseModel):
    dataset_id: Optional[str] = Field(None, description="An uploaded dataset.")
    builtin: Optional[str] = Field(
        None, description="'synthetic' or 'breast_cancer'. Ignored when dataset_id is set."
    )
    target_column: Optional[str] = Field(None, description="Required with dataset_id.")
    model: str = "random_forest"
    methods: List[str] = ["platt", "isotonic", "temperature", "beta"]
    n_bins: int = Field(10, ge=3, le=50)
    seed: int = 42
    n_samples: int = Field(5000, ge=200, le=100_000, description="Synthetic only.")


class Split(BaseModel):
    train: int
    calibration: int
    test: int


class RunSummary(BaseModel):
    id: str
    status: str
    error: Optional[str] = None
    dataset_name: str
    model: str
    methods: List[str]
    n_bins: int
    seed: int
    n_rows: Optional[int] = None
    n_features: Optional[int] = None
    split: Optional[Split] = None
    base_rate: Optional[float] = None
    conformal_available: bool = False
    created_at: Optional[str] = None
    finished_at: Optional[str] = None


class RunDetail(RunSummary):
    reports: Optional[List[Dict]] = None
    summary: Optional[Dict] = None
    narrative: Optional[Dict] = None
    methods_available: List[str] = []


class BinOut(BaseModel):
    lower: float
    upper: float
    count: int
    mean_confidence: Optional[float] = None
    mean_accuracy: Optional[float] = None
    gap: Optional[float] = None


class ReliabilityOut(BaseModel):
    method: str
    n_bins: int
    ece: float
    mce: float
    bins: List[BinOut]


class ThresholdPoint(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float


class ThresholdOut(BaseModel):
    method: str
    threshold: float
    precision: float
    recall: float
    f1: float
    flagged: int
    total: int
    confusion: Dict[str, int]
    sweep: List[ThresholdPoint]


class HistogramBin(BaseModel):
    lower: float
    upper: float
    negatives: int
    positives: int


class ErrorRow(BaseModel):
    index: int
    true_label: int
    predicted: int
    probability: float
    confidence: float


class ErrorAnalysisOut(BaseModel):
    method: str
    overconfidence_ratio: Optional[float] = None
    histogram: List[HistogramBin]
    worst_mistakes: List[ErrorRow]


class NarrativeRequest(BaseModel):
    domain: str = "general"


class NarrativeOut(BaseModel):
    text: str
    source: str
    model: Optional[str] = None
    error: Optional[str] = None


class LeaderboardRequest(RunCreate):
    models: List[str] = ["logistic_regression", "random_forest", "gradient_boosting"]


class LeaderboardRow(BaseModel):
    model: str
    auc: float
    accuracy: float
    ece_before: float
    ece_after: float
    mce_before: float
    mce_after: float
    brier_before: float
    brier_after: float
    best_method: str
    ece_improvement: float
    lowest_ece_method: str
    lowest_ece: float
    advisor_overrode_lowest_ece: bool


class LeaderboardOut(BaseModel):
    dataset_name: str
    rows: List[LeaderboardRow]


class ConformalMethodOut(BaseModel):
    method: str
    coverage: float
    coverage_class0: float
    coverage_class1: float
    avg_set_size: float
    singleton_rate: float
    empty_rate: float
    qhat: Optional[float] = None
    qhat_class0: Optional[float] = None
    qhat_class1: Optional[float] = None


class ConformalOut(BaseModel):
    alpha: float
    target_coverage: float
    conformal_method: str
    mondrian: bool
    by_method: List[ConformalMethodOut]
    warnings: List[str] = []
