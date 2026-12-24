/** Mirrors api/schemas.py. Kept hand-written and small so the contract is
 *  readable in one screen rather than buried in generated output. */

export interface Capabilities {
  models: string[];
  methods: string[];
  domains: string[];
  builtin_datasets: string[];
  narrative_provider: string | null;
  advisor_thresholds: Record<string, number>;
  health_thresholds: Record<string, number>;
}

export interface DatasetOut {
  id: string;
  name: string;
  n_rows: number;
  n_cols: number;
  columns: string[];
  created_at: string | null;
}

export interface RunCreate {
  dataset_id?: string | null;
  builtin?: string | null;
  target_column?: string | null;
  model: string;
  methods: string[];
  n_bins: number;
  seed: number;
  n_samples: number;
}

export interface Split {
  train: number;
  calibration: number;
  test: number;
}

export interface MethodReport {
  method: string;
  ece: number;
  adaptive_ece: number;
  mce: number;
  brier: number;
  reliability: number;
  resolution: number;
  uncertainty: number;
  resolution_ratio: number;
  base_rate: number | null;
  overconfidence_ratio: number;
  accuracy: number;
  auc: number;
  log_loss: number;
  temperature?: number;
}

export interface AdvisorDict {
  recommended: string;
  reasoning: string[];
  warnings: string[];
  excluded: Record<string, string>;
  considered: string[];
  baseline_ece: number | null;
  recommended_ece: number | null;
  recommended_mce: number | null;
  improvement: number | null;
}

export interface GradeDict {
  method: string;
  grade: string;
  ece: number;
  mce: number;
  brier: number;
  resolution: number | null;
  summary: string;
  flags: string[];
}

export interface HealthSummary {
  grades: GradeDict[];
  advisor: AdvisorDict;
  recommended_grade: string | null;
  calib_set_size: number;
  caveats: string[];
}

export interface NarrativeOut {
  text: string;
  source: "llm" | "fallback";
  model: string | null;
  error: string | null;
}

export interface RunSummary {
  id: string;
  status: "queued" | "running" | "done" | "error";
  error: string | null;
  dataset_name: string;
  model: string;
  methods: string[];
  n_bins: number;
  seed: number;
  n_rows: number | null;
  n_features: number | null;
  split: Split | null;
  base_rate: number | null;
  conformal_available: boolean;
  created_at: string | null;
  finished_at: string | null;
}

export interface RunDetail extends RunSummary {
  reports: MethodReport[] | null;
  summary: HealthSummary | null;
  narrative: NarrativeOut | null;
  methods_available: string[];
}

export interface BinOut {
  lower: number;
  upper: number;
  count: number;
  mean_confidence: number | null;
  mean_accuracy: number | null;
  gap: number | null;
}

export interface ReliabilityOut {
  method: string;
  n_bins: number;
  ece: number;
  mce: number;
  bins: BinOut[];
}

export interface ThresholdPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ThresholdOut {
  method: string;
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  flagged: number;
  total: number;
  confusion: { tn: number; fp: number; fn: number; tp: number };
  sweep: ThresholdPoint[];
}

export interface HistogramBin {
  lower: number;
  upper: number;
  negatives: number;
  positives: number;
}

export interface ErrorRow {
  index: number;
  true_label: number;
  predicted: number;
  probability: number;
  confidence: number;
}

export interface ErrorAnalysisOut {
  method: string;
  overconfidence_ratio: number | null;
  histogram: HistogramBin[];
  worst_mistakes: ErrorRow[];
}

export interface LeaderboardRow {
  model: string;
  auc: number;
  accuracy: number;
  ece_before: number;
  ece_after: number;
  mce_before: number;
  mce_after: number;
  brier_before: number;
  brier_after: number;
  best_method: string;
  ece_improvement: number;
  lowest_ece_method: string;
  lowest_ece: number;
  advisor_overrode_lowest_ece: boolean;
}

export interface LeaderboardOut {
  dataset_name: string;
  rows: LeaderboardRow[];
}

export interface ConformalMethodOut {
  method: string;
  coverage: number;
  coverage_class0: number;
  coverage_class1: number;
  avg_set_size: number;
  singleton_rate: number;
  empty_rate: number;
  qhat: number | null;
  qhat_class0: number | null;
  qhat_class1: number | null;
}

export interface ConformalOut {
  alpha: number;
  target_coverage: number;
  conformal_method: "lac" | "aps";
  mondrian: boolean;
  by_method: ConformalMethodOut[];
  warnings: string[];
}
