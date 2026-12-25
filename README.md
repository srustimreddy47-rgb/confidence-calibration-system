# Confidence Calibration System

**When your model says 90%, is it right 90% of the time?**

Most classifiers — especially tree ensembles — overstate their confidence. Accuracy and AUC never
notice, because both only care about *ranking*. But when the probability itself gets multiplied by
money, shown to a patient, or fed into a cutoff rule, a number that says 0.90 and means 0.60 is a
live business risk.

This framework measures that gap, fixes it, and proves the fix on a test set no calibrator ever saw.

![Overview](docs/02-overview.png)

---

## What makes this different

Existing tools — scikit-learn's `CalibratedClassifierCV`, netcal, uncertainty-toolbox — all do the
same thing: **you pick a method, they apply it.** None of them decide for you, and none of them
refuse.

This one does. It is a rule engine with safety constraints, and it will tell you *not* to calibrate.

### 1. It rejects the lowest-scoring method on purpose

Picking `min(ECE)` is the obvious strategy and it is wrong, because ECE is a weighted **average** —
it dilutes a catastrophic failure in one narrow confidence band across all the buckets that were
fine. MCE, the single worst bucket, catches exactly what ECE hides.

So the Advisor excludes any method whose worst bucket is both bad in absolute terms
(`MCE > 0.5`) and more than `2×` the safest alternative — regardless of how good its average is.
The escape hatch is measured against **the best safe alternative**, not the uncalibrated baseline,
because the question worth answering is *"is this risky method dramatically better than the safe
option I'd otherwise pick?"* — not *"is it better than doing nothing?"* Measured against the
baseline, the guardrail goes nearly inert on exactly the badly-miscalibrated models it exists to
protect.

The usual suspect is isotonic regression: it is non-parametric, so on limited data it can build narrow
steps supported by a handful of points — a good average with a bad tail. (In this repo's saved runs
the MCE rule never actually had to reject a method; it is a unit-tested safeguard, not a headline
result. The data-size rule *does* fire — see below.)

### 2. It catches models that score well by accident

```bash
python stress_imbalance.py
```

The last case in that script is synthetic data with **0.69% positives** (the script asks for 0.17%,
but label noise lifts the realised rate; it prints the realised number). A random forest with
AUC 0.59 — barely better than a coin flip — scored on the held-out test split:

```
Uncalibrated    ECE 0.00174   MCE 0.2413   AUC 0.5865   res_ratio 2.46%

ADVISOR -> Uncalibrated
  ! Do not read the grade on this run as a pass.
    Fix discrimination first (features, class weighting, resampling),
    then re-check calibration.
```

**ECE 0.0017 is an A grade.** At that base rate, a model that never flags anything is right 99.3%
of the time, and its stated confidence is technically honest. Every calibration metric waves it
through. The rule that says *"ECE below 0.02, you're fine, don't calibrate"* fires on exactly this
case and short-circuits before anything else is checked.

Only the Brier **resolution** term catches it — *does the model actually separate the classes?* — so
Rule 1 is gated on it. The subtlety is that raw resolution can't be thresholded: it is bounded above
by `base_rate × (1 − base_rate)`, so at a 0.69% base rate resolution physically cannot exceed
~0.0069, and any absolute floor rejects every model on imbalanced data. The framework uses
`resolution / uncertainty` instead — a scale-free 0–1 ratio meaning *what fraction of the available
signal did the model capture?* Here: 2.46%.

### 3. It catches a conformal guarantee that is true and useless

Conformal prediction answers a different question — not *"is 80% right 80% of the time"* but *"give
me a set of labels that provably contains the truth 90% of the time."* Including `{fraud, not
fraud}`, which means *"I don't know, send this to a human."*

The standard marginal version hits its target and hides a failure (uncalibrated random forest,
6,000 synthetic rows, LAC score, α = 0.1; reproduce it on the Conformal screen or with
`calib-framework run --n-samples 6000 --model random_forest --conformal [--conformal-mondrian]`):

| | Overall | Majority class | Minority class | Avg set size |
|---|---|---|---|---|
| Marginal | 91.3% ✅ | 98.7% | **75.5%** ❌ | 1.15 |
| Mondrian (class-conditional) | 90.3% ✅ | 89.9% ✅ | **91.0%** ✅ | 1.29 |

The 90% promise was being met almost entirely by the easy class. The minority class sat about 15
points under (75.5% vs a 90% target). Per-class thresholds fix it, and the framework reports the cost honestly:
sets get larger, so more cases route to a human.

Structurally this is the same trap as finding 2 — an aggregate number looking healthy while the
minority is failing.

---

## Methodology: three splits, not two

A calibrator is itself a fitted model. Fit it on data the classifier already memorised, or evaluate
it on data the calibrator saw, and the numbers look excellent and mean nothing.

```
train (60%)        the classifier learns here
calibration (20%)  the calibrator learns here
test (20%)         nobody learns here — every reported metric comes from this split
```

---

## Results on the default run

```bash
calib-framework run --n-samples 6000 --model random_forest
```

| Method | Grade | ECE | MCE | Brier | Resolution ratio |
|---|---|---|---|---|---|
| Uncalibrated | D | 0.1098 | 0.2834 | 0.1237 | 50% |
| Platt Scaling | B | 0.0480 | 0.1415 | 0.1103 | 51% |
| Isotonic Regression | B | 0.0333 | 0.1600 | 0.1093 | 51% |
| Temperature Scaling | C | 0.0522 | 0.2668 | 0.1131 | 50% |
| **Beta Calibration** | **B** | **0.0265** | **0.1177** | **0.1074** | **51%** |

**Advisor recommends Beta Calibration** — ECE down 76%, worst bucket down from 0.2834 to 0.1177,
and resolution ratio held at 51%, so the improvement came from honesty rather than from destroying
discriminative power. That distinction is what the Brier decomposition
(`reliability − resolution + uncertainty`, Murphy 1973) exists to make visible.

On Breast Cancer Wisconsin the Advisor refuses differently: isotonic is excluded outright because
only 114 calibration samples are available against a 1000 minimum. A non-parametric method given
sparse data is a trap, so it never reaches the comparison.

### On real data it often says *"leave it alone"*

`results/` also holds saved runs on a public Adult-income dataset and a public credit-card-fraud dataset
(three models each). On all six, the uncalibrated model already has ECE below 0.02, so the Advisor
recommends **no calibration**. That is the honest answer, and calibrating would not always help:
on fraud / random forest, Platt scaling moved ECE from 0.0003 to 0.0017 and roughly doubled the
worst-bucket error (0.33 → 0.69). See [`results/README.md`](results/README.md).

---

## The Advisor's rules

All thresholds are named constants in `advisor.py` and are surfaced live in the UI, so the interface
cannot drift from the engine.

| # | Rule | Constant |
|---|---|---|
| 1 | ECE already below this → recommend **no calibration**… | `WELL_CALIBRATED_ECE = 0.02` |
| 1b | …unless the resolution ratio is below this: then the low ECE is an imbalance artifact, and it is reported as a *modelling* failure | `MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED = 0.10` |
| 2 | Exclude isotonic when the calibration split has fewer samples than this | `MIN_CALIB_SAMPLES_FOR_ISOTONIC = 1000` |
| 3 | Exclude a method whose worst bucket is dangerous in absolute terms *and* relative to the safest alternative | `MCE_ABSOLUTE_DANGER = 0.5`, `MCE_RISK_RATIO = 2.0` |
| 3b | …unless it beats **the best safe alternative** by this much — then keep it, with a loud warning | `LARGE_ECE_GAIN_OVERRIDE = 0.60` |
| 4 | Otherwise: lowest ECE among the methods that survived | — |

MCE is also caveated below `MIN_SAMPLES_PER_BIN_FOR_MCE = 30` — a max over sparse bins is sampling
noise, not a measurement, and reporting it as one would be dishonest.

The leaderboard routes through the same Advisor; each row carries `lowest_ece_method` and
`advisor_overrode_lowest_ece` so the cost of the safety rules is visible rather than hidden.

---

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-api.txt -r requirements-dashboard.txt
pip install -e .
pytest tests/ -q          # 254 passed
```

**CLI**

```bash
calib-framework run --n-samples 6000 --model random_forest
calib-framework run --csv data/yourfile.csv --target outcome --conformal
calib-framework leaderboard --n-samples 6000
```

**Web app** (FastAPI + React)

```bash
python -m uvicorn api.main:app --reload      # terminal 1
cd web && npm install && npm run dev         # terminal 2
```

**Streamlit dashboard**

```bash
streamlit run dashboard/app.py
```

**Python**

```python
from calibration_framework.pipeline import run_pipeline, load_csv_dataset
from calibration_framework.advisor import recommend_calibration_method

X, y = load_csv_dataset("data/claims.csv", target_column="was_rejected")
result = run_pipeline(X, y, model_name="gradient_boosting")
advice = recommend_calibration_method(result.reports, calib_set_size=result.calib_set_size)

print(advice.recommended)
print(advice.explain())
```

---

## Architecture

```
calibration_framework/   the engine — metrics, methods, pipeline, advisor,
                         health_report, conformal, narrative, report_export, visualization
api/                     FastAPI — transport only, no calibration logic
web/                     React + TypeScript + Tailwind + Recharts
dashboard/app.py         Streamlit, 7 tabs
tests/                   254 tests
```

**Four interfaces, one `run_pipeline()`.** Nothing outside the engine owns the maths, so the CLI,
the dashboard, the API and the React client cannot disagree with each other. The Advisor's
thresholds are served from `/api/capabilities` at runtime rather than duplicated in the frontend —
an earlier version hardcoded them in TypeScript, and changing a rule in Python left the UI quietly
displaying the old value.

### The narrative layer

Optional. Advisor output → JSON → a system prompt that explicitly forbids changing the
recommendation. **The rule engine decides; the language model only writes prose.** The raw dataset
never leaves the machine — only computed metrics are sent. With no API key configured it falls back
to the deterministic `AdvisorResult.explain()` text, so a fresh clone works uncredentialed.

---

## Known limits

- **Binary classification only.** The CSV loader raises on a target with more than two values.
- **You need outcomes.** Calibration is an audit of the past. For slow-resolving outcomes like loan
  defaults, you wait years before you can run it.
- **Batch, not streaming.** No online calibration or drift monitoring yet.
- **Calibration ≠ accuracy.** This makes probabilities honest; it does not make a bad model good —
  and finding 2 is the framework refusing to pretend otherwise.
- **MCE needs volume.** Below 30 samples per bin it is caveated rather than reported.

---

## Verification

What was actually run, and what was not:

- **254 tests** pass on Python 3.12 and 3.13 from a clean virtual environment.
- The **React app was driven in a real browser** (Playwright, `web/verify_ui.py`): every screen asserted
  on rendered values, 0 JavaScript errors, 0 failed requests, and the threshold slider confirmed to
  change precision. The same suite also runs against the production shape (built bundle served by FastAPI).
- The **Streamlit dashboard** was driven the same way (`verify_dashboard.py`): all 7 tabs.
- CLI commands, PDF export (valid `%PDF-`) and CSV export were checked end to end.
- Dependencies resolve on Python 3.9, 3.11 and 3.14.
- **Not run:** the GitHub Actions workflow and the Docker image have not been executed on GitHub / a real
  Docker daemon; their steps were reproduced by hand. The first push will be their first real run.

---

## License

MIT — see [LICENSE](LICENSE).
