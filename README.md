# Confidence Calibration System

[![Tests and builds](https://github.com/srustimreddy47-rgb/confidence-calibration-system/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/srustimreddy47-rgb/confidence-calibration-system/actions/workflows/tests.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/srustimreddy47-rgb/confidence-calibration-system)

**When a model predicts a 70% chance of an event, how often does it actually happen?**

Calibrate groups predictions from a binary classifier by probability and compares each group with observed outcomes. Try a built-in dataset or upload a labeled CSV, compare four calibration methods, and see why the Advisor might recommend keeping the original model.

[Quick start](#quick-start) · [First experiment](#first-experiment) · [Sample results](#sample-results) · [Developer setup](#developer-setup) · [Verification](#verification)

![Model lab in dark mode showing a drop in average calibration error from 10.98% to 2.65% on synthetic data](docs/model-lab-dark.png)

## Quick start

### GitHub Codespaces

Open the Codespaces link above and create a codespace on `main`. In **Terminal**, run these commands from the repository root.

```bash
cp -n .env.example .env
docker compose up --build
```

The first command creates the file Docker Compose expects and preserves any existing settings. No API key is required for the demo.

1. Wait for the build to finish. Repeated `GET /api/health` entries with `200 OK` mean the API is responding.
2. Open **Ports** beside **Terminal**. On the **8000** row, click the forwarded address or **Open in Browser**. Keep visibility **Private**.
3. If the row is missing after startup, click **Forward a Port** and enter `8000`.

Leave the terminal running while you use the app. Press **Ctrl+C** to stop. To pick up new changes on `main`, run `git pull --ff-only origin main` and then `docker compose up --build` again.

### Local Docker

With Git and Docker Compose installed, run the following in a macOS or Linux terminal.

```bash
git clone https://github.com/srustimreddy47-rgb/confidence-calibration-system.git
cd confidence-calibration-system
cp -n .env.example .env
docker compose up --build
```

Open [the app](http://localhost:8000) or [the API documentation](http://localhost:8000/docs). The container serves React and FastAPI together. Compose keeps application data in the `calib-data` volume.

## First experiment

1. On **New run**, keep **Synthetic data**, **6,000 rows**, **Random forest**, and all four methods selected. Click **Run calibration**.
2. In **Model lab**, switch between **Before** and **After**. The orange line marks the group's mean prediction. The purple bar shows the fraction of positive outcomes. Select a bar to inspect the counts.
3. Select a method under **Compare methods**. The lowest average error and the Advisor's recommendation can differ. Check the worst group and its sample size before choosing.
4. Save the results with **Export PDF** or **Metrics CSV**. Use the sun and moon switch to change themes.

For your own data, choose **Upload a CSV** and select **Outcome column**. Use a comma-separated file with a header, feature columns and one outcome column with exactly two classes, such as `0` and `1`. Remove identifiers and any columns that reveal the outcome. Use only data you have permission to upload.

<details>
<summary>Explore all eight screens</summary>

| Screen | What to look for |
| --- | --- |
| [New run](docs/01-new-run.png) | Dataset, model, calibration methods and split sizes |
| [Overview](docs/02-overview.png) | Interactive probability groups, grades and Advisor reasoning |
| [Before / After](docs/03-before-after.png) | Which probability ranges changed most |
| [Threshold explorer](docs/04-threshold.png) | How a cutoff changes precision, recall and flagged cases |
| [Error analysis](docs/05-errors.png) | Confidence distribution and Brier score decomposition |
| [Report](docs/06-report.png) | Explanation and its source |
| [Leaderboard](docs/07-leaderboard.png) | Results across classifiers |
| [Conformal prediction](docs/08-conformal.png) | Overall and per-class coverage |

</details>

## Sample results

In the [saved synthetic run](results/synthetic_6000_rf/metrics.csv), Beta Calibration reduced expected calibration error (ECE) by about **76%**. ECE averages the absolute gaps between predicted and observed rates, weighting each group by its size. Maximum calibration error (MCE) is the largest gap. Lower values are better for both metrics and for the Brier score.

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

Resolution measures how well the groups separate higher-risk cases from lower-risk ones. Here the resolution ratio stayed near 51% while calibration improved. Compare the [Adult and fraud results](results/README.md) for examples where keeping the original probabilities makes sense.

### How the Advisor chooses

By default the [pipeline](calibration_framework/pipeline.py) uses 60% of rows to train the classifier, 20% to fit calibration methods and 20% to evaluate predictions. The [Advisor](calibration_framework/advisor.py) uses evaluation scores to rank methods. If you use that ranking to select a method, confirm its performance on fresh labeled data.

1. If the original ECE is below 0.02, the Advisor usually recommends keeping the model. A resolution ratio below 10% flags weak separation even when average error looks good.
2. It excludes isotonic regression with fewer than 1,000 calibration examples.
3. It flags methods with MCE above 0.5 and more than twice the safest alternative's MCE. A reduction in ECE of at least 60% over the best safe alternative can override exclusion with a warning.
4. It selects the lowest ECE among remaining candidates. Treat gaps based on fewer than 30 observations per group with caution.

### Two ways averages can mislead

**Rare outcomes.** In the [imbalance stress test](stress_imbalance.py), only 0.69% of cases were positive. ECE was just 0.00174, yet the resolution ratio was 2.46% and ROC AUC was 0.5865. A model can predict a low probability for almost everyone and still miss the people at greatest risk.

**Coverage by class.** In a 6,000-row random forest example with a 90% coverage target, conformal prediction included the true label in 91.3% of prediction sets overall but only 75.5% for the minority class. Class-conditional calibration raised minority coverage to 91%, with 90.3% overall coverage. The tradeoff was a larger mean set size, from 1.15 to 1.29 labels.

After installing the CLI below, compare the two runs.

```bash
calib-framework run --n-samples 6000 --model random_forest --conformal
calib-framework run --n-samples 6000 --model random_forest --conformal --conformal-mondrian
```

## Developer setup

For development without Docker, start at the repository root with Python 3.11 and Node.js 22. Stop any Compose instance using port 8000 first.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-api.txt -r requirements-dashboard.txt
pip install -e .
pytest tests/ -q
```

**CLI**

```bash
calib-framework run --n-samples 6000 --model random_forest
calib-framework run --csv data/yourfile.csv --target outcome --conformal
calib-framework leaderboard --n-samples 6000
```

**Web app** — Run each line in a separate terminal from the repository root. Activate the virtual environment in terminal 1. Open [Vite](http://localhost:5173) once both servers are ready. Vite forwards API requests to port 8000.

```bash
python -m uvicorn api.main:app --reload      # terminal 1
cd web && npm ci && npm run dev         # terminal 2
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

## Architecture

The [CLI](calibration_framework/cli.py), [Streamlit dashboard](dashboard/app.py) and [FastAPI backend](api/main.py) share the [Python engine](calibration_framework/). The [React client](web/src/) reads Advisor thresholds from `/api/capabilities`.

Optional language model explanations use computed metrics. The Advisor makes the recommendation. Without a key, the app uses a built-in explanation. Review [.env.example](.env.example) before enabling external services and keep your local `.env` out of Git.

## Known limits

The app evaluates batches of labeled binary outcomes. It does not monitor live drift. Better calibration can make probabilities more useful without improving classification accuracy.

## Verification

The [GitHub Actions workflow](.github/workflows/tests.yml) runs Python checks on 3.9, 3.11 and 3.12, type-checks and builds the React app, and checks that the Docker container serves the API and frontend.

For a separate browser check, leave Docker Compose running and open another terminal at the repository root with the Python environment activated. This check saves screenshots in `web/shots/`.

```bash
python -m pip install playwright
python -m playwright install chromium
CALIB_UI_BASE=http://127.0.0.1:8000 python web/verify_ui.py
```

## License

[MIT](LICENSE)
