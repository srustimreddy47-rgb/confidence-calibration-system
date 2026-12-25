# Saved results

Each folder is the output of one `calib-framework run` (or the web app) on a 60 / 20 / 20
train / calibration / test split. **Every number is measured on the test split** — the part
neither the classifier nor the calibrator ever saw.

| Folder | Data | Model | What it shows |
|---|---|---|---|
| `synthetic_6000_rf/` | synthetic, 6,000 rows | random forest | The headline demo run (`calib-framework run --n-samples 6000 --model random_forest`). Uncalibrated ECE 0.1098 → Beta 0.0265. |
| `synthetic/` | synthetic, 5,000 rows | random forest | A second synthetic run; the Advisor picks Isotonic here. |
| `adult_*` | public Adult income data | logistic regression, random forest, gradient boosting | A real dataset where models are *already* well calibrated. |
| `fraud_*` | public credit-card fraud data (~0.17% positive) | logistic regression, random forest, gradient boosting | Extreme class imbalance on real data. |

Large PDFs/plots are kept only for the two synthetic runs and `adult_gradient_boosting`; the other
folders hold `metrics.csv` only. The raw datasets are **not** in this repo (too large) — put your own CSV
in `data/` and use `calib-framework run --csv data/yourfile.csv --target <column>`.

## What the real-data runs say (honestly)

- On all six Adult / fraud runs the *uncalibrated* model already has ECE below 0.02, so the Advisor's
  first rule fires and recommends **leaving the model uncalibrated**.
- Calibrating is not free. On fraud / random forest, Platt scaling moved ECE from 0.0003 to 0.0017
  and roughly doubled the worst-bucket error (MCE 0.33 → 0.69). The tool reports this instead of hiding it.
- Platt and temperature scaling are monotone, so they leave AUC unchanged. Isotonic is a step function
  that can merge or reorder ties, so its AUC can move (on fraud / gradient boosting it moved from 0.775 to 0.852).

Re-generate any folder with the CLI; numbers can shift slightly between library versions.
