"""Streamlit dashboard for the Confidence Calibration Framework.

Six tabs: Overview, Before/After, Threshold Explorer, Error Analysis,
Leaderboard, Downloads. Everything here calls the same
``calibration_framework.pipeline`` functions the CLI uses, so the two
interfaces cannot drift apart.

Run with:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

# Allow `streamlit run dashboard/app.py` from the repo root without installing.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration_framework.advisor import recommend_calibration_method  # noqa: E402
from calibration_framework.conformal import (  # noqa: E402
    MIN_MONDRIAN_CLASS_SAMPLES,
    conformal_summary,
)
from calibration_framework.health_report import full_health_summary  # noqa: E402
from calibration_framework.methods import available_methods  # noqa: E402
from calibration_framework.metrics import bins_to_records, equal_width_bins  # noqa: E402
from calibration_framework.pipeline import (  # noqa: E402
    AVAILABLE_MODELS,
    DEFAULT_METHODS,
    UNCALIBRATED_NAME,
    load_breast_cancer_dataset,
    make_synthetic_dataset,
    prepare_frame,
    run_leaderboard,
    run_pipeline,
)
from calibration_framework.report_export import export_csv, export_pdf  # noqa: E402
from calibration_framework.visualization import (  # noqa: E402
    plot_confidence_histogram,
    plot_metric_comparison,
    plot_reliability_diagram,
    save_all_figures,
)

st.set_page_config(
    page_title="Confidence Calibration Framework",
    page_icon="🎯",
    layout="wide",
)

GRADE_COLORS = {"A": "#1a7f5a", "B": "#3f8f4f", "C": "#b58900", "D": "#c1660f", "F": "#c1443c"}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False)
def _synthetic(n_samples: int, seed: int):
    return make_synthetic_dataset(n_samples=n_samples, random_state=seed)


@st.cache_data(show_spinner=False)
def _breast_cancer():
    return load_breast_cancer_dataset()


@st.cache_data(show_spinner=False)
def _from_upload(raw: bytes, target: str):
    df = pd.read_csv(io.BytesIO(raw))
    return prepare_frame(df, target)


@st.cache_resource(show_spinner=False)
def _run(_X, _y, model_name, methods, seed, n_bins, sig):
    """``sig`` is a plain-value cache key; the leading underscores stop
    Streamlit trying to hash the frames themselves."""
    return run_pipeline(
        _X, _y, model_name=model_name, methods=list(methods),
        random_state=seed, n_bins=n_bins,
    )


@st.cache_data(show_spinner=False)
def _leaderboard(_X, _y, models, methods, seed, sig):
    return run_leaderboard(_X, _y, list(models), list(methods), random_state=seed)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

st.sidebar.title("🎯 Calibration")
st.sidebar.caption("When the model says 80%, is it right 80% of the time?")

source = st.sidebar.radio(
    "Dataset",
    ["Synthetic", "Breast Cancer (UCI)", "Upload CSV"],
    help="Binary classification only.",
)

X = y = None
dataset_name = "synthetic"
load_error = None

if source == "Synthetic":
    n_samples = st.sidebar.slider("Samples", 1000, 20000, 5000, step=1000)
    seed_data = st.sidebar.number_input("Data seed", value=42, step=1)
    X, y = _synthetic(int(n_samples), int(seed_data))
    dataset_name = f"synthetic ({n_samples} rows)"
elif source == "Breast Cancer (UCI)":
    X, y = _breast_cancer()
    dataset_name = "Breast Cancer Wisconsin (UCI)"
else:
    up = st.sidebar.file_uploader("CSV file", type=["csv"])
    if up is not None:
        raw = up.getvalue()
        try:
            head = pd.read_csv(io.BytesIO(raw), nrows=200)
        except Exception as exc:  # noqa: BLE001
            load_error = f"Could not read that CSV: {exc}"
            head = None
        if head is not None:
            target = st.sidebar.selectbox("Target column", list(head.columns))
            try:
                X, y = _from_upload(raw, target)
                dataset_name = up.name
            except Exception as exc:  # noqa: BLE001
                load_error = str(exc)
    else:
        st.sidebar.info("Upload a CSV to continue.")

st.sidebar.divider()
model_name = st.sidebar.selectbox(
    "Model", sorted(AVAILABLE_MODELS), index=sorted(AVAILABLE_MODELS).index("random_forest")
)
methods = st.sidebar.multiselect(
    "Calibration methods", available_methods(), default=list(DEFAULT_METHODS)
)
n_bins = st.sidebar.slider("Reliability bins", 5, 30, 10)
seed = int(st.sidebar.number_input("Run seed", value=42, step=1))

st.title("Confidence Calibration Framework")

if load_error:
    st.error(load_error)
    st.stop()
if X is None or y is None:
    st.info("Pick or upload a dataset in the sidebar to begin.")
    st.stop()
if not methods:
    st.warning("Select at least one calibration method in the sidebar.")
    st.stop()

sig = (dataset_name, int(X.shape[0]), int(X.shape[1]), model_name, tuple(methods), seed, n_bins)
with st.spinner("Training, calibrating, evaluating…"):
    result = _run(X, y, model_name, tuple(methods), seed, n_bins, sig)

summary = full_health_summary(
    result.reports, result.calib_set_size, n_test=len(result.y_test), n_bins=n_bins
)
advice = recommend_calibration_method(result.reports, result.calib_set_size)
baseline = result.report_by_name(UNCALIBRATED_NAME)
reports_df = pd.DataFrame(result.reports)

st.caption(
    f"**{dataset_name}** · {X.shape[0]:,} rows × {X.shape[1]} features · model **{model_name}** · "
    f"train/calib/test = {len(result.y_train):,}/{len(result.y_calib):,}/{len(result.y_test):,}"
)

tab_overview, tab_ba, tab_thresh, tab_err, tab_conformal, tab_board, tab_dl = st.tabs([
    "Overview", "Before / After", "Threshold Explorer",
    "Error Analysis", "Conformal Prediction", "Leaderboard", "Downloads",
])


# --------------------------------------------------------------------------- #
# 1. Overview
# --------------------------------------------------------------------------- #
with tab_overview:
    rec_grade = summary["recommended_grade"] or "-"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Health grade", rec_grade)
    c2.metric(
        "ECE",
        f"{advice.recommended_ece:.4f}" if advice.recommended_ece is not None else "-",
        delta=(
            f"{(advice.recommended_ece - baseline['ece']):+.4f}"
            if advice.recommended_ece is not None else None
        ),
        delta_color="inverse",
    )
    c3.metric(
        "Worst bucket (MCE)",
        f"{advice.recommended_mce:.4f}" if advice.recommended_mce is not None else "-",
    )
    c4.metric("AUC (unchanged by calibration)", f"{baseline['auc']:.4f}")

    st.subheader(f"Advisor recommends: {advice.recommended}")
    for line in advice.reasoning:
        st.markdown(f"- {line}")
    if advice.excluded:
        with st.expander("Excluded from consideration", expanded=True):
            for k, v in advice.excluded.items():
                st.markdown(f"- **{k}** — {v}")
    for w in advice.warnings:
        st.warning(w)
    for c in summary.get("caveats", []):
        st.info(c)

    st.subheader("All methods")
    grades = {g["method"]: g["grade"] for g in summary["grades"]}
    show_cols = [c for c in
                 ["method", "ece", "adaptive_ece", "mce", "brier", "resolution", "accuracy", "auc"]
                 if c in reports_df.columns]
    tbl = reports_df[show_cols].copy()
    tbl.insert(1, "grade", tbl["method"].map(grades))
    st.dataframe(
        tbl.style.format({c: "{:.4f}" for c in show_cols if c != "method"})
        .background_gradient(subset=["ece", "mce"], cmap="RdYlGn_r"),
        use_container_width=True, hide_index=True,
    )

    st.pyplot(plot_metric_comparison(result.reports), use_container_width=True)

    with st.expander("What am I looking at?"):
        st.markdown(
            "- **ECE** — average gap between stated confidence and observed accuracy. "
            "The headline number.\n"
            "- **Adaptive ECE** — the same idea with equal-population bins, so a few "
            "crowded bins can't dominate.\n"
            "- **MCE** — the *worst* bin's gap. A model can have a great ECE and still "
            "have one confidence band that is dangerously wrong.\n"
            "- **Resolution** — how much the model actually separates the classes. "
            "Near zero means calibration cannot save it.\n"
            "- **AUC** — ranking quality. Calibration is monotone, so this barely moves; "
            "that is the point. You get honest probabilities without losing discrimination."
        )


# --------------------------------------------------------------------------- #
# 2. Before / After
# --------------------------------------------------------------------------- #
with tab_ba:
    options = [m for m in result.method_names if m != UNCALIBRATED_NAME]
    default_idx = options.index(advice.recommended) if advice.recommended in options else 0
    chosen = st.selectbox("Compare against", options, index=default_idx)

    left, right = st.columns(2)
    with left:
        st.markdown("**Before — uncalibrated**")
        st.pyplot(
            plot_reliability_diagram(
                result.y_test, result.raw_prob_test, n_bins, "Uncalibrated"
            ),
            use_container_width=True,
        )
    with right:
        st.markdown(f"**After — {chosen}**")
        st.pyplot(
            plot_reliability_diagram(
                result.y_test, result.get_probs(chosen), n_bins, chosen
            ),
            use_container_width=True,
        )

    after = result.report_by_name(chosen)
    d1, d2, d3 = st.columns(3)
    d1.metric("ECE", f"{after['ece']:.4f}", f"{after['ece'] - baseline['ece']:+.4f}", delta_color="inverse")
    d2.metric("MCE", f"{after['mce']:.4f}", f"{after['mce'] - baseline['mce']:+.4f}", delta_color="inverse")
    d3.metric("Brier", f"{after['brier']:.4f}", f"{after['brier'] - baseline['brier']:+.4f}", delta_color="inverse")

    st.markdown("**Bin-level detail** — where the correction actually landed")
    b_before = pd.DataFrame(bins_to_records(equal_width_bins(result.y_test, result.raw_prob_test, n_bins)))
    b_after = pd.DataFrame(bins_to_records(equal_width_bins(result.y_test, result.get_probs(chosen), n_bins)))
    merged = pd.DataFrame({
        "bin": [f"{r.lower:.2f}–{r.upper:.2f}" for r in b_before.itertuples()],
        "n (before)": b_before["count"],
        "gap (before)": b_before["gap"],
        "n (after)": b_after["count"],
        "gap (after)": b_after["gap"],
    })
    st.dataframe(
        merged.style.format({"gap (before)": "{:+.4f}", "gap (after)": "{:+.4f}"}, na_rep="—"),
        use_container_width=True, hide_index=True,
    )
    st.caption("Positive gap = overconfident. Watch for a bin with a tiny **n** and a huge gap — that is what drives a bad MCE.")


# --------------------------------------------------------------------------- #
# 3. Threshold Explorer
# --------------------------------------------------------------------------- #
with tab_thresh:
    st.markdown(
        "Calibration does not change the *ranking* of predictions, so AUC is fixed. "
        "What it changes is what a given threshold **means**. Move the slider to see "
        "how the operating point shifts."
    )
    m_options = [UNCALIBRATED_NAME] + [m for m in result.method_names if m != UNCALIBRATED_NAME]
    pick = st.selectbox("Probabilities from", m_options,
                        index=m_options.index(advice.recommended) if advice.recommended in m_options else 0,
                        key="thresh_method")
    thr = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)

    probs = result.get_probs(pick)
    yt = np.asarray(result.y_test)
    pred = (probs >= thr).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Precision", f"{prec:.3f}")
    k2.metric("Recall", f"{rec:.3f}")
    k3.metric("F1", f"{f1:.3f}")
    k4.metric("Flagged positive", f"{tp + fp:,} / {len(yt):,}")

    st.markdown("**Confusion matrix**")
    st.dataframe(
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"],
        ),
        use_container_width=False,
    )

    sweep = pd.DataFrame({"threshold": np.linspace(0.01, 0.99, 99)})
    sweep["precision"] = [
        float(((probs >= t) & (yt == 1)).sum() / max(((probs >= t).sum()), 1)) for t in sweep.threshold
    ]
    sweep["recall"] = [
        float(((probs >= t) & (yt == 1)).sum() / max(int((yt == 1).sum()), 1)) for t in sweep.threshold
    ]
    st.line_chart(sweep.set_index("threshold"), height=280)


# --------------------------------------------------------------------------- #
# 4. Error Analysis
# --------------------------------------------------------------------------- #
with tab_err:
    pick_e = st.selectbox("Probabilities from", m_options,
                          index=m_options.index(advice.recommended) if advice.recommended in m_options else 0,
                          key="err_method")
    probs_e = result.get_probs(pick_e)
    yt = np.asarray(result.y_test)

    st.pyplot(plot_confidence_histogram(yt, probs_e, title=f"Confidence distribution — {pick_e}"),
              use_container_width=True)

    rep = result.report_by_name(pick_e)
    over = rep.get("overconfidence_ratio", float("nan"))
    st.markdown(
        f"**{over:.0%}** of this model's calibration error comes from *overconfidence* "
        f"— claiming more certainty than it earns. The remainder is underconfidence."
        if np.isfinite(over) else ""
    )

    st.subheader("Most confident mistakes")
    st.caption("These are the predictions that would hurt most in production: high stated confidence, wrong answer.")
    conf = np.where(probs_e >= 0.5, probs_e, 1 - probs_e)
    pred_e = (probs_e >= 0.5).astype(int)
    wrong = pred_e != yt
    err_df = pd.DataFrame({
        "index": np.arange(len(yt))[wrong],
        "true label": yt[wrong],
        "predicted": pred_e[wrong],
        "p(positive)": probs_e[wrong],
        "stated confidence": conf[wrong],
    }).sort_values("stated confidence", ascending=False).head(25)
    st.dataframe(
        err_df.style.format({"p(positive)": "{:.4f}", "stated confidence": "{:.4f}"}),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Brier decomposition")
    dec = pd.DataFrame([{
        "method": r["method"],
        "brier": r["brier"],
        "reliability (↓ better)": r["reliability"],
        "resolution (↑ better)": r["resolution"],
        "uncertainty (fixed)": r["uncertainty"],
    } for r in result.reports])
    st.dataframe(
        dec.style.format({c: "{:.4f}" for c in dec.columns if c != "method"}),
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "Brier ≈ reliability − resolution + uncertainty. If Brier improved because "
        "*reliability* fell, calibration did its job. If it improved while *resolution* "
        "also fell, the model just got blander."
    )


# --------------------------------------------------------------------------- #
# 5. Conformal Prediction
# --------------------------------------------------------------------------- #
with tab_conformal:
    st.markdown(
        "Calibration answers *\"is 80% actually 80%?\"* Conformal prediction answers a "
        "different question: *\"give me a set of labels that provably contains the true "
        "label at least (1 − α) of the time\"* — a finite-sample guarantee that holds "
        "regardless of how good the underlying probabilities are."
    )

    cc1, cc2, cc3 = st.columns(3)
    target_coverage = cc1.slider("Target coverage", 0.50, 0.99, 0.90, 0.01)
    conf_method = cc2.radio("Nonconformity score", ["lac", "aps"], horizontal=True,
                            help="LAC: tightest sets. APS: adapts set size to per-point uncertainty.")
    mondrian = cc3.checkbox(
        "Class-conditional (Mondrian)",
        help="Fit a separate threshold per class instead of one marginal threshold. "
             "Use this to check whether a rare class is being under-covered."
    )
    alpha = 1.0 - target_coverage

    base_rate = float(np.asarray(result.y_test).mean())
    if not mondrian and (base_rate < 0.05 or base_rate > 0.95):
        st.info(
            f"This dataset's positive rate is {base_rate:.2%}. On this much imbalance, a single "
            f"marginal threshold is estimated almost entirely from the majority class — try "
            f"enabling **Class-conditional (Mondrian)** above and compare the minority class's "
            f"coverage column."
        )

    rows = []
    all_warnings = []
    for name in result.method_names:
        if name == UNCALIBRATED_NAME:
            p_ca = result.raw_prob_calib
        else:
            p_ca = np.asarray(result.calibrators[name].transform(result.raw_prob_calib), dtype=float)
        p_te = result.get_probs(name)
        summary = conformal_summary(
            p_ca, result.y_calib, p_te, result.y_test,
            alpha=alpha, method=conf_method, mondrian=mondrian,
        )
        ev = summary["evaluation"]
        rows.append({
            "method": name,
            "coverage": ev["coverage"],
            "coverage (class 0)": ev["coverage_by_class"].get(0, float("nan")),
            "coverage (class 1)": ev["coverage_by_class"].get(1, float("nan")),
            "avg set size": ev["avg_set_size"],
            "singleton %": ev["singleton_rate"],
            "empty %": ev["empty_rate"],
        })
        all_warnings.extend(summary.get("warnings", []))

    conf_df = pd.DataFrame(rows)
    st.dataframe(
        conf_df.style.format({c: "{:.1%}" for c in conf_df.columns
                              if c not in ("method", "avg set size")}
                             | {"avg set size": "{:.3f}"})
        .background_gradient(subset=["coverage (class 0)", "coverage (class 1)"], cmap="RdYlGn",
                             vmin=0.0, vmax=1.0),
        use_container_width=True, hide_index=True,
    )

    for w in dict.fromkeys(all_warnings):
        st.warning(w)

    worst_class1 = conf_df["coverage (class 1)"].min()
    if worst_class1 < target_coverage - 0.05:
        st.error(
            f"Class 1 coverage falls as low as {worst_class1:.1%} against a {target_coverage:.0%} "
            f"target — the marginal guarantee is being met almost entirely by class 0. Enable "
            f"Class-conditional (Mondrian) calibration to fix this."
        )

    with st.expander("What am I looking at?"):
        st.markdown(
            "- **coverage** — fraction of test points whose true label was inside the predicted "
            "set. Should sit at or above the target coverage; that's the guarantee.\n"
            "- **coverage (class 0/1)** — the same, split by true label. Marginal calibration can "
            "satisfy the overall target while badly under-covering a rare class — this is the "
            "number that catches it.\n"
            "- **avg set size** — mean labels per prediction set. Close to 1.0 is informative; "
            "close to 2.0 means the model is essentially saying \"could be either\" every time "
            "— valid, but not useful.\n"
            "- **singleton %** — share of predictions that were a single, actionable label.\n"
            f"- Class-conditional (Mondrian) mode needs at least {MIN_MONDRIAN_CLASS_SAMPLES} "
            "calibration points *per class* to produce a trustworthy per-class threshold — with "
            "too few minority-class points the guarantee is nominal but noisy, which is exactly "
            "when this dashboard will warn you above."
        )


# --------------------------------------------------------------------------- #
# 6. Leaderboard
# --------------------------------------------------------------------------- #
with tab_board:
    st.markdown("Every model, ranked by calibration **after** its best safe fix.")
    chosen_models = st.multiselect(
        "Models to compare", sorted(AVAILABLE_MODELS), default=sorted(AVAILABLE_MODELS)
    )
    if st.button("Run leaderboard", type="primary") or st.session_state.get("_lb_done"):
        st.session_state["_lb_done"] = True
        if not chosen_models:
            st.warning("Pick at least one model.")
        else:
            with st.spinner("Running every model…"):
                rows = _leaderboard(
                    X, y, tuple(chosen_models), tuple(methods), seed,
                    (sig, tuple(chosen_models)),
                )
            lb = pd.DataFrame(rows)
            # Format float columns only -- the frame also carries string and
            # boolean columns that a numeric format string would choke on.
            float_cols = [c for c in lb.columns
                          if pd.api.types.is_float_dtype(lb[c])]
            st.dataframe(
                lb.style.format({c: "{:.4f}" for c in float_cols})
                .background_gradient(subset=["ece_after"], cmap="RdYlGn_r"),
                use_container_width=True, hide_index=True,
            )
            if lb["advisor_overrode_lowest_ece"].any():
                st.caption(
                    "⚠️ For the rows marked **advisor_overrode_lowest_ece**, the "
                    "lowest-ECE method was rejected on safety grounds — see "
                    "`lowest_ece_method` for what plain `min(ECE)` would have picked."
                )
            st.bar_chart(
                lb.set_index("model")[["ece_before", "ece_after"]],
                height=320, stack=False,
            )
    else:
        st.info("Press **Run leaderboard** — this trains every selected model, so it takes a moment.")


# --------------------------------------------------------------------------- #
# 6. Downloads
# --------------------------------------------------------------------------- #
with tab_dl:
    st.markdown("Export this run as a metrics CSV or a full PDF report.")
    outdir = tempfile.mkdtemp(prefix="calib_")

    csv_path = export_csv(result, os.path.join(outdir, "metrics.csv"))
    with open(csv_path, "rb") as fh:
        st.download_button(
            "⬇️ Metrics CSV", fh.read(), file_name="calibration_metrics.csv",
            mime="text/csv", use_container_width=True,
        )

    if st.button("Build PDF report", use_container_width=True):
        with st.spinner("Rendering figures and PDF…"):
            figs = save_all_figures(result, outdir, n_bins=n_bins)
            pdf_path = export_pdf(
                result, os.path.join(outdir, "calibration_report.pdf"),
                dataset_name=dataset_name, figure_paths=figs,
            )
        with open(pdf_path, "rb") as fh:
            st.download_button(
                "⬇️ Calibration report (PDF)", fh.read(),
                file_name="calibration_report.pdf", mime="application/pdf",
                use_container_width=True,
            )
        st.success("PDF ready.")

    st.divider()
    st.markdown("**Raw metrics**")
    st.dataframe(reports_df, use_container_width=True, hide_index=True)
