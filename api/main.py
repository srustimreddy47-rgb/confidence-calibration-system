"""FastAPI service over the calibration pipeline.

There is exactly one implementation of train -> calibrate -> evaluate, in
``calibration_framework.pipeline``. This module is a transport layer over it and
contains no calibration logic of its own -- the CLI, the Streamlit dashboard and
this API cannot drift apart because none of them own the maths.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from typing import List, Optional

import numpy as np
import pandas as pd
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from calibration_framework import __version__
from calibration_framework.metrics import (
    equal_width_bins,
    expected_calibration_error,
    maximum_calibration_error,
)
from calibration_framework.methods import available_methods
from calibration_framework.narrative import DOMAINS, generate_narrative, _resolve_provider
from calibration_framework.advisor import get_thresholds as get_advisor_thresholds
from calibration_framework.pipeline import (
    AVAILABLE_MODELS,
    UNCALIBRATED_NAME,
    load_breast_cancer_dataset,
    load_csv_dataset,
    make_synthetic_dataset,
    run_leaderboard,
    run_pipeline,
)
from calibration_framework.conformal import conformal_summary
from calibration_framework.health_report import full_health_summary
from calibration_framework.health_report import get_thresholds as get_health_thresholds
from calibration_framework.report_export import export_csv, export_pdf
from calibration_framework.visualization import save_all_figures

from . import store
from .schemas import (
    Capabilities, ConformalMethodOut, ConformalOut, DatasetOut, ErrorAnalysisOut, LeaderboardOut,
    LeaderboardRequest, NarrativeOut, NarrativeRequest, ReliabilityOut, RunCreate, RunDetail,
    RunSummary, ThresholdOut,
)

BUILTINS = ["synthetic", "breast_cancer"]

@asynccontextmanager
async def lifespan(_app):
    store.init_db()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Confidence Calibration Framework API",
    version=__version__,
    description="Measure, fix and prove confidence calibration for binary classifiers.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=json.loads(os.environ.get("CALIB_CORS_ORIGINS", '["*"]')),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)





# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/capabilities", response_model=Capabilities)
def capabilities():
    provider, _, model = _resolve_provider()
    return Capabilities(
        models=sorted(AVAILABLE_MODELS),
        methods=available_methods(),
        domains=sorted(DOMAINS),
        builtin_datasets=BUILTINS,
        narrative_provider=f"{provider}:{model}" if provider else None,
        advisor_thresholds=get_advisor_thresholds(),
        health_thresholds=get_health_thresholds(),
    )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #

@app.post("/api/datasets", response_model=DatasetOut)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".csv", ".tsv")):
        raise HTTPException(400, "Upload a .csv or .tsv file.")
    store.init_db()
    ds_id = store.new_id("ds")
    path = os.path.join(store.DATA_DIR, f"{ds_id}.csv")
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        head = pd.read_csv(path, nrows=5000)
    except Exception as exc:  # noqa: BLE001
        os.remove(path)
        raise HTTPException(400, f"Could not parse that CSV: {exc}") from exc

    n_rows = sum(1 for _ in open(path, "rb")) - 1
    with store.session() as s:
        ds = store.Dataset(
            id=ds_id, name=file.filename, path=path,
            n_rows=max(n_rows, 0), n_cols=head.shape[1],
            columns_json=json.dumps([str(c) for c in head.columns]),
        )
        s.add(ds); s.commit()
        return DatasetOut(**ds.to_dict())


@app.get("/api/datasets", response_model=List[DatasetOut])
def list_datasets():
    store.init_db()
    with store.session() as s:
        rows = s.query(store.Dataset).order_by(store.Dataset.created_at.desc()).all()
        return [DatasetOut(**d.to_dict()) for d in rows]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _resolve_dataset(spec: RunCreate):
    """-> (X, y, display_name). Raises HTTPException on bad input."""
    if spec.dataset_id:
        with store.session() as s:
            ds = s.get(store.Dataset, spec.dataset_id)
        if ds is None:
            raise HTTPException(404, f"No dataset {spec.dataset_id}.")
        if not spec.target_column:
            raise HTTPException(400, "target_column is required with dataset_id.")
        try:
            X, y = load_csv_dataset(ds.path, spec.target_column)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return X, y, ds.name

    builtin = spec.builtin or "synthetic"
    if builtin == "breast_cancer":
        X, y = load_breast_cancer_dataset()
        return X, y, "Breast Cancer Wisconsin (UCI)"
    if builtin == "synthetic":
        X, y = make_synthetic_dataset(n_samples=spec.n_samples, random_state=spec.seed)
        return X, y, f"synthetic ({spec.n_samples} rows)"
    raise HTTPException(400, f"Unknown builtin dataset {builtin!r}.")


def _validate(spec: RunCreate):
    # Client errors are rejected synchronously; only genuine pipeline failures
    # are allowed to surface as a failed run.
    if spec.dataset_id and not spec.target_column:
        raise HTTPException(400, "target_column is required with dataset_id.")
    if spec.builtin and spec.builtin not in BUILTINS and not spec.dataset_id:
        raise HTTPException(400, f"Unknown builtin dataset {spec.builtin!r}.")
    if spec.model not in AVAILABLE_MODELS:
        raise HTTPException(400, f"Unknown model {spec.model!r}.")
    unknown = [m for m in spec.methods if m not in available_methods()]
    if unknown:
        raise HTTPException(400, f"Unknown calibration method(s): {unknown}.")
    if not spec.methods:
        raise HTTPException(400, "Pick at least one calibration method.")


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #

def _execute(run_id: str, spec: RunCreate):
    """Background worker. Every exit path writes a terminal status."""
    with store.session() as s:
        run = s.get(store.Run, run_id)
        run.status = "running"
        s.commit()

    try:
        X, y, name = _resolve_dataset(spec)
        result = run_pipeline(
            X, y, model_name=spec.model, methods=spec.methods,
            random_state=spec.seed, n_bins=spec.n_bins,
        )
        summary = full_health_summary(
            result.reports, result.calib_set_size,
            n_test=len(result.y_test), n_bins=spec.n_bins,
        )
        probs = {UNCALIBRATED_NAME: result.raw_prob_test}
        probs.update(result.calibrated_prob_test)

        calib_probs = {UNCALIBRATED_NAME: result.raw_prob_calib}
        for cname, calibrator in result.calibrators.items():
            calib_probs[cname] = np.asarray(calibrator.transform(result.raw_prob_calib), dtype=float)

        with store.session() as s:
            run = s.get(store.Run, run_id)
            run.dataset_name = name
            run.n_rows = int(X.shape[0])
            run.n_features = int(X.shape[1])
            run.n_train = int(len(result.y_train))
            run.n_calib = int(len(result.y_calib))
            run.n_test = int(len(result.y_test))
            run.base_rate = float(np.asarray(result.y_test).mean())
            run.reports_json = json.dumps(result.reports, default=float)
            run.summary_json = json.dumps(summary, default=float)
            store.save_probs(run, result.y_test, probs)
            store.save_calib_probs(run, result.y_calib, calib_probs)
            run.status = "done"
            run.finished_at = store._now()
            s.commit()
    except HTTPException as exc:
        _fail(run_id, exc.detail)
    except Exception as exc:  # noqa: BLE001
        _fail(run_id, f"{type(exc).__name__}: {exc}")


def _fail(run_id, message):
    with store.session() as s:
        run = s.get(store.Run, run_id)
        run.status = "error"
        run.error = str(message)
        run.finished_at = store._now()
        s.commit()


@app.post("/api/runs", response_model=RunSummary, status_code=202)
def create_run(spec: RunCreate, background: BackgroundTasks):
    _validate(spec)
    store.init_db()
    run_id = store.new_id("run")
    with store.session() as s:
        s.add(store.Run(
            id=run_id, status="queued",
            dataset_name=spec.builtin or "pending",
            dataset_id=spec.dataset_id, builtin=spec.builtin,
            target_column=spec.target_column,
            model_name=spec.model, methods_json=json.dumps(spec.methods),
            n_bins=spec.n_bins, seed=spec.seed,
        ))
        s.commit()
    background.add_task(_execute, run_id, spec)
    with store.session() as s:
        return RunSummary(**s.get(store.Run, run_id).to_summary_dict())


@app.get("/api/runs", response_model=List[RunSummary])
def list_runs(limit: int = Query(50, ge=1, le=200)):
    store.init_db()
    with store.session() as s:
        rows = s.query(store.Run).order_by(store.Run.created_at.desc()).limit(limit).all()
        return [RunSummary(**r.to_summary_dict()) for r in rows]


def _get_run(run_id: str):
    with store.session() as s:
        run = s.get(store.Run, run_id)
    if run is None:
        raise HTTPException(404, f"No run {run_id}.")
    return run


def _require_done(run):
    if run.status != "done":
        raise HTTPException(
            409, f"Run {run.id} is {run.status}" + (f": {run.error}" if run.error else ".")
        )


@app.get("/api/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str):
    return RunDetail(**_get_run(run_id).to_full_dict())


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: str):
    with store.session() as s:
        run = s.get(store.Run, run_id)
        if run is None:
            raise HTTPException(404, f"No run {run_id}.")
        s.delete(run); s.commit()


def _probs_for(run, method: Optional[str]):
    probs = store.load_probs(run)
    if not probs:
        raise HTTPException(409, "This run has no stored probabilities.")
    if method is None:
        summary = json.loads(run.summary_json)
        method = summary["advisor"]["recommended"]
    if method not in probs:
        raise HTTPException(404, f"No probabilities for {method!r}. Have: {list(probs)}")
    return method, np.asarray(probs[method], dtype=float)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #

@app.get("/api/runs/{run_id}/reliability", response_model=ReliabilityOut)
def reliability(run_id: str, method: Optional[str] = None):
    run = _get_run(run_id); _require_done(run)
    name, p = _probs_for(run, method)
    y = store.load_y_test(run)
    bins = equal_width_bins(y, p, run.n_bins)
    return ReliabilityOut(
        method=name,
        n_bins=run.n_bins,
        ece=expected_calibration_error(y, p, run.n_bins),
        mce=maximum_calibration_error(y, p, run.n_bins),
        bins=[
            {
                "lower": b.lower, "upper": b.upper, "count": b.count,
                "mean_confidence": None if b.count == 0 else b.mean_confidence,
                "mean_accuracy": None if b.count == 0 else b.mean_accuracy,
                "gap": None if b.count == 0 else b.gap,
            }
            for b in bins
        ],
    )


def _prf(y, p, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, tn, prec, rec, f1


@app.get("/api/runs/{run_id}/threshold", response_model=ThresholdOut)
def threshold(run_id: str, method: Optional[str] = None,
              t: float = Query(0.5, ge=0.0, le=1.0)):
    run = _get_run(run_id); _require_done(run)
    name, p = _probs_for(run, method)
    y = np.asarray(store.load_y_test(run))
    tp, fp, fn, tn, prec, rec, f1 = _prf(y, p, t)

    sweep = []
    for ti in np.linspace(0.01, 0.99, 99):
        _, _, _, _, pr, rc, ff = _prf(y, p, ti)
        sweep.append({"threshold": float(ti), "precision": pr, "recall": rc, "f1": ff})

    return ThresholdOut(
        method=name, threshold=t, precision=prec, recall=rec, f1=f1,
        flagged=tp + fp, total=int(y.size),
        confusion={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        sweep=sweep,
    )


@app.get("/api/runs/{run_id}/errors", response_model=ErrorAnalysisOut)
def errors(run_id: str, method: Optional[str] = None,
           limit: int = Query(25, ge=1, le=200), n_bins: int = Query(20, ge=5, le=50)):
    run = _get_run(run_id); _require_done(run)
    name, p = _probs_for(run, method)
    y = np.asarray(store.load_y_test(run))

    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    histogram = [
        {
            "lower": float(edges[b]), "upper": float(edges[b + 1]),
            "negatives": int(((idx == b) & (y == 0)).sum()),
            "positives": int(((idx == b) & (y == 1)).sum()),
        }
        for b in range(n_bins)
    ]

    pred = (p >= 0.5).astype(int)
    conf = np.where(p >= 0.5, p, 1 - p)
    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.argsort(-conf[wrong])][:limit]

    reports = json.loads(run.reports_json)
    rep = next((r for r in reports if r["method"] == name), None)

    return ErrorAnalysisOut(
        method=name,
        overconfidence_ratio=(rep or {}).get("overconfidence_ratio"),
        histogram=histogram,
        worst_mistakes=[
            {
                "index": int(i), "true_label": int(y[i]), "predicted": int(pred[i]),
                "probability": float(p[i]), "confidence": float(conf[i]),
            }
            for i in wrong
        ],
    )


# --------------------------------------------------------------------------- #
# Conformal prediction
# --------------------------------------------------------------------------- #

@app.get("/api/runs/{run_id}/conformal", response_model=ConformalOut)
def conformal(
    run_id: str,
    alpha: float = Query(0.10, gt=0.0, lt=1.0, description="Miss rate; 0.10 targets 90% coverage."),
    conformal_method: str = Query("lac", pattern="^(lac|aps)$"),
    mondrian: bool = Query(False, description="Class-conditional thresholds instead of one marginal threshold."),
):
    run = _get_run(run_id); _require_done(run)
    calib_probs = store.load_calib_probs(run)
    y_calib = store.load_y_calib(run)
    test_probs = store.load_probs(run)
    y_test = store.load_y_test(run)
    if not calib_probs:
        raise HTTPException(
            409,
            "This run predates conformal prediction support and has no stored "
            "calibration-set probabilities. Start a new run to use this endpoint.",
        )

    rows = []
    all_warnings: List[str] = []
    for name, p_ca in calib_probs.items():
        p_te = test_probs.get(name)
        if p_te is None:
            continue
        summary = conformal_summary(
            p_ca, y_calib, p_te, y_test, alpha=alpha, method=conformal_method, mondrian=mondrian
        )
        ev = summary["evaluation"]
        qhat_by_class = summary.get("qhat_by_class") or {}
        rows.append(ConformalMethodOut(
            method=name,
            coverage=ev["coverage"],
            coverage_class0=ev["coverage_by_class"].get(0, float("nan")),
            coverage_class1=ev["coverage_by_class"].get(1, float("nan")),
            avg_set_size=ev["avg_set_size"],
            singleton_rate=ev["singleton_rate"],
            empty_rate=ev["empty_rate"],
            qhat=summary.get("qhat"),
            qhat_class0=qhat_by_class.get(0),
            qhat_class1=qhat_by_class.get(1),
        ))
        all_warnings.extend(summary.get("warnings", []))

    return ConformalOut(
        alpha=alpha,
        target_coverage=1.0 - alpha,
        conformal_method=conformal_method,
        mondrian=mondrian,
        by_method=rows,
        warnings=list(dict.fromkeys(all_warnings)),
    )


# --------------------------------------------------------------------------- #
# Narrative
# --------------------------------------------------------------------------- #

@app.post("/api/runs/{run_id}/narrative", response_model=NarrativeOut)
def narrative(run_id: str, req: NarrativeRequest):
    run = _get_run(run_id); _require_done(run)
    summary = json.loads(run.summary_json)
    out = generate_narrative(summary, dataset_name=run.dataset_name, domain=req.domain)
    with store.session() as s:
        r = s.get(store.Run, run_id)
        r.narrative_json = json.dumps(out.to_dict())
        s.commit()
    return NarrativeOut(**out.to_dict())


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #

class _ExportShim:
    """``export_csv``/``export_pdf`` want a PipelineResult-shaped object.

    Rehydrating a whole PipelineResult from the database would mean storing the
    fitted model; everything the exporters actually touch is right here.
    """

    def __init__(self, run):
        self.reports = json.loads(run.reports_json)
        self.calib_set_size = run.n_calib
        self.model_name = run.model_name
        self.y_test = store.load_y_test(run)
        probs = store.load_probs(run)
        self.raw_prob_test = probs.get(UNCALIBRATED_NAME)
        self.calibrated_prob_test = {
            k: v for k, v in probs.items() if k != UNCALIBRATED_NAME
        }
        self.n_bins = run.n_bins


@app.get("/api/runs/{run_id}/metrics.csv")
def metrics_csv(run_id: str):
    run = _get_run(run_id); _require_done(run)
    out = os.path.join(tempfile.mkdtemp(prefix="calib_"), "metrics.csv")
    export_csv(_ExportShim(run), out)
    return FileResponse(out, media_type="text/csv", filename="calibration_metrics.csv")


@app.get("/api/runs/{run_id}/report.pdf")
def report_pdf(run_id: str):
    run = _get_run(run_id); _require_done(run)
    tmp = tempfile.mkdtemp(prefix="calib_")
    shim = _ExportShim(run)
    figs = save_all_figures(shim, tmp, n_bins=run.n_bins)
    out = os.path.join(tmp, "calibration_report.pdf")
    export_pdf(shim, out, dataset_name=run.dataset_name, figure_paths=figs)
    return FileResponse(out, media_type="application/pdf",
                        filename="calibration_report.pdf")


# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #

@app.post("/api/leaderboard", response_model=LeaderboardOut)
def leaderboard(spec: LeaderboardRequest):
    _validate(spec)
    unknown = [m for m in spec.models if m not in AVAILABLE_MODELS]
    if unknown:
        raise HTTPException(400, f"Unknown model(s): {unknown}.")
    X, y, name = _resolve_dataset(spec)
    rows = run_leaderboard(X, y, spec.models, spec.methods, random_state=spec.seed)
    return LeaderboardOut(dataset_name=name, rows=rows)


# --------------------------------------------------------------------------- #
# Static frontend
# --------------------------------------------------------------------------- #
#
# In development the React app runs on Vite and proxies /api here, so this block
# does nothing. In the single-image deployment the built bundle is copied to
# web/dist and FastAPI serves it: one container, one origin, no CORS.

_WEB_DIST = os.environ.get("CALIB_WEB_DIST") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "dist"
)

if os.path.isdir(_WEB_DIST):
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    app.mount("/assets", StaticFiles(directory=os.path.join(_WEB_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        """Client-side routing: anything not under /api falls back to index.html
        so a deep link like /runs/run_abc123 survives a hard refresh."""
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        candidate = os.path.normpath(os.path.join(_WEB_DIST, full_path))
        if (
            full_path
            and candidate.startswith(_WEB_DIST)   # no path traversal
            and os.path.isfile(candidate)
        ):
            return FileResponse(candidate)
        with open(os.path.join(_WEB_DIST, "index.html"), encoding="utf-8") as fh:
            return HTMLResponse(fh.read())
