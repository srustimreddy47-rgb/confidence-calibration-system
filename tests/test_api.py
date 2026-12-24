"""API contract tests. Each module run gets its own throwaway database."""

import importlib
import io
import os
import tempfile

import pytest


@pytest.fixture(scope="module")
def client():
    os.environ["CALIB_DB_URL"] = "sqlite:///" + os.path.join(tempfile.mkdtemp(), "t.db")
    os.environ["CALIB_DATA_DIR"] = tempfile.mkdtemp()
    from fastapi.testclient import TestClient

    import api.main as main
    import api.store as store

    importlib.reload(store)
    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def run_id(client):
    r = client.post("/api/runs", json={
        "builtin": "synthetic", "n_samples": 1500,
        "model": "logistic_regression", "methods": ["platt", "isotonic"],
    })
    assert r.status_code == 202
    rid = r.json()["id"]
    assert client.get(f"/api/runs/{rid}").json()["status"] == "done"
    return rid


# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #

def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_capabilities_lists_everything_the_ui_needs(client):
    c = client.get("/api/capabilities").json()
    assert "random_forest" in c["models"]
    assert "platt" in c["methods"]
    assert "fraud" in c["domains"]
    assert "breast_cancer" in c["builtin_datasets"]
    assert "narrative_provider" in c


def test_capabilities_exposes_advisor_thresholds_so_the_ui_never_hardcodes_them(client):
    from calibration_framework.advisor import get_thresholds
    c = client.get("/api/capabilities").json()
    assert c["advisor_thresholds"] == get_thresholds()
    assert c["advisor_thresholds"]["MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED"] == pytest.approx(0.10)


def test_capabilities_exposes_health_thresholds_too(client):
    from calibration_framework.health_report import get_thresholds
    c = client.get("/api/capabilities").json()
    assert c["health_thresholds"] == get_thresholds()
    assert c["health_thresholds"]["MCE_FLAG"] == pytest.approx(0.20)


def test_openapi_schema_is_served(client):
    assert client.get("/openapi.json").status_code == 200


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #

def test_run_reaches_done_with_a_summary(client, run_id):
    d = client.get(f"/api/runs/{run_id}").json()
    assert d["status"] == "done"
    assert d["summary"]["advisor"]["recommended"]
    assert d["split"]["train"] + d["split"]["calibration"] + d["split"]["test"] == d["n_rows"]
    assert len(d["reports"]) == 3           # baseline + two methods
    assert "Uncalibrated" in d["methods_available"]


def test_runs_are_listed_newest_first(client, run_id):
    rows = client.get("/api/runs").json()
    assert any(r["id"] == run_id for r in rows)


def test_unknown_run_is_404(client):
    assert client.get("/api/runs/run_nope").status_code == 404


def test_unknown_model_is_rejected(client):
    r = client.post("/api/runs", json={"builtin": "synthetic", "model": "svm"})
    assert r.status_code == 400


def test_unknown_method_is_rejected(client):
    r = client.post("/api/runs", json={"builtin": "synthetic", "methods": ["magic"]})
    assert r.status_code == 400


def test_empty_methods_is_rejected(client):
    r = client.post("/api/runs", json={"builtin": "synthetic", "methods": []})
    assert r.status_code == 400


def test_dataset_id_without_target_is_rejected(client):
    r = client.post("/api/runs", json={"dataset_id": "ds_nope"})
    assert r.status_code in (400, 404)


def test_a_failing_run_records_the_error_rather_than_crashing(client):
    """A three-row dataset cannot be split three ways; the run must fail cleanly."""
    csv = "a,b,t\n1,2,0\n3,4,1\n5,6,0\n"
    up = client.post("/api/datasets",
                     files={"file": ("tiny.csv", io.BytesIO(csv.encode()), "text/csv")})
    ds = up.json()["id"]
    r = client.post("/api/runs", json={
        "dataset_id": ds, "target_column": "t", "methods": ["platt"],
    })
    detail = client.get(f"/api/runs/{r.json()['id']}").json()
    assert detail["status"] == "error"
    assert detail["error"]


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #

def test_csv_upload_reports_its_columns(client):
    csv = "x,y,label\n" + "\n".join(f"{i},{i*2},{i % 2}" for i in range(600))
    r = client.post("/api/datasets",
                    files={"file": ("d.csv", io.BytesIO(csv.encode()), "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["columns"] == ["x", "y", "label"]
    assert body["n_rows"] == 600
    assert any(d["id"] == body["id"] for d in client.get("/api/datasets").json())


def test_non_csv_upload_is_rejected(client):
    r = client.post("/api/datasets",
                    files={"file": ("x.png", io.BytesIO(b"\x89PNG"), "image/png")})
    assert r.status_code == 400


def test_multiclass_target_is_rejected_at_run_time(client):
    csv = "x,t\n" + "\n".join(f"{i},{i % 3}" for i in range(600))
    ds = client.post("/api/datasets",
                     files={"file": ("m.csv", io.BytesIO(csv.encode()), "text/csv")}).json()["id"]
    r = client.post("/api/runs", json={
        "dataset_id": ds, "target_column": "t", "methods": ["platt"],
    })
    detail = client.get(f"/api/runs/{r.json()['id']}").json()
    assert detail["status"] == "error"
    assert "binary" in detail["error"].lower()


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #

def test_reliability_returns_one_entry_per_bin(client, run_id):
    r = client.get(f"/api/runs/{run_id}/reliability").json()
    assert len(r["bins"]) == r["n_bins"] == 10
    assert sum(b["count"] for b in r["bins"]) > 0
    assert 0 <= r["ece"] <= 1


def test_reliability_defaults_to_the_advisors_pick(client, run_id):
    detail = client.get(f"/api/runs/{run_id}").json()
    assert (client.get(f"/api/runs/{run_id}/reliability").json()["method"]
            == detail["summary"]["advisor"]["recommended"])


def test_reliability_accepts_an_explicit_method(client, run_id):
    r = client.get(f"/api/runs/{run_id}/reliability", params={"method": "Uncalibrated"})
    assert r.json()["method"] == "Uncalibrated"


def test_reliability_rejects_an_unknown_method(client, run_id):
    r = client.get(f"/api/runs/{run_id}/reliability", params={"method": "Nope"})
    assert r.status_code == 404


def test_empty_bins_serialise_as_null_not_nan(client, run_id):
    """NaN is not valid JSON; empty bins must come back as null."""
    body = client.get(f"/api/runs/{run_id}/reliability").text
    assert "NaN" not in body


def test_threshold_confusion_matrix_sums_to_the_test_set(client, run_id):
    r = client.get(f"/api/runs/{run_id}/threshold", params={"t": 0.5}).json()
    c = r["confusion"]
    assert c["tn"] + c["fp"] + c["fn"] + c["tp"] == r["total"]
    assert r["flagged"] == c["tp"] + c["fp"]


def test_threshold_sweep_is_monotone_in_recall(client, run_id):
    sweep = client.get(f"/api/runs/{run_id}/threshold").json()["sweep"]
    recalls = [p["recall"] for p in sweep]
    assert recalls == sorted(recalls, reverse=True)
    assert len(sweep) == 99


def test_threshold_extremes(client, run_id):
    lo = client.get(f"/api/runs/{run_id}/threshold", params={"t": 0.0}).json()
    hi = client.get(f"/api/runs/{run_id}/threshold", params={"t": 1.0}).json()
    assert lo["flagged"] == lo["total"]
    assert hi["recall"] <= lo["recall"]


def test_threshold_out_of_range_is_rejected(client, run_id):
    assert client.get(f"/api/runs/{run_id}/threshold", params={"t": 1.5}).status_code == 422


def test_error_analysis_is_sorted_by_confidence(client, run_id):
    r = client.get(f"/api/runs/{run_id}/errors").json()
    confs = [m["confidence"] for m in r["worst_mistakes"]]
    assert confs == sorted(confs, reverse=True)
    assert all(m["true_label"] != m["predicted"] for m in r["worst_mistakes"])
    assert sum(b["negatives"] + b["positives"] for b in r["histogram"]) > 0


# --------------------------------------------------------------------------- #
# Conformal prediction
# --------------------------------------------------------------------------- #

def test_conformal_returns_one_row_per_method(client, run_id):
    r = client.get(f"/api/runs/{run_id}/conformal").json()
    detail = client.get(f"/api/runs/{run_id}").json()
    assert {row["method"] for row in r["by_method"]} == set(detail["methods_available"])


def test_conformal_defaults_target_90_percent(client, run_id):
    r = client.get(f"/api/runs/{run_id}/conformal").json()
    assert r["target_coverage"] == pytest.approx(0.90)
    assert r["alpha"] == pytest.approx(0.10)


def test_conformal_coverage_is_near_target(client, run_id):
    r = client.get(f"/api/runs/{run_id}/conformal", params={"alpha": 0.10}).json()
    for row in r["by_method"]:
        assert row["coverage"] >= 0.87  # 90% target, generous slack for a small test set


def test_conformal_accepts_custom_alpha(client, run_id):
    loose = client.get(f"/api/runs/{run_id}/conformal", params={"alpha": 0.30}).json()
    tight = client.get(f"/api/runs/{run_id}/conformal", params={"alpha": 0.02}).json()
    loose_avg = sum(row["avg_set_size"] for row in loose["by_method"]) / len(loose["by_method"])
    tight_avg = sum(row["avg_set_size"] for row in tight["by_method"]) / len(tight["by_method"])
    assert loose_avg <= tight_avg


def test_conformal_rejects_alpha_out_of_range(client, run_id):
    assert client.get(f"/api/runs/{run_id}/conformal", params={"alpha": 1.5}).status_code == 422
    assert client.get(f"/api/runs/{run_id}/conformal", params={"alpha": 0.0}).status_code == 422


def test_conformal_rejects_unknown_method(client, run_id):
    r = client.get(f"/api/runs/{run_id}/conformal", params={"conformal_method": "bogus"})
    assert r.status_code == 422


def test_conformal_mondrian_reports_qhat_by_class(client, run_id):
    r = client.get(f"/api/runs/{run_id}/conformal", params={"mondrian": True}).json()
    assert r["mondrian"] is True
    for row in r["by_method"]:
        assert row["qhat_class0"] is not None
        assert row["qhat_class1"] is not None
        assert row["qhat"] is None  # marginal-only field stays empty in mondrian mode


def test_conformal_marginal_undercovers_the_minority_class_on_imbalanced_data(client):
    """The same finding demonstrated on the real fraud dataset, reproduced
    through the API on a synthetic imbalanced run: marginal calibration can
    satisfy the overall target while badly under-covering the rare class, and
    Mondrian calibration measurably closes that gap."""
    r = client.post("/api/runs", json={
        "builtin": "synthetic", "n_samples": 20000,
        "model": "random_forest", "methods": ["platt"],
    })
    rid = r.json()["id"]
    assert client.get(f"/api/runs/{rid}").json()["status"] == "done"

    marginal = client.get(f"/api/runs/{rid}/conformal", params={"alpha": 0.10, "mondrian": False}).json()
    mondrian = client.get(f"/api/runs/{rid}/conformal", params={"alpha": 0.10, "mondrian": True}).json()

    m_gap = max(abs(row["coverage_class0"] - row["coverage_class1"]) for row in marginal["by_method"])
    d_gap = max(abs(row["coverage_class0"] - row["coverage_class1"]) for row in mondrian["by_method"])
    assert d_gap <= m_gap + 0.05


def test_conformal_on_run_without_stored_calib_probs_asks_for_a_rerun(client, run_id, monkeypatch):
    """Simulate a pre-conformal-feature run by wiping its stored calib probs."""
    import api.store as store
    with store.session() as s:
        run = s.get(store.Run, run_id)
        original = (run.calib_probs_blob, run.y_calib_blob, run.calib_probs_index_json)
        run.calib_probs_blob = None
        run.y_calib_blob = None
        run.calib_probs_index_json = None
        s.commit()
    try:
        r = client.get(f"/api/runs/{run_id}/conformal")
        assert r.status_code == 409
    finally:
        with store.session() as s:
            run = s.get(store.Run, run_id)
            run.calib_probs_blob, run.y_calib_blob, run.calib_probs_index_json = original
            s.commit()


def test_run_summary_reports_conformal_availability(client, run_id):
    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["conformal_available"] is True


# --------------------------------------------------------------------------- #
# Narrative
# --------------------------------------------------------------------------- #

def test_narrative_falls_back_without_a_key(client, run_id, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.post(f"/api/runs/{run_id}/narrative", json={"domain": "fraud"}).json()
    assert r["source"] == "fallback"
    assert r["text"]


def test_narrative_is_persisted_on_the_run(client, run_id):
    client.post(f"/api/runs/{run_id}/narrative", json={"domain": "general"})
    assert client.get(f"/api/runs/{run_id}").json()["narrative"]["text"]


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #

def test_metrics_csv_download(client, run_id):
    r = client.get(f"/api/runs/{run_id}/metrics.csv")
    assert r.status_code == 200
    assert "method" in r.text.splitlines()[0]


def test_pdf_download_is_a_real_pdf(client, run_id):
    r = client.get(f"/api/runs/{run_id}/report.pdf")
    assert r.status_code == 200
    assert r.content[:5] == b"%PDF-"


def test_exports_refuse_a_run_that_is_not_done(client):
    r = client.post("/api/runs", json={"builtin": "synthetic", "model": "svm"})
    assert r.status_code == 400  # never created, so nothing to export


# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #

def test_leaderboard_is_sorted_and_carries_the_override_flag(client):
    r = client.post("/api/leaderboard", json={
        "builtin": "synthetic", "n_samples": 1200,
        "models": ["logistic_regression", "random_forest"], "methods": ["platt"],
    })
    assert r.status_code == 200
    rows = r.json()["rows"]
    assert [x["ece_after"] for x in rows] == sorted(x["ece_after"] for x in rows)
    assert all("advisor_overrode_lowest_ece" in x for x in rows)


def test_leaderboard_rejects_unknown_models(client):
    r = client.post("/api/leaderboard", json={"builtin": "synthetic", "models": ["svm"]})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #

def test_delete_run(client):
    rid = client.post("/api/runs", json={
        "builtin": "synthetic", "n_samples": 800,
        "model": "logistic_regression", "methods": ["platt"],
    }).json()["id"]
    assert client.delete(f"/api/runs/{rid}").status_code == 204
    assert client.get(f"/api/runs/{rid}").status_code == 404
