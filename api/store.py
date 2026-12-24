"""Persistence for runs and uploaded datasets.

SQLite through SQLAlchemy. Deliberately not Postgres and deliberately not
Celery + Redis: a single-process job table is the right size for this service,
and reaching for a broker here would be architecture theatre.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import uuid

import numpy as np
from sqlalchemy import (
    Column, DateTime, Float, Integer, LargeBinary, String, Text, create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

DB_URL = os.environ.get("CALIB_DB_URL", "sqlite:///./calibration.db")
DATA_DIR = os.environ.get("CALIB_DATA_DIR", "./.calib_data")

engine = create_engine(
    DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {}
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


def _now():
    return dt.datetime.now(dt.timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    path = Column(String, nullable=False)
    n_rows = Column(Integer, nullable=False)
    n_cols = Column(Integer, nullable=False)
    columns_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=_now)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "columns": json.loads(self.columns_json),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True)
    status = Column(String, nullable=False, default="queued")  # queued|running|done|error
    error = Column(Text)

    dataset_name = Column(String, nullable=False)
    dataset_id = Column(String)
    builtin = Column(String)
    target_column = Column(String)

    model_name = Column(String, nullable=False)
    methods_json = Column(Text, nullable=False)
    n_bins = Column(Integer, default=10)
    seed = Column(Integer, default=42)

    n_rows = Column(Integer)
    n_features = Column(Integer)
    n_train = Column(Integer)
    n_calib = Column(Integer)
    n_test = Column(Integer)
    base_rate = Column(Float)

    reports_json = Column(Text)
    summary_json = Column(Text)
    narrative_json = Column(Text)

    # test-set arrays, so threshold/sweep endpoints stay exact after a restart
    y_test_blob = Column(LargeBinary)
    probs_blob = Column(LargeBinary)
    probs_index_json = Column(Text)

    # calibration-set arrays, needed to fit a conformal threshold on demand.
    # Absent on runs created before conformal support existed; the endpoint
    # handles that by asking for a re-run rather than failing opaquely.
    y_calib_blob = Column(LargeBinary)
    calib_probs_blob = Column(LargeBinary)
    calib_probs_index_json = Column(Text)

    created_at = Column(DateTime, default=_now)
    finished_at = Column(DateTime)

    def to_summary_dict(self):
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "dataset_name": self.dataset_name,
            "model": self.model_name,
            "methods": json.loads(self.methods_json),
            "n_bins": self.n_bins,
            "seed": self.seed,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "split": (
                {"train": self.n_train, "calibration": self.n_calib, "test": self.n_test}
                if self.n_test else None
            ),
            "base_rate": self.base_rate,
            "conformal_available": bool(self.calib_probs_blob),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }

    def to_full_dict(self):
        d = self.to_summary_dict()
        d["reports"] = json.loads(self.reports_json) if self.reports_json else None
        d["summary"] = json.loads(self.summary_json) if self.summary_json else None
        d["narrative"] = json.loads(self.narrative_json) if self.narrative_json else None
        d["methods_available"] = list(load_probs(self)) if self.probs_blob else []
        return d


# --------------------------------------------------------------------------- #
# Array (de)serialisation -- exact, compact, and restart-safe
# --------------------------------------------------------------------------- #

def dump_array(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    return buf.getvalue()


def load_array(blob: bytes):
    return np.load(io.BytesIO(blob), allow_pickle=False)


def save_probs(run: Run, y_test, probs_by_method: dict):
    """``probs_by_method`` maps display name -> 1-D float array."""
    names = list(probs_by_method)
    stacked = np.vstack([np.asarray(probs_by_method[n], dtype=np.float32) for n in names])
    run.y_test_blob = dump_array(np.asarray(y_test, dtype=np.int8))
    run.probs_blob = dump_array(stacked)
    run.probs_index_json = json.dumps(names)


def load_probs(run: Run) -> dict:
    if not run.probs_blob:
        return {}
    names = json.loads(run.probs_index_json)
    stacked = load_array(run.probs_blob)
    return {n: stacked[i] for i, n in enumerate(names)}


def load_y_test(run: Run):
    return load_array(run.y_test_blob) if run.y_test_blob else None


def save_calib_probs(run: Run, y_calib, probs_by_method: dict):
    """Same shape as ``save_probs``, but for the calibration set. Needed to
    fit a conformal threshold on demand without re-running the pipeline."""
    names = list(probs_by_method)
    stacked = np.vstack([np.asarray(probs_by_method[n], dtype=np.float32) for n in names])
    run.y_calib_blob = dump_array(np.asarray(y_calib, dtype=np.int8))
    run.calib_probs_blob = dump_array(stacked)
    run.calib_probs_index_json = json.dumps(names)


def load_calib_probs(run: Run) -> dict:
    if not run.calib_probs_blob:
        return {}
    names = json.loads(run.calib_probs_index_json)
    stacked = load_array(run.calib_probs_blob)
    return {n: stacked[i] for i, n in enumerate(names)}


def load_y_calib(run: Run):
    return load_array(run.y_calib_blob) if run.y_calib_blob else None


def init_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    Base.metadata.create_all(engine)


def session():
    return SessionLocal()
