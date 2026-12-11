"""API contract tests: health, upload validation, and end-to-end scoring."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401
from fastapi.testclient import TestClient

from api.main import MAX_UPLOAD_BYTES, app

MODELS_READY = (Path("models") / "xgb_model.joblib").exists() and (Path("models") / "cnn_model.pt").exists()
requires_models = pytest.mark.skipif(not MODELS_READY, reason="trained models are not present")


def _transit_csv(period: float = 4.0, t0: float = 140.0, n: int = 3000) -> str:
    time = np.linspace(120.0, 200.0, n)
    phase_days = np.abs(((time - t0 + 0.5 * period) % period) - 0.5 * period)
    flux = 1.0 + 0.0005 * np.sin(2 * np.pi * time / 7.0)
    flux[phase_days <= 0.0625] -= 0.006
    frame = pd.DataFrame({"time": time, "flux": flux, "period": period})
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


@requires_models
def test_health_reports_loaded_models() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["cnn_loaded"] is True
    assert body["koi_catalog_rows"] > 0


@requires_models
def test_predict_upload_returns_full_payload() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict/upload",
            files={"file": ("curve.csv", _transit_csv(), "text/csv")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"PLANET", "FALSE POSITIVE"}
    assert 0.0 <= body["probabilities"]["ensemble"] <= 1.0
    assert body["confidence"] >= 0.5
    assert body["period_days"] == pytest.approx(4.0, rel=1e-6)
    assert len(body["raw_curve"]) > 0
    assert len(body["folded_curve"]) > 0
    assert len(body["local_view"]) > 0


@requires_models
def test_predict_upload_rejects_oversized_file() -> None:
    oversized = b"time,flux,period\n" + b"1,1,2\n" * (MAX_UPLOAD_BYTES // 6 + 10)
    with TestClient(app) as client:
        response = client.post(
            "/predict/upload",
            files={"file": ("big.csv", oversized, "text/csv")},
        )
    assert response.status_code == 413


@requires_models
def test_predict_upload_rejects_wrong_type_and_tiny_files() -> None:
    with TestClient(app) as client:
        bad_type = client.post(
            "/predict/upload",
            files={"file": ("payload.bin", b"MZ", "application/octet-stream")},
        )
        tiny = client.post(
            "/predict/upload",
            files={"file": ("tiny.csv", "time,flux\n1,1\n2,1\n", "text/csv")},
        )
        missing_period = client.post(
            "/predict/upload",
            files={"file": ("noperiod.csv", "time,flux\n" + "1,1\n" * 200, "text/csv")},
        )
    assert bad_type.status_code == 415
    assert tiny.status_code == 422
    assert missing_period.status_code == 422


@requires_models
def test_predict_koi_rejects_unknown_kepid() -> None:
    with TestClient(app) as client:
        response = client.post("/predict/koi", json={"kepid": 1})
    assert response.status_code == 404


def test_predict_koi_validates_payload() -> None:
    with TestClient(app) as client:
        response = client.post("/predict/koi", json={"kepid": -5})
    assert response.status_code == 422
