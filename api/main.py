"""FastAPI service that scores Kepler Objects of Interest with the trained models.

Endpoints
---------
GET  /health           service + model availability
POST /predict/koi      score a KOI by KIC id (light curve fetched from MAST and cached)
POST /predict/upload   score a user-supplied CSV of (time, flux, period)

Models are loaded once during startup and reused. Uploads are size-, type- and
content-validated before parsing, and both prediction endpoints are rate limited.
"""

from __future__ import annotations

import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import src  # noqa: F401  # native runtime guard must precede torch/xgboost imports
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from api.catalog import load_koi_catalog
from api.rate_limit import SlidingWindowRateLimiter
from api.schemas import (
    CurvePoint,
    HealthResponse,
    KOIPredictRequest,
    ModelProbabilities,
    PredictionResponse,
)
from src.config import LIGHTCURVE_CACHE_DIR
from src.download_lightcurves import fetch_star_lightcurve
from src.inference import (
    build_views,
    catalog_row_for_kepid,
    estimate_transit_features,
    load_model_bundle,
    predict_koi,
)
from src.lc_utils import downsample_for_plot

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("api.main")

API_VERSION = "1.0.0"

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MIN_UPLOAD_ROWS = 50
MAX_UPLOAD_ROWS = 500_000
MAX_PERIOD_DAYS = 1_000.0
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
ALLOWED_UPLOAD_TYPES = {"text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"}
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if origin.strip()
]

TIME_COLUMNS = ("time", "bjd", "bkjd", "time_days")
FLUX_COLUMNS = ("flux", "flux_norm", "pdcsap_flux", "normalized_flux", "sap_flux")
PERIOD_COLUMNS = ("period", "period_days", "koi_period")
T0_COLUMNS = ("t0", "t0_bkjd", "epoch", "koi_time0bk")
DURATION_COLUMNS = ("duration", "duration_hours", "koi_duration")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and catalog once, before the first request is served."""
    logger.info("Loading models from %s", os.getenv("MODELS_DIR", "models/"))
    app.state.bundle = load_model_bundle(require_cnn=True)
    app.state.catalog = load_koi_catalog()
    app.state.limiter = SlidingWindowRateLimiter(
        max_requests=RATE_LIMIT_PER_MINUTE, window_seconds=60.0
    )
    logger.info("Startup complete (rate limit %d/min per client)", RATE_LIMIT_PER_MINUTE)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Exoplanet Classifier API",
    description="Classify Kepler Objects of Interest as CONFIRMED planets or FALSE POSITIVES.",
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=600,
)


async def enforce_rate_limit(request: Request) -> None:
    """Dependency that returns HTTP 429 once a client exceeds its quota."""
    client = request.client.host if request.client else "unknown"
    allowed, retry_after = await request.app.state.limiter.check(client)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return a uniform error body for every HTTP error."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


@app.get("/", include_in_schema=False)
async def root() -> dict[str, object]:
    """Small index describing the service."""
    return {
        "name": "Exoplanet Classifier API",
        "version": API_VERSION,
        "endpoints": ["/health", "/predict/koi", "/predict/upload", "/docs"],
    }


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Report service health and whether both models are resident."""
    bundle = getattr(request.app.state, "bundle", None)
    catalog = getattr(request.app.state, "catalog", None)
    return HealthResponse(
        status="ok",
        models_loaded=bundle is not None,
        xgboost_loaded=bundle is not None,
        cnn_loaded=bool(bundle is not None and bundle.cnn_model is not None),
        koi_catalog_rows=0 if catalog is None else int(len(catalog)),
        version=API_VERSION,
    )


def _build_response(
    *,
    target: str,
    kepid: int | None,
    kepoi_name: str | None,
    views: dict,
    features: dict[str, float | None],
    bundle,
) -> PredictionResponse:
    """Run the models and assemble the plotting payload."""
    result = predict_koi(bundle, features=features, views=views)
    raw_points, folded_points = downsample_for_plot(
        views["time"],
        views["flux_raw_norm"],
        views["phase"],
        views["flux_flat"],
    )
    return PredictionResponse(
        target=target,
        kepid=kepid,
        kepoi_name=kepoi_name,
        label=result["label"],
        confidence=round(result["confidence"], 4),
        probabilities=ModelProbabilities(
            xgboost=round(result["xgb_probability"], 4),
            cnn=round(result["cnn_probability"], 4),
            ensemble=round(result["probability"], 4),
        ),
        period_days=round(float(features["koi_period"]), 6),
        t0_bkjd=round(float(views["t0"]), 5),
        duration_hours=round(float(views["duration_hours"]), 4),
        n_points=int(len(views["time"])),
        raw_curve=[CurvePoint(x=p["time"], flux=p["flux"]) for p in raw_points],
        folded_curve=[CurvePoint(x=p["phase"], flux=p["flux"]) for p in folded_points],
        global_view=_downsample_array(views["global_view"], 200),
        local_view=_downsample_array(views["local_view"], 100),
    )


def _downsample_array(values: np.ndarray, target_len: int) -> list[float]:
    """Stride-sample a fixed-length view for compact JSON transport."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    if arr.size > target_len:
        idx = np.linspace(0, arr.size - 1, target_len, dtype=int)
        arr = arr[idx]
    return [round(float(v), 5) for v in arr]


@app.post("/predict/koi", response_model=PredictionResponse, dependencies=[Depends(enforce_rate_limit)])
async def predict_by_kepid(request: Request, payload: KOIPredictRequest) -> PredictionResponse:
    """Fetch the Kepler light curve for a KIC id and score it."""
    bundle = request.app.state.bundle
    catalog: pd.DataFrame = request.app.state.catalog

    row = catalog_row_for_kepid(catalog, payload.kepid)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"KIC {payload.kepid} has no KOI entry. Use /predict/upload with a time, flux "
                "and period CSV to score an unlisted star."
            ),
        )

    period = row.get("koi_period")
    if period is None or not np.isfinite(float(period)) or float(period) <= 0:
        raise HTTPException(
            status_code=422,
            detail=f"KOI {row.get('kepoi_name')} has no usable koi_period.",
        )

    status_text, n_points, error = await run_in_threadpool(
        _fetch_lightcurve, payload.kepid, float(period)
    )
    if status_text not in {"ok", "cached"}:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch a light curve for KIC {payload.kepid}: {error or status_text}",
        )

    time_arr, flux_arr = _load_cached_curve(payload.kepid)
    if len(time_arr) < MIN_UPLOAD_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Only {len(time_arr)} valid cadences available; at least {MIN_UPLOAD_ROWS} are required.",
        )

    views = build_views(
        time_arr,
        flux_arr,
        period=float(period),
        t0=_optional_float(row.get("koi_time0bk")),
        duration_hours=_optional_float(row.get("koi_duration")),
    )
    features = {name: _optional_float(row.get(name)) for name in bundle.features}
    features["koi_period"] = float(period)

    return _build_response(
        target=f"KIC {payload.kepid}",
        kepid=payload.kepid,
        kepoi_name=str(row.get("kepoi_name") or "") or None,
        views=views,
        features=features,
        bundle=bundle,
    )


@app.post("/predict/upload", response_model=PredictionResponse, dependencies=[Depends(enforce_rate_limit)])
async def predict_upload(
    request: Request,
    file: UploadFile = File(..., description="CSV with time and flux columns plus a period column or field."),
    period: float | None = Form(None, description="Orbital period in days (overrides a CSV period column)."),
) -> PredictionResponse:
    """Score an uploaded light curve without touching the network."""
    bundle = request.app.state.bundle
    data = await _read_upload(file)
    frame = _parse_curve(data)

    time_arr = frame["time"].to_numpy(dtype=np.float64)
    flux_arr = frame["flux"].to_numpy(dtype=np.float64)

    period_days = period if period is not None else _period_from_frame(frame)
    duration_hours = _optional_float(frame["duration"].iloc[0]) if "duration" in frame else None
    t0_value = _optional_float(frame["t0"].iloc[0]) if "t0" in frame else None

    if period_days is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "No period supplied. Add a 'period' column to the CSV or send the 'period' "
                "form field (days)."
            ),
        )
    if not np.isfinite(period_days) or period_days <= 0 or period_days > MAX_PERIOD_DAYS:
        raise HTTPException(
            status_code=422,
            detail=f"Period must be between 0 and {MAX_PERIOD_DAYS} days, got {period_days}.",
        )

    baseline_days = float(np.nanmax(time_arr) - np.nanmin(time_arr))
    if baseline_days < period_days:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Baseline of {baseline_days:.2f} days covers less than one {period_days:.2f}-day "
                "period; the fold would be meaningless."
            ),
        )

    try:
        views = build_views(
            time_arr,
            flux_arr,
            period=float(period_days),
            t0=t0_value,
            duration_hours=duration_hours,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    features: dict[str, float | None] = {name: None for name in bundle.features}
    features.update(estimate_transit_features(views, float(period_days)))
    if duration_hours is not None:
        features["koi_duration"] = float(duration_hours)

    return _build_response(
        target=file.filename or "uploaded.csv",
        kepid=None,
        kepoi_name=None,
        views=views,
        features=features,
        bundle=bundle,
    )


async def _read_upload(file: UploadFile) -> bytes:
    """Validate content type and enforce the upload size cap before reading it all."""
    content_type = (file.content_type or "").lower().split(";")[0].strip()
    if content_type and content_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{content_type}'. Upload a CSV file.",
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix and suffix not in {".csv", ".txt"}:
        raise HTTPException(
            status_code=415,
            detail="Only .csv or .txt uploads are accepted.",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // 1024} KB limit.",
        )
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return data


def _parse_curve(data: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV defensively into a clean time/flux frame."""
    try:
        frame = pd.read_csv(io.BytesIO(data), engine="python", on_bad_lines="skip", nrows=MAX_UPLOAD_ROWS)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400, detail=f"Could not parse CSV: {exc}"
        ) from exc

    if frame.empty:
        raise HTTPException(status_code=400, detail="CSV contains no rows.")
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    time_col = next((c for c in TIME_COLUMNS if c in frame.columns), None)
    flux_col = next((c for c in FLUX_COLUMNS if c in frame.columns), None)
    if time_col is None or flux_col is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "CSV must contain a time column (" + ", ".join(TIME_COLUMNS) + ") and a flux "
                "column (" + ", ".join(FLUX_COLUMNS) + ")."
            ),
        )

    cleaned = pd.DataFrame(
        {
            "time": pd.to_numeric(frame[time_col], errors="coerce"),
            "flux": pd.to_numeric(frame[flux_col], errors="coerce"),
        }
    )
    for optional, names in (("period", PERIOD_COLUMNS), ("t0", T0_COLUMNS), ("duration", DURATION_COLUMNS)):
        source = next((c for c in names if c in frame.columns), None)
        if source is not None:
            cleaned[optional] = pd.to_numeric(frame[source], errors="coerce")

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan).dropna(subset=["time", "flux"])
    cleaned = cleaned[np.isfinite(cleaned["time"]) & np.isfinite(cleaned["flux"])]
    cleaned = cleaned[cleaned["flux"] > 0]

    if len(cleaned) < MIN_UPLOAD_ROWS:
        raise HTTPException(
            status_code=422,
            detail=f"Need at least {MIN_UPLOAD_ROWS} valid (time, flux) rows; got {len(cleaned)}.",
        )
    if len(cleaned) > MAX_UPLOAD_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV has more than {MAX_UPLOAD_ROWS} rows.",
        )

    cleaned = cleaned.sort_values("time").reset_index(drop=True)
    return cleaned


def _period_from_frame(frame: pd.DataFrame) -> float | None:
    """Read the first finite period value from an uploaded CSV, if present."""
    if "period" not in frame:
        return None
    values = frame["period"].dropna()
    return float(values.iloc[0]) if len(values) else None


def _fetch_lightcurve(kepid: int, period_days: float) -> tuple[str, int, str]:
    """Download (or reuse) a cached Kepler light curve for a KIC id."""
    _, status_text, n_points, error = fetch_star_lightcurve(
        kepid=kepid,
        max_period_days=period_days,
        cache_dir=LIGHTCURVE_CACHE_DIR,
        lk_cache_dir=LIGHTCURVE_CACHE_DIR / "lk",
        max_quarters=3,
    )
    return status_text, n_points, error


def _load_cached_curve(kepid: int) -> tuple[np.ndarray, np.ndarray]:
    """Load the cached npz written by ``fetch_star_lightcurve``."""
    path = LIGHTCURVE_CACHE_DIR / f"kic_{kepid}.npz"
    if not path.exists():
        raise HTTPException(
            status_code=502,
            detail=f"Light-curve cache for KIC {kepid} is missing after download.",
        )
    with np.load(path) as data:
        time_arr = np.asarray(data["time"], dtype=np.float64)
        flux_arr = np.asarray(data["flux"], dtype=np.float64)
    return time_arr, flux_arr


def _optional_float(value) -> float | None:
    """Convert a catalog value to float, returning None for missing/unusable entries."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None
