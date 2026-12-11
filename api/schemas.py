"""Pydantic request/response models for the KOI prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KOIPredictRequest(BaseModel):
    """Request body for ``POST /predict/koi``."""

    model_config = ConfigDict(extra="forbid")

    kepid: int = Field(
        ...,
        ge=1,
        le=99_999_999,
        description="Kepler Input Catalog identifier, e.g. 757450.",
        examples=[757450],
    )


class CurvePoint(BaseModel):
    """One plotting point for the raw or phase-folded light curve."""

    x: float = Field(..., description="Time (days, raw series) or phase (folded series).")
    flux: float = Field(..., description="Normalised flux, 1.0 = out-of-transit baseline.")


class ModelProbabilities(BaseModel):
    """Per-model and ensemble planet probabilities."""

    xgboost: float = Field(..., ge=0.0, le=1.0)
    cnn: float = Field(..., ge=0.0, le=1.0)
    ensemble: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Prediction payload returned by both prediction endpoints."""

    target: str = Field(..., description="KIC id or uploaded filename that was scored.")
    kepid: int | None = Field(None, description="KIC id when known.")
    kepoi_name: str | None = Field(None, description="KOI designation when known.")
    label: Literal["PLANET", "FALSE POSITIVE"]
    confidence: float = Field(..., ge=0.5, le=1.0, description="Probability of the returned label.")
    probabilities: ModelProbabilities
    period_days: float = Field(..., gt=0.0)
    t0_bkjd: float = Field(..., description="Reference transit epoch in BKJD.")
    duration_hours: float
    n_points: int = Field(..., ge=0, description="Valid cadences used.")
    raw_curve: list[CurvePoint] = Field(default_factory=list)
    folded_curve: list[CurvePoint] = Field(default_factory=list)
    global_view: list[float] = Field(default_factory=list, description="Downsampled 2001-bin global view.")
    local_view: list[float] = Field(default_factory=list, description="Downsampled 201-bin local view.")


class HealthResponse(BaseModel):
    """Service health and model availability."""

    status: Literal["ok"]
    models_loaded: bool
    xgboost_loaded: bool
    cnn_loaded: bool
    koi_catalog_rows: int
    version: str


class ErrorResponse(BaseModel):
    """Uniform error body."""

    detail: str
