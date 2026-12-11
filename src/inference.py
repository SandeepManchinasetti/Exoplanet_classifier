"""Shared model loading and prediction used by the API and the ensemble evaluator.

Models are loaded once (at API startup) and reused for every request. Both the
XGBoost tabular model and the dual-branch CNN are CPU-only, so an 8 GB laptop
serves requests without a GPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import src  # noqa: F401  # native runtime guard must precede torch/xgboost imports
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binned_statistic

from src.cnn_model import DualBranchExoplanetCNN
from src.config import KOI_FILTERED_CSV, MODELS_DIR, TABULAR_FEATURES
from src.lc_utils import build_cnn_views

logger = logging.getLogger("inference")

DECISION_THRESHOLD = 0.5
ENSEMBLE_XGB_WEIGHT = 0.5

LABEL_PLANET = "PLANET"
LABEL_FALSE_POSITIVE = "FALSE POSITIVE"


@dataclass(frozen=True)
class ModelBundle:
    """Frozen container for the trained artifacts plus decision settings."""

    xgb_model: Any
    imputer: Any
    cnn_model: DualBranchExoplanetCNN
    features: tuple[str, ...]
    threshold: float = DECISION_THRESHOLD
    xgb_weight: float = ENSEMBLE_XGB_WEIGHT

    def tabular_frame(self, row: Mapping[str, float | None]) -> pd.DataFrame:
        """Build a single-row feature frame; missing values become NaN for median imputation."""
        values = {name: _to_float_or_nan(row.get(name)) for name in self.features}
        return pd.DataFrame([values], columns=list(self.features))


def _to_float_or_nan(value: float | int | str | None) -> float:
    """Coerce one feature value to float, mapping anything unusable to NaN."""
    if value is None:
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if np.isfinite(result) else float("nan")


def load_model_bundle(
    models_dir: Path = MODELS_DIR,
    *,
    require_cnn: bool = True,
) -> ModelBundle:
    """Load the XGBoost artifact and CNN checkpoint from disk."""
    xgb_path = models_dir / "xgb_model.joblib"
    if not xgb_path.exists():
        raise FileNotFoundError(f"XGBoost artifact missing at {xgb_path}. Run `make train` first.")
    artifact = joblib.load(xgb_path)
    features = tuple(artifact.get("features", TABULAR_FEATURES))

    cnn_model: DualBranchExoplanetCNN | None = None
    cnn_path = models_dir / "cnn_model.pt"
    if cnn_path.exists():
        checkpoint = torch.load(cnn_path, map_location="cpu", weights_only=False)
        cnn_model = DualBranchExoplanetCNN()
        cnn_model.load_state_dict(checkpoint["model_state_dict"])
        cnn_model.eval()
        logger.info("Loaded CNN checkpoint (best epoch %s)", checkpoint.get("best_epoch"))
    elif require_cnn:
        raise FileNotFoundError(f"CNN checkpoint missing at {cnn_path}. Run `make train` first.")
    else:
        logger.warning("CNN checkpoint not found at %s; running XGBoost only.", cnn_path)

    logger.info("Loaded XGBoost artifact with %d tabular features", len(features))
    return ModelBundle(
        xgb_model=artifact["model"],
        imputer=artifact["imputer"],
        cnn_model=cnn_model,  # type: ignore[arg-type]
        features=features,
    )


def predict_tabular(bundle: ModelBundle, features: Mapping[str, float | None]) -> float:
    """Return the XGBoost probability of CONFIRMED planet for one KOI."""
    frame = bundle.tabular_frame(features)
    matrix = bundle.imputer.transform(frame)
    return float(bundle.xgb_model.predict_proba(matrix)[0, 1])


@torch.no_grad()
def predict_views(bundle: ModelBundle, global_view: np.ndarray, local_view: np.ndarray) -> float:
    """Return the CNN probability of CONFIRMED planet for one pair of views."""
    if bundle.cnn_model is None:
        raise RuntimeError("CNN model is not loaded.")
    global_tensor = torch.from_numpy(np.asarray(global_view, dtype=np.float32))[None, None, :]
    local_tensor = torch.from_numpy(np.asarray(local_view, dtype=np.float32))[None, None, :]
    logit = bundle.cnn_model(global_tensor, local_tensor)
    return float(torch.sigmoid(logit).item())


def combine_probabilities(bundle: ModelBundle, xgb_prob: float, cnn_prob: float | None) -> float:
    """Average the two model probabilities (falls back to XGBoost when CNN is absent)."""
    if cnn_prob is None:
        return float(xgb_prob)
    return float(bundle.xgb_weight * xgb_prob + (1.0 - bundle.xgb_weight) * cnn_prob)


def label_for(probability: float, threshold: float = DECISION_THRESHOLD) -> tuple[str, float]:
    """Map an ensemble probability to a label and its confidence."""
    if probability >= threshold:
        return LABEL_PLANET, float(probability)
    return LABEL_FALSE_POSITIVE, float(1.0 - probability)


def predict_tabular_batch(bundle: ModelBundle, frame: pd.DataFrame) -> np.ndarray:
    """Return XGBoost planet probabilities for a feature frame (median-imputed)."""
    matrix = bundle.imputer.transform(frame[list(bundle.features)])
    return np.asarray(bundle.xgb_model.predict_proba(matrix)[:, 1], dtype=np.float64)


@torch.no_grad()
def predict_views_batch(
    bundle: ModelBundle,
    global_views: np.ndarray,
    local_views: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    """Return CNN planet probabilities for many view pairs, in order."""
    if bundle.cnn_model is None:
        raise RuntimeError("CNN model is not loaded.")
    g_all = np.asarray(global_views, dtype=np.float32)
    l_all = np.asarray(local_views, dtype=np.float32)
    if len(g_all) != len(l_all):
        raise ValueError(f"View count mismatch: {len(g_all)} global vs {len(l_all)} local")

    probs: list[np.ndarray] = []
    for start in range(0, len(g_all), batch_size):
        global_batch = torch.from_numpy(g_all[start : start + batch_size])[:, None, :]
        local_batch = torch.from_numpy(l_all[start : start + batch_size])[:, None, :]
        probs.append(torch.sigmoid(bundle.cnn_model(global_batch, local_batch)).numpy())
    if not probs:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(probs).astype(np.float64)


def estimate_transit_features(views: Mapping[str, Any], period_days: float) -> dict[str, float]:
    """Estimate koi_depth / koi_duration / koi_model_snr from a phase-folded light curve.

    Used when the caller supplies only time, flux and a period (CSV upload), where no
    catalog transit parameters exist. Depth is measured on the flattened flux rather
    than the CNN views, because the views are rescaled so the deepest dip equals -1.
    Stellar features stay NaN and are filled with training medians by the imputer.
    """
    phase = np.asarray(views["phase"], dtype=np.float64)
    flux = np.asarray(views["flux_flat"], dtype=np.float64)
    half_phase = float(views["local_half_phase"])
    n_bins = int(np.asarray(views["local_view"]).size)

    in_window = np.abs(phase) <= half_phase
    if in_window.sum() < 5:
        return {
            "koi_period": float(period_days),
            "koi_depth": float("nan"),
            "koi_duration": float("nan"),
            "koi_model_snr": float("nan"),
        }

    out_of_transit = flux[~in_window]
    baseline = float(np.median(out_of_transit)) if out_of_transit.size > 10 else 1.0

    # Median-bin the folded flux inside the local window, then interpolate empty bins.
    medians, _, _ = binned_statistic(
        phase[in_window], flux[in_window], statistic="median", bins=n_bins, range=(-half_phase, half_phase)
    )
    valid = np.isfinite(medians)
    if valid.sum() < 3:
        return {
            "koi_period": float(period_days),
            "koi_depth": float("nan"),
            "koi_duration": float("nan"),
            "koi_model_snr": float("nan"),
        }
    if not np.all(valid):
        medians = np.interp(np.arange(n_bins), np.arange(n_bins)[valid], medians[valid])

    centered = medians - baseline
    depth = float(max(-np.min(centered), 0.0))
    bin_width_phase = (2.0 * half_phase) / n_bins

    in_dip = centered < -0.5 * depth if depth > 0 else np.zeros(n_bins, dtype=bool)
    n_in_transit = int(np.sum(in_dip))
    # A box transit occupies n_in_transit bins; convert that width back to hours.
    duration_days = n_in_transit * bin_width_phase * float(period_days) if n_in_transit else 0.0

    noise = float(np.std(centered[~in_dip])) if np.sum(~in_dip) > 2 else float(np.std(centered))
    # The median of n_in_transit bins reduces white noise by sqrt(n_in_transit).
    snr = depth / noise * np.sqrt(max(n_in_transit, 1)) if noise > 0 else 0.0

    return {
        "koi_period": float(period_days),
        "koi_depth": float(depth * 1e6),  # catalog depth is in ppm
        "koi_duration": float(duration_days * 24.0),  # catalog duration is in hours
        "koi_model_snr": float(snr),
    }


def predict_koi(
    bundle: ModelBundle,
    *,
    features: Mapping[str, float | None],
    views: Mapping[str, Any],
) -> dict[str, Any]:
    """Run both models plus the ensemble and return the raw probabilities."""
    xgb_prob = predict_tabular(bundle, features)
    cnn_prob = predict_views(bundle, views["global_view"], views["local_view"])
    ensemble_prob = combine_probabilities(bundle, xgb_prob, cnn_prob)
    label, confidence = label_for(ensemble_prob, bundle.threshold)
    return {
        "xgb_probability": xgb_prob,
        "cnn_probability": cnn_prob,
        "probability": ensemble_prob,
        "label": label,
        "confidence": confidence,
    }


def build_views(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float | None = None,
    duration_hours: float | None = None,
) -> dict[str, Any]:
    """Thin wrapper so the API depends on one import for view construction."""
    return build_cnn_views(
        time=time,
        flux=flux,
        period=period,
        t0=t0,
        duration_hours=duration_hours,
    )


def catalog_row_for_kepid(catalog: pd.DataFrame, kepid: int) -> dict[str, Any] | None:
    """Return the most informative catalog row for a KIC id, if any."""
    rows = catalog[catalog["kepid"] == kepid]
    if rows.empty:
        return None
    if "koi_model_snr" in rows.columns:
        rows = rows.sort_values("koi_model_snr", ascending=False, na_position="last")
    return rows.iloc[0].to_dict()


__all__ = [
    "DECISION_THRESHOLD",
    "LABEL_FALSE_POSITIVE",
    "LABEL_PLANET",
    "ModelBundle",
    "build_views",
    "catalog_row_for_kepid",
    "combine_probabilities",
    "estimate_transit_features",
    "label_for",
    "load_model_bundle",
    "predict_koi",
    "predict_tabular",
    "predict_tabular_batch",
    "predict_views",
    "predict_views_batch",
    "KOI_FILTERED_CSV",
]
