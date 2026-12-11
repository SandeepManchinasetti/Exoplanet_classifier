"""Ensemble module averaging XGBoost and 1D CNN predicted probabilities."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import src  # noqa: F401  # configures the native runtime before heavy native imports
import numpy as np
import pandas as pd

from src.inference import (
    load_model_bundle,
    predict_tabular_batch,
    predict_views_batch,
)
from src.config import KOI_FILTERED_CSV, MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, TABULAR_FEATURES
from src.metrics_utils import compute_classification_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ensemble")


def average_probabilities(
    xgb_prob: np.ndarray | float,
    cnn_prob: np.ndarray | float,
    xgb_weight: float = 0.5,
) -> np.ndarray | float:
    """Compute probability average between XGBoost and CNN."""
    return xgb_weight * xgb_prob + (1.0 - xgb_weight) * cnn_prob


def run_aligned_test_predictions(
    koi_csv: Path = KOI_FILTERED_CSV,
    processed_dir: Path = PROCESSED_DATA_DIR,
    xgb_model_path: Path = MODELS_DIR / "xgb_model.joblib",
    cnn_model_path: Path = MODELS_DIR / "cnn_model.pt",  # noqa: ARG001 - kept for CLI compatibility
) -> pd.DataFrame:
    """Generate aligned test-set predictions for XGBoost, CNN, and their average ensemble."""
    meta_path = processed_dir / "preprocessed_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Preprocessed metadata missing at {meta_path}")
    if not xgb_model_path.exists():
        raise FileNotFoundError(f"XGBoost artifact missing at {xgb_model_path}")
    if not cnn_model_path.exists():
        raise FileNotFoundError(f"CNN checkpoint missing at {cnn_model_path}")

    meta_df = pd.read_csv(meta_path)
    test_meta = meta_df[meta_df["split"] == "test"].reset_index(drop=True)
    if len(test_meta) == 0:
        raise RuntimeError("No test rows found in preprocessed_metadata.csv")

    # Verify zero star overlap between train/val and test
    train_stars = set(meta_df.loc[meta_df["split"].isin(["train", "val"]), "kepid"].astype(int))
    test_stars = set(test_meta["kepid"].astype(int))
    if not train_stars.isdisjoint(test_stars):
        raise AssertionError("Detected star overlap between training and test light curves!")

    # Load KOI tabular features aligned to test_meta by kepoi_name. The manifest
    # already carries koi_period/koi_duration, so drop them first to avoid a
    # suffixed merge and keep a single canonical feature frame.
    koi_df = pd.read_csv(koi_csv, low_memory=False)
    koi_features = koi_df[["kepoi_name", *TABULAR_FEATURES]].drop_duplicates("kepoi_name")
    aligned = test_meta.drop(columns=[c for c in TABULAR_FEATURES if c in test_meta.columns]).merge(
        koi_features,
        on="kepoi_name",
        how="left",
        validate="one_to_one",
    )

    bundle = load_model_bundle(
        models_dir=xgb_model_path.parent,
        require_cnn=True,
    )
    if bundle.cnn_model is None:  # pragma: no cover - require_cnn guarantees this
        raise RuntimeError(f"CNN checkpoint missing next to {xgb_model_path}")

    xgb_probs = predict_tabular_batch(bundle, aligned[list(bundle.features)])

    X_g_test = np.load(processed_dir / "X_global_test.npy")
    X_l_test = np.load(processed_dir / "X_local_test.npy")
    if len(X_g_test) != len(aligned):
        raise ValueError(f"Mismatch between X_global_test ({len(X_g_test)}) and metadata ({len(aligned)})")

    cnn_probs = predict_views_batch(bundle, X_g_test, X_l_test)
    ens_probs = average_probabilities(xgb_probs, cnn_probs, xgb_weight=bundle.xgb_weight)

    out_df = aligned[["kepid", "kepoi_name", "koi_disposition", "label"]].copy()
    out_df["xgb_prob"] = xgb_probs.astype(np.float64)
    out_df["cnn_prob"] = cnn_probs.astype(np.float64)
    out_df["ensemble_prob"] = ens_probs.astype(np.float64)
    return out_df


def main() -> None:
    """Run ensemble scoring on aligned test set and persist predictions + metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_preds = run_aligned_test_predictions()
    df_preds.to_csv(MODELS_DIR / "ensemble_test_predictions.csv", index=False)

    y_true = df_preds["label"].to_numpy(dtype=int)
    ens_metrics = compute_classification_metrics(y_true, df_preds["ensemble_prob"].to_numpy())
    (RESULTS_DIR / "ensemble_metrics.json").write_text(json.dumps(ens_metrics, indent=2), encoding="utf-8")

    logger.info(
        "Ensemble Aligned-Test Metrics -> PR-AUC=%.4f | ROC-AUC=%.4f | P=%.4f | R=%.4f | F1=%.4f | R@90P=%.4f",
        ens_metrics["pr_auc"],
        ens_metrics["roc_auc"],
        ens_metrics["precision"],
        ens_metrics["recall"],
        ens_metrics["f1"],
        ens_metrics["recall_at_90_precision"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute probability-averaged XGBoost + CNN ensemble.")
    parser.parse_args()
    main()
