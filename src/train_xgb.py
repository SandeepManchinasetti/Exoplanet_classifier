"""Train the XGBoost tabular baseline on KOI catalog and false-positive flag features."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import src  # noqa: F401  # configures the native runtime before heavy native imports
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from src.config import (
    KOI_FILTERED_CSV,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TABULAR_FEATURES,
    set_seed,
)
from src.metrics_utils import compute_classification_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_xgb")


def train_xgboost(
    data_path: Path = KOI_FILTERED_CSV,
    model_path: Path = MODELS_DIR / "xgb_model.joblib",
    seed: int = RANDOM_SEED,
) -> dict:
    """Fit median imputer + XGBClassifier on train split, early-stop on val, evaluate on test."""
    set_seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Filtered KOI dataset not found at {data_path}. Run download_koi.py first.")

    df = pd.read_csv(data_path, low_memory=False)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(
        imputer.fit_transform(train_df[TABULAR_FEATURES]),
        columns=TABULAR_FEATURES,
    )
    X_val = pd.DataFrame(
        imputer.transform(val_df[TABULAR_FEATURES]),
        columns=TABULAR_FEATURES,
    )
    X_test = pd.DataFrame(
        imputer.transform(test_df[TABULAR_FEATURES]),
        columns=TABULAR_FEATURES,
    )

    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = n_neg / max(n_pos, 1)
    logger.info(
        "Training XGBoost: train=%d (pos=%d, neg=%d, scale_pos_weight=%.3f), val=%d, test=%d",
        len(train_df),
        n_pos,
        n_neg,
        scale_pos_weight,
        len(val_df),
        len(test_df),
    )

    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=5,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iter = getattr(model, "best_iteration", model.n_estimators)
    logger.info("XGBoost best iteration: %s", best_iter)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]

    val_metrics = compute_classification_metrics(y_val, val_probs)
    test_metrics = compute_classification_metrics(y_test, test_probs)

    artifact = {
        "model": model,
        "imputer": imputer,
        "features": TABULAR_FEATURES,
        "scale_pos_weight": float(scale_pos_weight),
        "seed": seed,
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "val_metrics_full_koi": val_metrics,
        "test_metrics_full_koi": test_metrics,
    }
    joblib.dump(artifact, model_path)
    logger.info("Saved XGBoost model artifact to %s", model_path)

    # Save full test predictions for downstream inspection and aligned ensemble evaluation
    pred_df = test_df[["kepid", "kepoi_name", "koi_disposition", "label"]].copy()
    pred_df["xgb_prob"] = test_probs
    pred_df.to_csv(MODELS_DIR / "xgb_test_predictions.csv", index=False)

    summary_path = RESULTS_DIR / "xgb_metrics.json"
    summary_path.write_text(
        json.dumps({"val": val_metrics, "test": test_metrics}, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "XGBoost Full-Test Metrics -> PR-AUC=%.4f | ROC-AUC=%.4f | P=%.4f | R=%.4f | F1=%.4f | R@90P=%.4f",
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
        test_metrics["recall_at_90_precision"],
    )
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost tabular KOI classifier.")
    parser.add_argument("--data", type=Path, default=KOI_FILTERED_CSV)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "xgb_model.joblib")
    args = parser.parse_args()
    train_xgboost(data_path=args.data, model_path=args.output)
