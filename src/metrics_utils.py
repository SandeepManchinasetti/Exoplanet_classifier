"""Evaluation metrics for imbalanced exoplanet classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.90,
) -> tuple[float, float | None]:
    """Return the maximum recall achieved while maintaining precision >= min_precision."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # Exclude the trailing sentinel point (precision=1.0, recall=0.0)
    p = precisions[:-1]
    r = recalls[:-1]
    mask = p >= min_precision
    if not np.any(mask):
        return 0.0, None
    best_rel_idx = int(np.argmax(r[mask]))
    recall_val = float(r[mask][best_rel_idx])
    threshold_val = float(thresholds[mask][best_rel_idx])
    return recall_val, threshold_val


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute required classification metrics (excluding accuracy per modeling rules)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_arr >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    rec_at_90, thresh_at_90 = recall_at_precision(y_true_arr, y_prob_arr, min_precision=0.90)
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])

    return {
        "n_samples": int(len(y_true_arr)),
        "n_positive": int(np.sum(y_true_arr == 1)),
        "n_negative": int(np.sum(y_true_arr == 0)),
        "threshold": float(threshold),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "recall_at_90_precision": round(rec_at_90, 4),
        "threshold_at_90_precision": round(thresh_at_90, 4) if thresh_at_90 is not None else None,
        "confusion_matrix": cm.tolist(),
    }
