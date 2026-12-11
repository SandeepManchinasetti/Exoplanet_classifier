"""Evaluate XGBoost, 1D CNN, and Ensemble on the aligned test set.

Generates:
  - results/metrics.md              (comparison table + full-table XGBoost reference)
  - results/pr_curves.png           (Precision-Recall curves)
  - results/confusion_matrices.png  (confusion matrices for all 3 models)
  - results/shap_summary.png        (XGBoost SHAP summary beeswarm)
  - results/shap_feature_importance.png (XGBoost mean(|SHAP|) bar chart)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import src  # noqa: F401  # configures the native runtime before heavy native imports
import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from src.config import KOI_FILTERED_CSV, MODELS_DIR, RANDOM_SEED, RESULTS_DIR, TABULAR_FEATURES, set_seed
from src.ensemble import run_aligned_test_predictions
from src.metrics_utils import compute_classification_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate")


def _plot_pr_curves(df_preds: pd.DataFrame, metrics_by_model: dict[str, dict], out_path: Path) -> None:
    """Plot Precision-Recall curves for XGBoost, 1D CNN, and Ensemble."""
    y_true = df_preds["label"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    specs = [
        ("XGBoost", "xgb_prob", "#38bdf8"),
        ("1D CNN", "cnn_prob", "#a78bfa"),
        ("Ensemble", "ensemble_prob", "#34d399"),
    ]
    for label, col, color in specs:
        ap = metrics_by_model[label]["pr_auc"]
        PrecisionRecallDisplay.from_predictions(
            y_true,
            df_preds[col].to_numpy(),
            name=f"{label} (PR-AUC = {ap:.4f})",
            ax=ax,
            color=color,
            linewidth=2.2,
        )

    ax.axhline(0.90, color="#f59e0b", linestyle="--", linewidth=1.2, label="90% Precision target")
    baseline = float(np.mean(y_true))
    ax.axhline(baseline, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"No-skill baseline ({baseline:.2f})")
    ax.set_title("Precision-Recall Curves (Aligned Star-Grouped Test Set)", fontsize=13, pad=12)
    ax.set_xlabel("Recall (Confirmed Planet)", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PR curves to %s", out_path)


def _plot_confusion_matrices(df_preds: pd.DataFrame, out_path: Path) -> None:
    """Plot side-by-side confusion matrices for XGBoost, 1D CNN, and Ensemble."""
    y_true = df_preds["label"].to_numpy(dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    models = [("XGBoost", "xgb_prob"), ("1D CNN", "cnn_prob"), ("Ensemble", "ensemble_prob")]

    for ax, (title, col) in zip(axes, models):
        y_pred = (df_preds[col].to_numpy() >= 0.5).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=["False Pos", "Confirmed"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12)

    fig.suptitle("Confusion Matrices (Threshold = 0.50, Held-Out Test Set)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrices to %s", out_path)


def _plot_shap(
    xgb_model_path: Path,
    koi_csv: Path,
    summary_path: Path,
    importance_path: Path,
    seed: int = RANDOM_SEED,
) -> None:
    """Generate SHAP summary beeswarm and mean(|SHAP|) importance plots for XGBoost."""
    artifact = joblib.load(xgb_model_path)
    imputer = artifact["imputer"]
    xgb_model = artifact["model"]

    koi_df = pd.read_csv(koi_csv, low_memory=False)
    test_df = koi_df[koi_df["split"] == "test"].reset_index(drop=True)
    if len(test_df) > 1000:
        test_df = test_df.sample(n=1000, random_state=seed).reset_index(drop=True)

    X_test = pd.DataFrame(imputer.transform(test_df[TABULAR_FEATURES]), columns=TABULAR_FEATURES)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 6), dpi=150)
    shap.summary_plot(shap_values, X_test, show=False, max_display=len(TABULAR_FEATURES))
    plt.title("XGBoost SHAP Summary (Impact on Confirmed Planet Log-Odds)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP summary plot to %s", summary_path)

    plt.figure(figsize=(9, 5.5), dpi=150)
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=len(TABULAR_FEATURES))
    plt.title("XGBoost Global Feature Importance (mean |SHAP value|)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(importance_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP feature-importance plot to %s", importance_path)


def _write_metrics_markdown(
    aligned_metrics: dict[str, dict],
    full_xgb_metrics: dict | None,
    out_path: Path,
) -> None:
    """Write comparison table in results/metrics.md."""
    lines = [
        "# Exoplanet Classifier Evaluation Results",
        "",
        "All models below are evaluated on the exact same star-grouped (`kepid`) held-out light-curve test set.",
        "Accuracy is intentionally omitted because KOI dispositions are class-imbalanced.",
        "",
        "| Model | Test N | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% Precision |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("XGBoost", "1D CNN", "Ensemble"):
        m = aligned_metrics[name]
        lines.append(
            f"| {name} | {m['n_samples']} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['recall_at_90_precision']:.4f} |"
        )

    if full_xgb_metrics is not None:
        lines.extend(
            [
                "",
                "## Full-Table Tabular Baseline Reference",
                "",
                "| Model (Split) | Test N | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% Precision |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                (
                    f"| XGBoost (All KOI test rows) | {full_xgb_metrics['n_samples']} | "
                    f"{full_xgb_metrics['pr_auc']:.4f} | {full_xgb_metrics['roc_auc']:.4f} | "
                    f"{full_xgb_metrics['precision']:.4f} | {full_xgb_metrics['recall']:.4f} | "
                    f"{full_xgb_metrics['f1']:.4f} | {full_xgb_metrics['recall_at_90_precision']:.4f} |"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "- `results/pr_curves.png` — Precision-Recall curves across XGBoost, 1D CNN, and Ensemble",
            "- `results/confusion_matrices.png` — Held-out test confusion matrices (threshold = 0.50)",
            "- `results/shap_summary.png` — SHAP beeswarm impact plot for XGBoost",
            "- `results/shap_feature_importance.png` — SHAP global feature importance bar chart",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved metrics report to %s", out_path)


def main() -> None:
    """Run full evaluation suite and write results/metrics.md + diagnostic plots."""
    set_seed(RANDOM_SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_preds = run_aligned_test_predictions()
    df_preds.to_csv(MODELS_DIR / "ensemble_test_predictions.csv", index=False)

    y_true = df_preds["label"].to_numpy(dtype=int)
    aligned_metrics = {
        "XGBoost": compute_classification_metrics(y_true, df_preds["xgb_prob"].to_numpy()),
        "1D CNN": compute_classification_metrics(y_true, df_preds["cnn_prob"].to_numpy()),
        "Ensemble": compute_classification_metrics(y_true, df_preds["ensemble_prob"].to_numpy()),
    }

    full_xgb_path = RESULTS_DIR / "xgb_metrics.json"
    full_xgb_metrics = None
    if full_xgb_path.exists():
        full_xgb_metrics = json.loads(full_xgb_path.read_text(encoding="utf-8")).get("test")

    _write_metrics_markdown(aligned_metrics, full_xgb_metrics, RESULTS_DIR / "metrics.md")
    (RESULTS_DIR / "evaluation_summary.json").write_text(
        json.dumps({"aligned_test": aligned_metrics, "full_xgb_test": full_xgb_metrics}, indent=2),
        encoding="utf-8",
    )

    _plot_pr_curves(df_preds, aligned_metrics, RESULTS_DIR / "pr_curves.png")
    _plot_confusion_matrices(df_preds, RESULTS_DIR / "confusion_matrices.png")
    _plot_shap(
        xgb_model_path=MODELS_DIR / "xgb_model.joblib",
        koi_csv=KOI_FILTERED_CSV,
        summary_path=RESULTS_DIR / "shap_summary.png",
        importance_path=RESULTS_DIR / "shap_feature_importance.png",
    )

    print("\n" + (RESULTS_DIR / "metrics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all models and generate plots/metrics.")
    parser.parse_args()
    main()
