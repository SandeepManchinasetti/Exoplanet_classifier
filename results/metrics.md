# Exoplanet Classifier Evaluation Results

All models below are evaluated on the exact same star-grouped (`kepid`) held-out light-curve test set.
Accuracy is intentionally omitted because KOI dispositions are class-imbalanced.

| Model | Test N | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 307 | 0.9996 | 0.9998 | 0.9588 | 1.0000 | 0.9789 | 1.0000 |
| 1D CNN | 307 | 0.8076 | 0.8837 | 0.5725 | 0.8065 | 0.6696 | 0.4624 |
| Ensemble | 307 | 0.9957 | 0.9978 | 0.9780 | 0.9570 | 0.9674 | 0.9892 |

## Full-Table Tabular Baseline Reference

| Model (Split) | Test N | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ 90% Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost (All KOI test rows) | 1546 | 0.9993 | 0.9996 | 0.9653 | 0.9949 | 0.9799 | 1.0000 |

## Generated Artifacts

- `results/pr_curves.png` — Precision-Recall curves across XGBoost, 1D CNN, and Ensemble
- `results/confusion_matrices.png` — Held-out test confusion matrices (threshold = 0.50)
- `results/shap_summary.png` — SHAP beeswarm impact plot for XGBoost
- `results/shap_feature_importance.png` — SHAP global feature importance bar chart
