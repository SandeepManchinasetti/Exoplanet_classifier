"""Exoplanet Classifier package.

Importing ``src`` configures the native runtime (OpenMP/BLAS thread limits and the
matplotlib cache directory) *before* PyTorch, XGBoost, SHAP or scikit-learn load.
See :mod:`src.runtime` for why this ordering matters on macOS.
"""

from src.runtime import CONFIGURED_ENV, configure_native_runtime

__all__ = ["CONFIGURED_ENV", "configure_native_runtime"]
