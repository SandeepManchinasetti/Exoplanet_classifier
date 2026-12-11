"""Shared configuration, paths, feature definitions, and deterministic seeds."""

from pathlib import Path
import os
import random
import numpy as np

RANDOM_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
LIGHTCURVE_CACHE_DIR = DATA_DIR / "lightcurves"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

KOI_RAW_CSV = RAW_DATA_DIR / "koi_cumulative.csv"
KOI_FILTERED_CSV = PROCESSED_DATA_DIR / "koi_filtered.csv"
SPLITS_JSON = PROCESSED_DATA_DIR / "splits.json"
LC_MANIFEST_CSV = PROCESSED_DATA_DIR / "lightcurve_manifest.csv"

PHYSICAL_FEATURES = [
    "koi_period",
    "koi_depth",
    "koi_duration",
    "koi_model_snr",
    "koi_prad",
    "koi_teq",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
]

FP_FLAG_FEATURES = [
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
]

TABULAR_FEATURES = PHYSICAL_FEATURES + FP_FLAG_FEATURES

LABEL_MAP = {
    "FALSE POSITIVE": 0,
    "CONFIRMED": 1,
}

GLOBAL_VIEW_BINS = 2001
LOCAL_VIEW_BINS = 201

TEST_SIZE = 0.20
VAL_SIZE = 0.15  # fraction of training stars held out for validation
MAX_LIGHTCURVES = 1500


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass
