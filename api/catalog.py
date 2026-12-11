"""KOI catalog loading used to resolve transit parameters for a KIC id."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import KOI_FILTERED_CSV, RAW_DATA_DIR, TABULAR_FEATURES

logger = logging.getLogger("api.catalog")

# Ordered, de-duplicated: koi_period/koi_duration are both catalog keys and model features.
CATALOG_COLUMNS = list(
    dict.fromkeys(
        [
            "kepid",
            "kepoi_name",
            "koi_disposition",
            "koi_period",
            "koi_time0bk",
            "koi_duration",
            *TABULAR_FEATURES,
        ]
    )
)


def load_koi_catalog(
    filtered_path: Path = KOI_FILTERED_CSV,
    raw_path: Path = RAW_DATA_DIR / "koi_cumulative.csv",
) -> pd.DataFrame:
    """Load CONFIRMED/FALSE-POSITIVE rows plus any raw rows that supply period and epoch.

    The filtered table is the source of truth for model features. The raw cumulative
    table is merged in only to resolve `koi_period` / `koi_time0bk` for stars whose
    disposition is CANDIDATE, so the API can still fold their light curves.
    """
    frames: list[pd.DataFrame] = []

    if filtered_path.exists():
        filtered = pd.read_csv(filtered_path, low_memory=False)
        frames.append(_select_columns(filtered))
    else:
        logger.warning("Filtered KOI table not found at %s", filtered_path)

    if raw_path.exists():
        raw = pd.read_csv(raw_path, low_memory=False)
        frames.append(_select_columns(raw))
    else:
        logger.warning("Raw KOI table not found at %s", raw_path)

    if not frames:
        logger.error("No KOI catalog available; /predict/koi will return 503.")
        return pd.DataFrame(columns=CATALOG_COLUMNS)

    catalog = pd.concat(frames, ignore_index=True)
    catalog = catalog.dropna(subset=["kepid"]).astype({"kepid": "int64"})
    catalog = catalog.drop_duplicates(subset=["kepoi_name"], keep="first")
    catalog = catalog.reset_index(drop=True)
    logger.info("Loaded KOI catalog with %d rows across %d stars", len(catalog), catalog["kepid"].nunique())
    return catalog


def _select_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Project a KOI table onto the catalog columns that exist in it."""
    columns = [c for c in CATALOG_COLUMNS if c in frame.columns]
    return frame[columns].copy()
