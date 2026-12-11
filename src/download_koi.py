"""Download the Kepler Objects of Interest (KOI) cumulative table from NASA Exoplanet Archive.

Saves:
  - data/raw/koi_cumulative.csv: raw TAP response (all dispositions)
  - data/processed/koi_filtered.csv: CONFIRMED (1) and FALSE POSITIVE (0) only, with star-grouped splits
  - data/processed/splits.json: deterministic star (kepid) split metadata
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    KOI_FILTERED_CSV,
    KOI_RAW_CSV,
    LABEL_MAP,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLITS_JSON,
    TABULAR_FEATURES,
    TEST_SIZE,
    VAL_SIZE,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("download_koi")

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TAP_QUERY = "select * from cumulative"


def fetch_koi_table(timeout: int = 120, max_retries: int = 4) -> pd.DataFrame:
    """Fetch the KOI cumulative table from NASA Exoplanet Archive TAP API with retries."""
    params = {"query": TAP_QUERY, "format": "csv"}
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Querying NASA Exoplanet Archive TAP API (attempt %d/%d)...", attempt, max_retries)
            resp = requests.get(TAP_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            text = resp.text
            if not text or "kepoi_name" not in text[:2000]:
                raise ValueError("Unexpected response format from TAP API")
            df = pd.read_csv(StringIO(text), low_memory=False)
            logger.info("Downloaded %d rows and %d columns.", len(df), len(df.columns))
            return df
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait_s = 2 ** attempt
            logger.warning("Attempt %d failed: %s. Retrying in %ds...", attempt, exc, wait_s)
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to download KOI table after {max_retries} attempts: {last_exc}")


def prepare_filtered_splits(df_raw: pd.DataFrame, seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter to CONFIRMED and FALSE POSITIVE, validate features, and split by star (kepid)."""
    set_seed(seed)

    required_cols = ["kepid", "kepoi_name", "koi_disposition", "koi_time0bk", *TABULAR_FEATURES]
    missing = [col for col in required_cols if col not in df_raw.columns]
    if missing:
        raise ValueError(f"Missing expected columns from KOI table: {missing}")

    df = df_raw[df_raw["koi_disposition"].isin(LABEL_MAP.keys())].copy()
    df["label"] = df["koi_disposition"].map(LABEL_MAP).astype(int)
    df["kepid"] = df["kepid"].astype(int)
    df = df.sort_values(["kepid", "kepoi_name"]).reset_index(drop=True)

    # First split: train_pool vs held-out test grouped by kepid
    gss_test = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    train_pool_idx, test_idx = next(gss_test.split(df, df["label"], groups=df["kepid"]))

    # Second split: train vs val within train_pool grouped by kepid
    train_pool_df = df.iloc[train_pool_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=seed)
    rel_train_idx, rel_val_idx = next(
        gss_val.split(train_pool_df, train_pool_df["label"], groups=train_pool_df["kepid"])
    )
    train_idx = train_pool_idx[rel_train_idx]
    val_idx = train_pool_idx[rel_val_idx]

    splits = np.empty(len(df), dtype=object)
    splits[train_idx] = "train"
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    df["split"] = splits

    # Verify zero kepid overlap across splits
    train_stars = set(df.loc[df["split"] == "train", "kepid"].unique())
    val_stars = set(df.loc[df["split"] == "val", "kepid"].unique())
    test_stars = set(df.loc[df["split"] == "test", "kepid"].unique())
    assert train_stars.isdisjoint(val_stars), "Star overlap between train and val!"
    assert train_stars.isdisjoint(test_stars), "Star overlap between train and test!"
    assert val_stars.isdisjoint(test_stars), "Star overlap between val and test!"

    split_meta: dict[str, Any] = {
        "seed": seed,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "raw_total_rows": int(len(df_raw)),
        "raw_disposition_counts": {str(k): int(v) for k, v in df_raw["koi_disposition"].value_counts(dropna=False).items()},
        "filtered_total_rows": int(len(df)),
        "splits": {},
    }
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        split_meta["splits"][split_name] = {
            "rows": int(len(sub)),
            "unique_stars": int(sub["kepid"].nunique()),
            "confirmed": int((sub["label"] == 1).sum()),
            "false_positive": int((sub["label"] == 0).sum()),
            "positive_rate": round(float(sub["label"].mean()), 4),
        }

    return df, split_meta


def main(force: bool = False, raw_path: Path = KOI_RAW_CSV, filtered_path: Path = KOI_FILTERED_CSV) -> None:
    """Download raw KOI table if needed, filter dispositions, and save star-grouped splits."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if raw_path.exists() and not force:
        logger.info("Using cached raw KOI table at %s", raw_path)
        df_raw = pd.read_csv(raw_path, low_memory=False)
    else:
        df_raw = fetch_koi_table()
        df_raw.to_csv(raw_path, index=False)
        logger.info("Saved raw KOI table to %s", raw_path)

    df_filtered, split_meta = prepare_filtered_splits(df_raw)
    df_filtered.to_csv(filtered_path, index=False)
    SPLITS_JSON.write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    logger.info("Saved filtered KOI dataset (%d rows) to %s", len(df_filtered), filtered_path)
    logger.info("Raw disposition counts: %s", split_meta["raw_disposition_counts"])
    for name, stats in split_meta["splits"].items():
        logger.info(
            "Split %-5s -> rows=%d, stars=%d, CONFIRMED=%d, FALSE POSITIVE=%d (pos_rate=%.3f)",
            name,
            stats["rows"],
            stats["unique_stars"],
            stats["confirmed"],
            stats["false_positive"],
            stats["positive_rate"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NASA KOI cumulative table and create star-grouped splits.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached CSV exists.")
    args = parser.parse_args()
    main(force=args.force)
