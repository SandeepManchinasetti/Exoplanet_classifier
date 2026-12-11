"""Preprocess downloaded Kepler light curves into global (2001) and local (201) .npy arrays.

Pipeline per KOI:
  1. Load cached star light curve (time in BKJD, normalized flux)
  2. Clean NaNs/outliers and flatten stellar variability with transit masking
  3. Phase-fold on koi_period centered at koi_time0bk
  4. Bin medians into global view (2001 pts) and local view (201 pts, +-4 durations)
  5. Save split arrays (train / val / test) as .npy files + aligned metadata CSV
"""

from __future__ import annotations

import argparse
import gc
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    GLOBAL_VIEW_BINS,
    LC_MANIFEST_CSV,
    LOCAL_VIEW_BINS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    set_seed,
)
from src.lc_utils import build_cnn_views

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("preprocess")


@lru_cache(maxsize=16)
def _load_star_npz(npz_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load cached star light-curve arrays with bounded LRU cache for multi-KOI stars."""
    with np.load(npz_path) as data:
        time_arr = np.asarray(data["time"], dtype=np.float64)
        flux_arr = np.asarray(data["flux"], dtype=np.float64)
    return time_arr, flux_arr


def preprocess_all(
    manifest_path: Path = LC_MANIFEST_CSV,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, int]:
    """Preprocess all downloaded light curves into train/val/test .npy files."""
    set_seed(RANDOM_SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Light-curve manifest not found at {manifest_path}. Run download_lightcurves.py first."
        )

    manifest = pd.read_csv(manifest_path)
    usable = manifest[manifest["status"] == "ok"].copy()
    usable = usable.sort_values(["split", "kepid", "kepoi_name"]).reset_index(drop=True)

    if len(usable) == 0:
        raise RuntimeError("No usable light curves found in manifest.")

    logger.info("Preprocessing %d usable KOIs...", len(usable))

    split_buffers: dict[str, dict[str, list]] = {
        split: {"global": [], "local": [], "label": [], "meta": []}
        for split in ("train", "val", "test")
    }

    skipped = 0
    for idx, row in enumerate(usable.itertuples(index=False), start=1):
        try:
            time_arr, flux_arr = _load_star_npz(str(row.npz_path))
            views = build_cnn_views(
                time=time_arr,
                flux=flux_arr,
                period=float(row.koi_period),
                t0=float(row.koi_time0bk),
                duration_hours=float(row.koi_duration),
                global_bins=GLOBAL_VIEW_BINS,
                local_bins=LOCAL_VIEW_BINS,
            )
            split_name = str(row.split)
            split_buffers[split_name]["global"].append(views["global_view"])
            split_buffers[split_name]["local"].append(views["local_view"])
            split_buffers[split_name]["label"].append(int(row.label))
            split_buffers[split_name]["meta"].append(
                {
                    "kepid": int(row.kepid),
                    "kepoi_name": str(row.kepoi_name),
                    "koi_disposition": str(row.koi_disposition),
                    "label": int(row.label),
                    "split": split_name,
                    "koi_period": float(row.koi_period),
                    "koi_time0bk": float(row.koi_time0bk),
                    "koi_duration": float(row.koi_duration),
                }
            )
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            logger.warning("Skipped %s (KIC %s): %s", row.kepoi_name, row.kepid, exc)

        if idx % 500 == 0:
            logger.info("Preprocessed %d/%d KOIs...", idx, len(usable))
            gc.collect()

    all_meta_rows: list[dict] = []
    counts: dict[str, int] = {"skipped": skipped}

    for split_name in ("train", "val", "test"):
        buf = split_buffers[split_name]
        if buf["global"]:
            x_global = np.stack(buf["global"], axis=0).astype(np.float32)
            x_local = np.stack(buf["local"], axis=0).astype(np.float32)
            y = np.asarray(buf["label"], dtype=np.int64)
        else:
            x_global = np.empty((0, GLOBAL_VIEW_BINS), dtype=np.float32)
            x_local = np.empty((0, LOCAL_VIEW_BINS), dtype=np.float32)
            y = np.empty((0,), dtype=np.int64)

        np.save(output_dir / f"X_global_{split_name}.npy", x_global)
        np.save(output_dir / f"X_local_{split_name}.npy", x_local)
        np.save(output_dir / f"y_{split_name}.npy", y)

        all_meta_rows.extend(buf["meta"])
        counts[split_name] = int(len(y))
        logger.info(
            "Saved %-5s -> global=%s, local=%s, pos=%d, neg=%d",
            split_name,
            x_global.shape,
            x_local.shape,
            int(np.sum(y == 1)),
            int(np.sum(y == 0)),
        )

    meta_df = pd.DataFrame(all_meta_rows)
    meta_df.to_csv(output_dir / "preprocessed_metadata.csv", index=False)
    _load_star_npz.cache_clear()
    logger.info("Preprocessing complete (total=%d, skipped=%d).", len(meta_df), skipped)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Kepler light curves to global/local .npy arrays.")
    parser.add_argument("--manifest", type=Path, default=LC_MANIFEST_CSV)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()
    preprocess_all(manifest_path=args.manifest, output_dir=args.output_dir)
