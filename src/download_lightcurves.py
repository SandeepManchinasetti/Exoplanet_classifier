"""Download Kepler light curves from MAST via lightkurve with caching, retries, and resume.

Uses persistent HTTP keep-alive sessions to fetch official Kepler long-cadence FITS files
from MAST (archive.stsci.edu) and reads/stitches them with `lightkurve.read()`, falling
back to `lightkurve.search_lightcurve()` when needed. Cached per star (KIC ID) as
compressed .npz files in data/lightcurves/ so memory and disk stay compact on 8GB RAM.
"""

from __future__ import annotations

import argparse
import gc
import logging
import re
import shutil
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import astroquery  # noqa: F401  # Initialize AstropyLogger before adjusting levels
from astroquery.mast import Observations  # noqa: F401
import lightkurve as lk
import numpy as np
import pandas as pd
import requests
import urllib3.util.connection as urllib3_conn

from src.config import (
    KOI_FILTERED_CSV,
    LC_MANIFEST_CSV,
    LIGHTCURVE_CACHE_DIR,
    MAX_LIGHTCURVES,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("download_lightcurves")

# Suppress verbose lightkurve / astroquery info logs during batch downloads
logging.getLogger("lightkurve").setLevel(logging.WARNING)
logging.getLogger("astroquery").setLevel(logging.WARNING)

MAST_S3_BUCKET = "https://stpubdata.s3.amazonaws.com"
MAST_KEPLER_ARCHIVE = "https://archive.stsci.edu/missions/kepler/lightcurves"
_LLC_PATTERN = re.compile(r"kplr\d+-\d+_llc\.fits")
_THREAD_LOCAL = threading.local()


def _enable_ipv4_preference() -> None:
    """Force IPv4 resolution in urllib3 to avoid slow IPv6 blackhole timeouts."""
    urllib3_conn.allowed_gai_family = lambda: socket.AF_INET


def _get_session() -> requests.Session:
    """Return a thread-local persistent HTTP session."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "exoplanet-classifier/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def _reset_session() -> None:
    """Close and discard the thread-local session after a dropped connection."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is not None:
        try:
            sess.close()
        except Exception:  # noqa: BLE001
            pass
        _THREAD_LOCAL.session = None


def select_koi_subset(
    df: pd.DataFrame,
    max_kois: int = MAX_LIGHTCURVES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Select up to `max_kois` KOIs preserving star-grouped splits and class balance."""
    valid_mask = (
        df["koi_period"].notna()
        & (df["koi_period"] > 0)
        & df["koi_time0bk"].notna()
        & df["koi_duration"].notna()
        & (df["koi_duration"] > 0)
    )
    eligible = df[valid_mask].copy()
    if len(eligible) <= max_kois:
        return eligible.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    selected_parts: list[pd.DataFrame] = []
    total_eligible = len(eligible)

    for split_name in ("train", "val", "test"):
        sub = eligible[eligible["split"] == split_name]
        split_quota = max(1, int(round(max_kois * (len(sub) / total_eligible))))

        star_labels = (
            sub.groupby("kepid")["label"]
            .agg(lambda s: int(s.mean() >= 0.5))
            .reset_index()
        )
        chosen_stars: list[int] = []
        for cls in (1, 0):
            cls_stars = star_labels.loc[star_labels["label"] == cls, "kepid"].to_numpy()
            rng.shuffle(cls_stars)
            cls_fraction = float((star_labels["label"] == cls).mean())
            cls_star_budget = max(1, int(round(split_quota * cls_fraction)))
            kois_so_far = 0
            for kepid in cls_stars:
                if kois_so_far >= cls_star_budget:
                    break
                chosen_stars.append(int(kepid))
                kois_so_far += int((sub["kepid"] == kepid).sum())

        selected_parts.append(sub[sub["kepid"].isin(chosen_stars)])

    result = pd.concat(selected_parts, ignore_index=True)
    if len(result) > max_kois:
        excess = len(result) - max_kois
        train_stars = result.loc[result["split"] == "train", "kepid"].unique().tolist()
        drop_stars: list[int] = []
        dropped = 0
        for kepid in reversed(train_stars):
            if dropped >= excess:
                break
            drop_stars.append(int(kepid))
            dropped += int((result["kepid"] == kepid).sum())
        result = result[~result["kepid"].isin(drop_stars)].reset_index(drop=True)

    return result.sort_values(["split", "kepid", "kepoi_name"]).reset_index(drop=True)


def _download_selected_fits(
    sess: requests.Session,
    base_file_url: str,
    filenames: list[str],
    needed_quarters: int,
    star_dir: Path,
) -> lk.LightCurveCollection | None:
    """Select science quarters, fetch FITS files via session, and parse with lightkurve."""
    if not filenames:
        return None

    # Prefer full 90-day science quarters over short commissioning Q0/Q1 when available
    pool = filenames[2:] if len(filenames) > needed_quarters + 2 else filenames
    if len(pool) > needed_quarters:
        step_idx = np.linspace(0, len(pool) - 1, needed_quarters, dtype=int)
        selected_files = [pool[i] for i in step_idx]
    else:
        selected_files = pool

    star_dir.mkdir(parents=True, exist_ok=True)
    lcs: list[lk.LightCurve] = []
    for fname in selected_files:
        local_fits = star_dir / fname
        if not local_fits.exists():
            tmp_fits = local_fits.with_suffix(".fits.part")
            resp = sess.get(base_file_url + fname, timeout=45)
            resp.raise_for_status()
            tmp_fits.write_bytes(resp.content)
            tmp_fits.replace(local_fits)
        lcs.append(lk.read(str(local_fits)))

    return lk.LightCurveCollection(lcs) if lcs else None


def _fetch_via_mast_s3(
    kepid: int,
    needed_quarters: int,
    star_dir: Path,
) -> lk.LightCurveCollection | None:
    """Fetch Kepler _llc.fits from STScI's official public AWS S3 MAST mirror."""
    k9 = f"{kepid:09d}"
    prefix = f"kepler/public/lightcurves/{k9[:4]}/{k9}/"
    sess = _get_session()
    list_resp = sess.get(
        f"{MAST_S3_BUCKET}/",
        params={"list-type": "2", "prefix": prefix},
        timeout=15,
    )
    list_resp.raise_for_status()
    filenames = sorted(set(_LLC_PATTERN.findall(list_resp.text)))
    return _download_selected_fits(
        sess,
        f"{MAST_S3_BUCKET}/{prefix}",
        filenames,
        needed_quarters,
        star_dir,
    )


def _fetch_via_mast_archive(
    kepid: int,
    needed_quarters: int,
    star_dir: Path,
) -> lk.LightCurveCollection | None:
    """Fetch official Kepler _llc.fits files directly from MAST HTTP archive and parse with lightkurve."""
    k9 = f"{kepid:09d}"
    base_url = f"{MAST_KEPLER_ARCHIVE}/{k9[:4]}/{k9}/"
    sess = _get_session()

    idx_resp = sess.get(base_url, timeout=15)
    if idx_resp.status_code == 404:
        return None
    idx_resp.raise_for_status()

    filenames = sorted(set(_LLC_PATTERN.findall(idx_resp.text)))
    return _download_selected_fits(sess, base_url, filenames, needed_quarters, star_dir)


def _fetch_via_lightkurve_search(
    kepid: int,
    needed_quarters: int,
    star_dir: Path,
) -> lk.LightCurveCollection | None:
    """Fallback to lightkurve.search_lightcurve if direct MAST directory lookup yields nothing."""
    search = lk.search_lightcurve(
        f"KIC {kepid}",
        mission="Kepler",
        author="Kepler",
        cadence="long",
    )
    if len(search) == 0:
        return None
    star_dir.mkdir(parents=True, exist_ok=True)
    return search[:needed_quarters].download_all(download_dir=str(star_dir))


def fetch_star_lightcurve(
    kepid: int,
    max_period_days: float,
    cache_dir: Path,
    lk_cache_dir: Path,
    max_quarters: int = 3,
    max_retries: int = 4,
) -> tuple[int, str, int, str]:
    """Download, stitch, and cache a single KIC star's light curve as compressed .npz."""
    npz_path = cache_dir / f"kic_{kepid}.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path) as data:
                n_pts = int(len(data["time"]))
            if n_pts >= 50:
                return kepid, "cached", n_pts, ""
        except Exception:  # noqa: BLE001
            npz_path.unlink(missing_ok=True)

    min_quarters = 1 if max_period_days <= 25.0 else 2
    needed_quarters = int(np.clip(np.ceil((3.0 * max_period_days) / 90.0), min_quarters, max_quarters))
    star_lk_dir = lk_cache_dir / f"kic_{kepid}"
    last_err = ""

    for attempt in range(1, max_retries + 1):
        try:
            lc_collection = _fetch_via_mast_s3(kepid, needed_quarters, star_lk_dir)
            if (lc_collection is None or len(lc_collection) == 0) and attempt == max_retries:
                try:
                    lc_collection = _fetch_via_mast_archive(kepid, needed_quarters, star_lk_dir)
                except Exception:  # noqa: BLE001
                    lc_collection = None
            if (lc_collection is None or len(lc_collection) == 0) and attempt == max_retries:
                lc_collection = _fetch_via_lightkurve_search(kepid, needed_quarters, star_lk_dir)

            if lc_collection is None or len(lc_collection) == 0:
                shutil.rmtree(star_lk_dir, ignore_errors=True)
                return kepid, "not_found", 0, "No Kepler long-cadence light curves found"

            stitched = lc_collection.stitch(corrector_func=lambda x: x.remove_nans().normalize())
            time_arr = np.asarray(stitched.time.value, dtype=np.float64)
            flux_arr = np.asarray(stitched.flux.value, dtype=np.float32)

            valid = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0)
            time_arr = time_arr[valid]
            flux_arr = flux_arr[valid]

            if len(time_arr) < 50:
                shutil.rmtree(star_lk_dir, ignore_errors=True)
                return kepid, "too_short", len(time_arr), "Fewer than 50 valid points after cleaning"

            tmp_path = cache_dir / f".tmp_kic_{kepid}_{threading.get_ident()}.npz"
            np.savez_compressed(tmp_path, time=time_arr, flux=flux_arr)
            tmp_path.replace(npz_path)

            shutil.rmtree(star_lk_dir, ignore_errors=True)
            return kepid, "ok", int(len(time_arr)), ""
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            _reset_session()
            if attempt < max_retries:
                time.sleep(1.0 * (2 ** (attempt - 1)))

    shutil.rmtree(star_lk_dir, ignore_errors=True)
    return kepid, "failed", 0, last_err[:300]


def _write_manifest(
    subset: pd.DataFrame,
    star_results: dict[int, tuple[str, int, str]],
    cache_dir: Path,
    manifest_path: Path,
) -> pd.DataFrame:
    """Persist KOI-level download manifest (supports crash-safe resume)."""
    manifest_rows: list[dict[str, Any]] = []
    for row in subset.itertuples(index=False):
        kepid = int(row.kepid)
        status, n_pts, err = star_results.get(kepid, ("pending", 0, ""))
        usable = status in ("ok", "cached")
        manifest_rows.append(
            {
                "kepid": kepid,
                "kepoi_name": row.kepoi_name,
                "koi_disposition": row.koi_disposition,
                "label": int(row.label),
                "split": row.split,
                "koi_period": float(row.koi_period),
                "koi_time0bk": float(row.koi_time0bk),
                "koi_duration": float(row.koi_duration),
                "status": "ok" if usable else status,
                "n_points": int(n_pts),
                "npz_path": str(cache_dir / f"kic_{kepid}.npz") if usable else "",
                "error": err,
            }
        )
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df


def main(
    max_kois: int = MAX_LIGHTCURVES,
    max_workers: int = 6,
    max_quarters: int = 3,
    data_path: Path = KOI_FILTERED_CSV,
    cache_dir: Path = LIGHTCURVE_CACHE_DIR,
    manifest_path: Path = LC_MANIFEST_CSV,
) -> None:
    """Download light curves for selected KOIs with caching, retry, and resume."""
    set_seed(RANDOM_SEED)
    _enable_ipv4_preference()

    if not data_path.exists():
        raise FileNotFoundError(f"Filtered KOI dataset not found at {data_path}. Run download_koi.py first.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    lk_cache_dir = cache_dir / ".lk_tmp"
    lk_cache_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)
    subset = select_koi_subset(df, max_kois=max_kois, seed=RANDOM_SEED)
    star_periods = subset.groupby("kepid")["koi_period"].max().to_dict()
    unique_stars = sorted(star_periods.keys())

    logger.info(
        "Selected %d KOIs across %d unique stars (train=%d, val=%d, test=%d).",
        len(subset),
        len(unique_stars),
        int((subset["split"] == "train").sum()),
        int((subset["split"] == "val").sum()),
        int((subset["split"] == "test").sum()),
    )

    star_results: dict[int, tuple[str, int, str]] = {}
    for kepid in unique_stars:
        npz_path = cache_dir / f"kic_{kepid}.npz"
        if npz_path.exists():
            try:
                with np.load(npz_path) as data:
                    n_pts = int(len(data["time"]))
                if n_pts >= 50:
                    star_results[kepid] = ("cached", n_pts, "")
            except Exception:  # noqa: BLE001
                npz_path.unlink(missing_ok=True)

    pending_stars = [k for k in unique_stars if k not in star_results]
    logger.info("Already cached: %d stars | Pending download: %d stars", len(star_results), len(pending_stars))

    completed = 0
    t_start = time.time()

    if pending_stars:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    fetch_star_lightcurve,
                    kepid,
                    float(star_periods[kepid]),
                    cache_dir,
                    lk_cache_dir,
                    max_quarters,
                ): kepid
                for kepid in pending_stars
            }
            for fut in as_completed(futures):
                kepid, status, n_pts, err = fut.result()
                star_results[kepid] = (status, n_pts, err)
                completed += 1
                if completed % 25 == 0 or completed == len(pending_stars):
                    elapsed = max(time.time() - t_start, 1e-3)
                    rate = completed / elapsed
                    ok_cnt = sum(1 for v in star_results.values() if v[0] in ("ok", "cached"))
                    logger.info(
                        "Progress: %d/%d stars fetched (%.2f stars/s) | total available=%d/%d",
                        completed,
                        len(pending_stars),
                        rate,
                        ok_cnt,
                        len(unique_stars),
                    )
                    _write_manifest(subset, star_results, cache_dir, manifest_path)
                    gc.collect()

    shutil.rmtree(lk_cache_dir, ignore_errors=True)
    manifest_df = _write_manifest(subset, star_results, cache_dir, manifest_path)

    ok_kois = manifest_df[manifest_df["status"] == "ok"]
    logger.info(
        "Light-curve manifest saved to %s | usable KOIs=%d/%d (train=%d, val=%d, test=%d)",
        manifest_path,
        len(ok_kois),
        len(manifest_df),
        int((ok_kois["split"] == "train").sum()),
        int((ok_kois["split"] == "val").sum()),
        int((ok_kois["split"] == "test").sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Kepler light curves via lightkurve.")
    parser.add_argument("--max-kois", type=int, default=MAX_LIGHTCURVES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-quarters", type=int, default=3)
    args = parser.parse_args()
    main(max_kois=args.max_kois, max_workers=args.workers, max_quarters=args.max_quarters)
