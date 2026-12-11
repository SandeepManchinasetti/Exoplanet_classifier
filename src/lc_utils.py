"""Shared light-curve cleaning, flattening, phase-folding, and view-binning utilities.

Used by both offline preprocessing (`src/preprocess.py`) and live inference (`api/main.py`)
to prevent training/serving skew.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import binned_statistic

from src.config import GLOBAL_VIEW_BINS, LOCAL_VIEW_BINS


def _estimate_t0_and_duration(
    time: np.ndarray,
    flux_norm: np.ndarray,
    period: float,
) -> tuple[float, float]:
    """Estimate transit epoch t0 and duration (hours) from a light curve given period."""
    t_ref = float(time[0])
    phase_0_1 = ((time - t_ref) % period) / period
    n_bins = min(max(50, len(time) // 10), 400)
    medians, edges, _ = binned_statistic(
        phase_0_1, flux_norm, statistic="median", bins=n_bins, range=(0.0, 1.0)
    )
    valid = np.isfinite(medians)
    if not np.any(valid):
        return t_ref, max(1.0, min(12.0, 0.04 * period * 24.0))

    min_idx = int(np.nanargmin(medians))
    best_phase = 0.5 * (edges[min_idx] + edges[min_idx + 1])
    t0 = t_ref + float(best_phase) * period

    # Estimate duration from contiguous bins around minimum below half-depth
    baseline = float(np.nanmedian(medians))
    min_val = float(medians[min_idx])
    depth = baseline - min_val
    if depth > 1e-5:
        thresh = baseline - 0.5 * depth
        # Wrap around circularly
        rolled = np.roll(medians, n_bins // 2 - min_idx)
        center = n_bins // 2
        left = center
        while left > 0 and np.isfinite(rolled[left - 1]) and rolled[left - 1] <= thresh:
            left -= 1
        right = center
        while right < n_bins - 1 and np.isfinite(rolled[right + 1]) and rolled[right + 1] <= thresh:
            right += 1
        # Refine t0 to the midpoint of the contiguous transit trough
        center_offset = 0.5 * (left + right) - center
        refined_phase = (best_phase + center_offset / n_bins) % 1.0
        t0 = t_ref + float(refined_phase) * period
        frac = max((right - left + 1) / n_bins, 0.008)
        dur_hours = float(np.clip(frac * period * 24.0, 0.5, min(24.0, 0.2 * period * 24.0)))
    else:
        dur_hours = float(np.clip(0.04 * period * 24.0, 0.5, 12.0))

    return t0, dur_hours


def clean_and_flatten(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float | None = None,
    duration_hours: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Clean NaNs/outliers, normalize raw flux, and flatten stellar variability.

    Returns:
        time_clean: sorted finite timestamps
        flux_raw_norm: median-normalized raw flux (around 1.0)
        flux_flat: flattened flux (around 1.0) with transit dips preserved
        t0_used: transit epoch in same time frame as `time`
        duration_hours_used: transit duration in hours
    """
    time_arr = np.asarray(time, dtype=np.float64)
    flux_arr = np.asarray(flux, dtype=np.float64)

    mask = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0)
    time_arr = time_arr[mask]
    flux_arr = flux_arr[mask]

    if len(time_arr) < 20:
        raise ValueError(f"Light curve has too few valid points ({len(time_arr)} < 20).")

    order = np.argsort(time_arr)
    time_arr = time_arr[order]
    flux_arr = flux_arr[order]

    # Remove extreme upward flares (> 5 MAD above median), keeping downward transits
    med = float(np.median(flux_arr))
    if med <= 0:
        med = float(np.mean(flux_arr))
    flux_raw_norm = flux_arr / med
    mad = float(np.median(np.abs(flux_raw_norm - 1.0))) * 1.4826
    if mad > 0:
        keep = flux_raw_norm <= (1.0 + 6.0 * mad)
        if np.sum(keep) >= 20:
            time_arr = time_arr[keep]
            flux_raw_norm = flux_raw_norm[keep]

    if t0 is None or not np.isfinite(t0):
        est_t0, est_dur = _estimate_t0_and_duration(time_arr, flux_raw_norm, period)
        t0_used = est_t0
        if duration_hours is None or not np.isfinite(duration_hours) or duration_hours <= 0:
            duration_hours_used = est_dur
        else:
            duration_hours_used = float(duration_hours)
    else:
        t0_used = float(t0)
        if duration_hours is None or not np.isfinite(duration_hours) or duration_hours <= 0:
            _, est_dur = _estimate_t0_and_duration(time_arr, flux_raw_norm, period)
            duration_hours_used = est_dur
        else:
            duration_hours_used = float(duration_hours)

    duration_days = duration_hours_used / 24.0

    # Transit mask: points within +-1.25 durations of transit midpoints are masked from continuum fit
    phase_days = np.abs(((time_arr - t0_used + 0.5 * period) % period) - 0.5 * period)
    in_transit = phase_days <= max(1.25 * duration_days, 0.01 * period)

    flux_flat = _flatten_continuum(time_arr, flux_raw_norm, in_transit, duration_days)
    return time_arr, flux_raw_norm, flux_flat, t0_used, duration_hours_used


def _flatten_continuum(
    time: np.ndarray,
    flux_norm: np.ndarray,
    in_transit: np.ndarray,
    duration_days: float,
) -> np.ndarray:
    """Flatten long-term stellar variability using iterative Savitzky-Golay / spline interpolation."""
    n = len(time)
    if n < 35:
        med = np.median(flux_norm[~in_transit]) if np.any(~in_transit) else np.median(flux_norm)
        return flux_norm / max(float(med), 1e-6)

    # Estimate typical cadence in days
    dt = float(np.median(np.diff(time)))
    dt = max(dt, 1e-4)

    # Window length: ~3x transit duration or ~2.5 days, whichever is larger, capped at n-1
    target_days = max(2.5, 6.0 * duration_days)
    win = int(round(target_days / dt))
    win = max(51, win)
    if win >= n:
        win = max(11, (n // 2) * 2 - 1)
    if win % 2 == 0:
        win += 1
    if win >= n:
        win = n - 1 if n % 2 == 0 else n - 2
    if win < 5:
        return flux_norm / max(float(np.median(flux_norm)), 1e-6)

    # Interpolate across masked transit points before Savitzky-Golay smoothing
    oot_mask = ~in_transit
    if np.sum(oot_mask) < max(15, int(0.1 * n)):
        oot_mask = np.ones(n, dtype=bool)

    work_flux = flux_norm.copy()
    if not np.all(oot_mask):
        work_flux = np.interp(time, time[oot_mask], flux_norm[oot_mask])

    # Iterative sigma clipping on out-of-transit continuum
    trend = savgol_filter(work_flux, window_length=win, polyorder=2, mode="interp")
    for _ in range(2):
        resid = work_flux - trend
        sigma = float(np.median(np.abs(resid))) * 1.4826
        if sigma <= 0:
            break
        good = oot_mask & (np.abs(flux_norm - trend) <= 3.0 * sigma)
        if np.sum(good) < max(15, int(0.1 * n)):
            break
        work_flux = np.interp(time, time[good], flux_norm[good])
        trend = savgol_filter(work_flux, window_length=win, polyorder=2, mode="interp")

    trend = np.where(trend > 0.1, trend, 1.0)
    flattened = flux_norm / trend
    # Re-center out-of-transit median exactly to 1.0
    oot_med = float(np.median(flattened[oot_mask])) if np.any(oot_mask) else float(np.median(flattened))
    if oot_med > 0:
        flattened = flattened / oot_med
    return flattened


def phase_fold(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Fold timestamps on `period` centered at `t0`, returning phase in [-0.5, 0.5)."""
    return ((time - t0 + 0.5 * period) % period) / period - 0.5


def bin_and_normalize_view(
    phase: np.ndarray,
    flux: np.ndarray,
    num_bins: int,
    phase_min: float,
    phase_max: float,
) -> np.ndarray:
    """Bin phase-folded flux into `num_bins` medians and normalize for CNN input.

    Empty bins are linearly interpolated across valid bins. The resulting vector
    is shifted to zero median and scaled so the deepest negative transit dip is -1.0.
    """
    in_range = (phase >= phase_min) & (phase <= phase_max)
    if np.sum(in_range) == 0:
        return np.zeros(num_bins, dtype=np.float32)

    medians, _, _ = binned_statistic(
        phase[in_range],
        flux[in_range],
        statistic="median",
        bins=num_bins,
        range=(phase_min, phase_max),
    )

    valid = np.isfinite(medians)
    if not np.any(valid):
        return np.zeros(num_bins, dtype=np.float32)

    if not np.all(valid):
        idx = np.arange(num_bins)
        medians = np.interp(idx, idx[valid], medians[valid])

    centered = medians - float(np.median(medians))
    min_val = float(np.min(centered))
    if min_val < -1e-6:
        normalized = centered / abs(min_val)
    else:
        std_val = float(np.std(centered))
        normalized = centered / max(std_val, 1.0)

    return np.clip(normalized, -2.0, 2.0).astype(np.float32)


def build_cnn_views(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float | None = None,
    duration_hours: float | None = None,
    global_bins: int = GLOBAL_VIEW_BINS,
    local_bins: int = LOCAL_VIEW_BINS,
) -> dict[str, Any]:
    """Compute global (2001) and local (201) CNN input views plus plotting series."""
    if period <= 0 or not np.isfinite(period):
        raise ValueError(f"Period must be a positive finite number, got {period}.")

    time_clean, flux_raw_norm, flux_flat, t0_used, dur_hours_used = clean_and_flatten(
        time=time,
        flux=flux,
        period=period,
        t0=t0,
        duration_hours=duration_hours,
    )
    phase = phase_fold(time_clean, period=period, t0=t0_used)

    # Global view covers full phase [-0.5, 0.5]
    global_view = bin_and_normalize_view(phase, flux_flat, global_bins, -0.5, 0.5)

    # Local view covers +-4 transit durations around phase 0 (clamped to [-0.5, 0.5])
    duration_phase = (dur_hours_used / 24.0) / period
    half_local = float(np.clip(4.0 * duration_phase, 0.015, 0.5))
    local_view = bin_and_normalize_view(phase, flux_flat, local_bins, -half_local, half_local)

    return {
        "global_view": global_view,
        "local_view": local_view,
        "time": time_clean,
        "flux_raw_norm": flux_raw_norm,
        "flux_flat": flux_flat,
        "phase": phase,
        "t0": t0_used,
        "duration_hours": dur_hours_used,
        "local_half_phase": half_local,
    }


def downsample_for_plot(
    time: np.ndarray,
    flux_raw: np.ndarray,
    phase: np.ndarray,
    flux_flat: np.ndarray,
    max_raw_points: int = 400,
    max_folded_points: int = 400,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Downsample raw and folded series to compact JSON lists for Recharts plotting."""
    # Raw series: uniform stride sample preserving temporal coverage
    n = len(time)
    if n > max_raw_points:
        idx = np.linspace(0, n - 1, max_raw_points, dtype=int)
    else:
        idx = np.arange(n, dtype=int)

    t0_ref = float(time[0])
    raw_points = [
        {"time": round(float(time[i] - t0_ref), 4), "flux": round(float(flux_raw[i]), 6)}
        for i in idx
    ]

    # Folded series: binned median across [-0.5, 0.5] plus zoom weight near transit
    n_bins = min(max_folded_points, max(60, n // 2))
    medians, edges, _ = binned_statistic(
        phase, flux_flat, statistic="median", bins=n_bins, range=(-0.5, 0.5)
    )
    folded_points: list[dict[str, float]] = []
    for i in range(n_bins):
        if np.isfinite(medians[i]):
            center_phase = 0.5 * (edges[i] + edges[i + 1])
            folded_points.append(
                {"phase": round(float(center_phase), 5), "flux": round(float(medians[i]), 6)}
            )

    return raw_points, folded_points
