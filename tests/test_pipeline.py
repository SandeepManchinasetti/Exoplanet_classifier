"""Unit tests for data splitting, light-curve preprocessing, CNN architecture, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.cnn_model import DualBranchExoplanetCNN
from src.config import GLOBAL_VIEW_BINS, LOCAL_VIEW_BINS, TABULAR_FEATURES
from src.download_koi import prepare_filtered_splits
from src.ensemble import average_probabilities
from src.lc_utils import build_cnn_views, downsample_for_plot
from src.metrics_utils import compute_classification_metrics, recall_at_precision


def _make_synthetic_koi_df() -> pd.DataFrame:
    rows = []
    for star_idx in range(40):
        kepid = 100000 + star_idx
        disp = "CONFIRMED" if star_idx % 3 == 0 else ("CANDIDATE" if star_idx % 10 == 9 else "FALSE POSITIVE")
        for planet_num in range(1, 1 + (star_idx % 2) + 1):
            row = {
                "kepid": kepid,
                "kepoi_name": f"K{star_idx:05d}.0{planet_num}",
                "koi_disposition": disp,
                "koi_time0bk": 132.5,
            }
            for f in TABULAR_FEATURES:
                row[f] = 0.0 if f.startswith("koi_fpflag_") else float(planet_num * 2.5)
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_filtered_splits_drops_candidate_and_keeps_star_groups() -> None:
    raw = _make_synthetic_koi_df()
    filtered, meta = prepare_filtered_splits(raw, seed=42)

    assert "CANDIDATE" not in set(filtered["koi_disposition"])
    assert set(filtered["split"].unique()).issubset({"train", "val", "test"})

    train_stars = set(filtered.loc[filtered["split"] == "train", "kepid"])
    val_stars = set(filtered.loc[filtered["split"] == "val", "kepid"])
    test_stars = set(filtered.loc[filtered["split"] == "test", "kepid"])
    assert train_stars.isdisjoint(val_stars)
    assert train_stars.isdisjoint(test_stars)
    assert val_stars.isdisjoint(test_stars)
    assert meta["filtered_total_rows"] == len(filtered)


def test_build_cnn_views_known_and_auto_t0() -> None:
    period = 5.0
    t0 = 132.0
    duration_hours = 3.0
    time = np.linspace(120.0, 210.0, 4500)
    # Inject periodic box transit of depth 1%
    phase_days = np.abs(((time - t0 + 0.5 * period) % period) - 0.5 * period)
    flux = 10000.0 * (1.0 + 0.002 * np.sin(2 * np.pi * time / 14.0))
    flux[phase_days <= (duration_hours / 24.0) / 2.0] *= 0.99

    views_known = build_cnn_views(time, flux, period=period, t0=t0, duration_hours=duration_hours)
    assert views_known["global_view"].shape == (GLOBAL_VIEW_BINS,)
    assert views_known["local_view"].shape == (LOCAL_VIEW_BINS,)
    assert np.isfinite(views_known["global_view"]).all()
    assert np.isfinite(views_known["local_view"]).all()
    # Deepest dip should be centered around bin 100 (box transit spans ~25 bins)
    assert views_known["local_view"][LOCAL_VIEW_BINS // 2] < -0.95
    dip_bins = np.where(views_known["local_view"] < -0.5)[0]
    assert abs(float(np.mean(dip_bins)) - (LOCAL_VIEW_BINS // 2)) <= 2.0

    # Without t0 and duration_hours (CSV upload scenario)
    views_auto = build_cnn_views(time, flux, period=period, t0=None, duration_hours=None)
    assert views_auto["global_view"].shape == (GLOBAL_VIEW_BINS,)
    assert views_auto["local_view"].shape == (LOCAL_VIEW_BINS,)
    auto_dip_bins = np.where(views_auto["local_view"] < -0.5)[0]
    assert len(auto_dip_bins) > 0
    assert abs(float(np.mean(auto_dip_bins)) - (LOCAL_VIEW_BINS // 2)) <= 8.0

    raw_pts, folded_pts = downsample_for_plot(
        views_auto["time"],
        views_auto["flux_raw_norm"],
        views_auto["phase"],
        views_auto["flux_flat"],
    )
    assert 0 < len(raw_pts) <= 400
    assert 0 < len(folded_pts) <= 400


def test_cnn_forward_and_metrics_and_ensemble() -> None:
    model = DualBranchExoplanetCNN()
    global_view = torch.randn(4, 1, GLOBAL_VIEW_BINS)
    local_view = torch.randn(4, 1, LOCAL_VIEW_BINS)
    out = model(global_view, local_view)
    assert out.shape == (4,)

    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.2, 0.3, 0.75, 0.85, 0.95])
    rec90, _ = recall_at_precision(y_true, y_prob, min_precision=0.90)
    assert rec90 == 1.0

    m = compute_classification_metrics(y_true, y_prob)
    assert "accuracy" not in m
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert np.isclose(average_probabilities(0.8, 0.4), 0.6)
