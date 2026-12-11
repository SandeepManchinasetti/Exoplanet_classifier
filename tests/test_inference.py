"""Tests for the shared inference helpers (no trained artifacts required)."""

from __future__ import annotations

import numpy as np

import src  # noqa: F401
from src.inference import (
    LABEL_FALSE_POSITIVE,
    LABEL_PLANET,
    combine_probabilities,
    estimate_transit_features,
    label_for,
)
from src.lc_utils import build_cnn_views


class _StubBundle:
    """Minimal stand-in exposing the attributes combine_probabilities needs."""

    xgb_weight = 0.5


def _synthetic_transit_views():
    period = 4.0
    t0 = 140.0
    duration_hours = 3.0
    time = np.linspace(120.0, 200.0, 6000)
    phase_days = np.abs(((time - t0 + 0.5 * period) % period) - 0.5 * period)
    flux = 10000.0 * (1.0 + 0.001 * np.sin(2 * np.pi * time / 9.0))
    flux[phase_days <= (duration_hours / 24.0) / 2.0] *= 0.995
    return build_cnn_views(time, flux, period=period, t0=t0, duration_hours=duration_hours), period


def test_estimate_transit_features_recovers_depth_and_duration() -> None:
    views, period = _synthetic_transit_views()
    features = estimate_transit_features(views, period)

    assert features["koi_period"] == period
    # Injected depth is 0.5 % = 5000 ppm; binned medians recover most of it.
    assert 3000 < features["koi_depth"] < 6500
    # Duration should be within a factor of two of the injected 3 hours.
    assert 1.0 < features["koi_duration"] < 6.0
    assert features["koi_model_snr"] > 3.0


def test_label_and_combine_probabilities() -> None:
    label, confidence = label_for(0.9)
    assert label == LABEL_PLANET
    assert confidence == 0.9

    label, confidence = label_for(0.2)
    assert label == LABEL_FALSE_POSITIVE
    assert confidence == np.float64(0.8) or abs(confidence - 0.8) < 1e-9

    assert abs(combine_probabilities(_StubBundle(), 0.8, 0.4) - 0.6) < 1e-9
    # Missing CNN falls back to the tabular probability.
    assert abs(combine_probabilities(_StubBundle(), 0.7, None) - 0.7) < 1e-9
