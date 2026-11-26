"""Tests for training-baseline loading and PSI batch drift detection."""

import numpy as np
import pandas as pd

from pipeline.config import FEATURE_COLUMNS
from services.drift_service import (
    analyze_batch_drift,
    compute_psi,
    load_reference_baseline_from_path,
)
from utils.sample_data import SCENARIO_PRESETS


def test_reference_baseline_loads_all_features() -> None:
    """Training reference baseline JSON loads cleanly for all 29 canonical features."""
    baseline, err = load_reference_baseline_from_path()
    assert err is None
    assert baseline is not None
    assert set(FEATURE_COLUMNS).issubset(baseline["features"].keys())


def test_drift_monitor_flags_shifted_synthetic_batch() -> None:
    """Extreme fraud-heavy batch exhibits significantly higher PSI than centered baseline samples."""
    high_row = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
    shifted_df = pd.DataFrame([high_row] * 10)
    drift_shifted = analyze_batch_drift(shifted_df, batch_fraud_rate_pct=100.0)

    assert drift_shifted.baseline_available is True
    assert drift_shifted.overall_status == "Significant Drift"
    assert drift_shifted.max_psi >= 0.25
    assert "V14" in drift_shifted.drifted_features
    assert not drift_shifted.feature_drift_df.empty


def test_compute_psi_handles_duplicate_edges_and_empty_inputs() -> None:
    """PSI calculation remains finite for duplicate quantile boundaries or empty arrays."""
    edges = [0.0, 0.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0]
    vals = np.array([0.0, 0.5, 3.0, 15.0, 75.0])
    psi = compute_psi(edges, vals)
    assert np.isfinite(psi) and psi >= 0.0
    assert compute_psi(edges, np.array([])) == 0.0
