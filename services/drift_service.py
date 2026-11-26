"""Data and prediction drift monitoring comparing incoming batches against training baseline."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st

from pipeline.config import FEATURE_COLUMNS, PRIMARY_DIAGNOSTIC_FEATURES, REFERENCE_BASELINE_PATH


@dataclass
class BatchDriftReport:
    """Summary of feature distribution shift (PSI / Z-shift) and alert-rate delta for a batch."""

    baseline_available: bool
    baseline_source: str
    baseline_fraud_rate_pct: float
    batch_fraud_rate_pct: float
    overall_status: str
    max_psi: float
    mean_psi: float
    drifted_features: List[str]
    moderate_features: List[str]
    feature_drift_df: pd.DataFrame
    note: str = ""


def load_reference_baseline_from_path(
    baseline_path: Path = REFERENCE_BASELINE_PATH,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load training-split reference distribution JSON without Streamlit caching."""
    if not baseline_path.exists():
        return None, f"Reference baseline not found at {baseline_path}"
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        return data, None
    except Exception as exc:
        return None, f"Failed to parse reference baseline: {type(exc).__name__}: {exc}"


@st.cache_data(show_spinner=False)
def load_reference_baseline(
    baseline_path: Path = REFERENCE_BASELINE_PATH,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load cached training-split reference distribution JSON."""
    return load_reference_baseline_from_path(baseline_path)


def _merge_quantile_bins(decile_edges: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse duplicate quantile bin boundaries and accumulate expected decile probabilities."""
    if len(decile_edges) < 3:
        return np.array([-np.inf, np.inf]), np.array([1.0])

    raw_inner = decile_edges[1:-1]
    n_deciles = len(decile_edges) - 1
    decile_prob = 1.0 / float(n_deciles)

    unique_inner: List[float] = []
    expected_probs: List[float] = []
    current_mass = decile_prob

    for edge in raw_inner:
        if not unique_inner or edge > unique_inner[-1] + 1e-12:
            unique_inner.append(float(edge))
            expected_probs.append(current_mass)
            current_mass = decile_prob
        else:
            expected_probs[-1] += decile_prob

    expected_probs.append(current_mass)
    edges = np.array([-np.inf, *unique_inner, np.inf], dtype=float)
    exp_arr = np.asarray(expected_probs, dtype=float)
    exp_arr = exp_arr / exp_arr.sum()
    return edges, exp_arr


def compute_psi(decile_edges: List[float], actual_values: np.ndarray) -> float:
    """Compute Population Stability Index (PSI) between training deciles and incoming numeric values."""
    arr = np.asarray(actual_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0

    bin_edges, expected_pct = _merge_quantile_bins(decile_edges)
    if len(bin_edges) <= 2:
        return 0.0

    counts, _ = np.histogram(arr, bins=bin_edges)
    actual_pct = counts.astype(float) / float(arr.size)

    eps = 1e-4
    exp_safe = np.clip(expected_pct, eps, None)
    act_safe = np.clip(actual_pct, eps, None)
    psi = float(np.sum((act_safe - exp_safe) * np.log(act_safe / exp_safe)))
    return max(0.0, psi)


def _classify_psi(psi_value: float) -> str:
    """Map PSI threshold to standard operational drift status."""
    if psi_value >= 0.25:
        return "Significant Drift"
    if psi_value >= 0.10:
        return "Moderate Shift"
    return "Stable"


def analyze_batch_drift(
    valid_df: pd.DataFrame,
    batch_fraud_rate_pct: float = 0.0,
    baseline_path: Path = REFERENCE_BASELINE_PATH,
) -> BatchDriftReport:
    """Evaluate feature-level PSI and standardized mean shifts for a validated transaction batch."""
    baseline, err = load_reference_baseline_from_path(baseline_path)
    if baseline is None or "features" not in baseline:
        return BatchDriftReport(
            baseline_available=False,
            baseline_source="Unavailable",
            baseline_fraud_rate_pct=0.0,
            batch_fraud_rate_pct=float(batch_fraud_rate_pct),
            overall_status="Unavailable",
            max_psi=0.0,
            mean_psi=0.0,
            drifted_features=[],
            moderate_features=[],
            feature_drift_df=pd.DataFrame(),
            note=err or "Reference baseline JSON missing.",
        )

    if valid_df is None or valid_df.empty:
        return BatchDriftReport(
            baseline_available=True,
            baseline_source=str(baseline.get("source", "train split")),
            baseline_fraud_rate_pct=round(float(baseline.get("train_fraud_rate", 0.0)) * 100.0, 3),
            batch_fraud_rate_pct=float(batch_fraud_rate_pct),
            overall_status="Skipped",
            max_psi=0.0,
            mean_psi=0.0,
            drifted_features=[],
            moderate_features=[],
            feature_drift_df=pd.DataFrame(),
            note="No valid rows available for drift analysis.",
        )

    feat_stats: Dict[str, Any] = baseline["features"]
    monitored_cols = [col for col in FEATURE_COLUMNS if col in valid_df.columns and col in feat_stats]
    rows: List[Dict[str, Any]] = []

    for col in monitored_cols:
        stats = feat_stats[col]
        vals = pd.to_numeric(valid_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue

        ref_mean = float(stats["mean"])
        ref_std = float(stats["std"]) if float(stats["std"]) > 1e-9 else 1.0
        batch_mean = float(np.mean(vals))
        z_shift = (batch_mean - ref_mean) / ref_std
        psi_val = compute_psi(stats.get("decile_edges", []), vals)
        status = _classify_psi(psi_val)

        rows.append(
            {
                "Feature": col,
                "Priority": "Diagnostic" if col in PRIMARY_DIAGNOSTIC_FEATURES or col == "Amount" else "PCA",
                "Train Mean": round(ref_mean, 3),
                "Batch Mean": round(batch_mean, 3),
                "Mean Shift (σ)": round(z_shift, 2),
                "PSI": round(psi_val, 4),
                "Status": status,
            }
        )

    drift_df = pd.DataFrame(rows)
    if not drift_df.empty:
        drift_df = drift_df.sort_values(by=["PSI", "Feature"], ascending=[False, True]).reset_index(drop=True)
        max_psi = float(drift_df["PSI"].max())
        mean_psi = float(drift_df["PSI"].mean())
        drifted = drift_df.loc[drift_df["Status"] == "Significant Drift", "Feature"].tolist()
        moderate = drift_df.loc[drift_df["Status"] == "Moderate Shift", "Feature"].tolist()
        overall_status = _classify_psi(max_psi)
    else:
        max_psi = 0.0
        mean_psi = 0.0
        drifted = []
        moderate = []
        overall_status = "Stable"

    sample_note = ""
    if len(valid_df) < 30:
        sample_note = (
            f"Small batch size (n={len(valid_df)}): PSI is sensitive on batches under 30 rows; "
            "treat extreme shifts as sample composition alerts (e.g., synthetic high-risk rows)."
        )

    return BatchDriftReport(
        baseline_available=True,
        baseline_source=str(baseline.get("source", "train split")),
        baseline_fraud_rate_pct=round(float(baseline.get("train_fraud_rate", 0.0)) * 100.0, 3),
        batch_fraud_rate_pct=round(float(batch_fraud_rate_pct), 2),
        overall_status=overall_status,
        max_psi=round(max_psi, 4),
        mean_psi=round(mean_psi, 4),
        drifted_features=drifted,
        moderate_features=moderate,
        feature_drift_df=drift_df,
        note=sample_note,
    )
