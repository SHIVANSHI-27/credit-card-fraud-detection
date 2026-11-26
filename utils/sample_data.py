"""Preset transaction scenarios and sample CSV template helpers."""

from typing import Dict, List
import pandas as pd

from pipeline.config import FEATURE_COLUMNS, PCA_FEATURES


def _build_preset(amount: float, overrides: Dict[str, float]) -> Dict[str, float]:
    """Create a full 29-feature transaction dictionary with zero defaults for unspecified PCA dimensions."""
    values: Dict[str, float] = {feature: 0.0 for feature in PCA_FEATURES}
    values.update(overrides)
    values["Amount"] = amount
    return values


SCENARIO_PRESETS: Dict[str, Dict[str, float]] = {
    "Custom Transaction": _build_preset(120.00, {}),
    "Typical Normal Purchase ($35.00)": _build_preset(
        35.00,
        {"V14": 0.2, "V4": 0.1},
    ),
    "Borderline Anomaly ($420.00)": _build_preset(
        420.00,
        {"V14": -4.5, "V4": 2.9, "V10": -2.7, "V12": -3.4, "V17": -2.7, "V11": 2.2, "V16": -1.6, "V3": -1.9},
    ),
    "High-Risk Pattern ($1,850.50)": _build_preset(
        1850.50,
        {"V14": -9.5, "V4": 6.2, "V10": -6.0, "V12": -7.5, "V17": -8.0, "V11": 5.0, "V16": -4.5, "V3": -5.0},
    ),
}


def generate_sample_csv() -> pd.DataFrame:
    """Return a 5-record sample batch CSV matching the expected model feature schema."""
    sample_data = {feature: [0.1, -0.05, 0.02, -9.2, -6.8] for feature in PCA_FEATURES}
    sample_data["V4"] = [0.1, 0.05, -0.1, 6.2, 5.1]
    sample_data["V10"] = [0.0, -0.1, 0.15, -6.5, -4.8]
    sample_data["V12"] = [0.05, 0.1, -0.05, -7.8, -5.9]
    sample_data["V14"] = [0.12, -0.2, 0.05, -10.1, -8.4]
    sample_data["V17"] = [0.0, 0.05, -0.1, -8.5, -6.2]
    sample_data["Amount"] = [24.50, 89.99, 120.00, 1850.00, 940.50]
    return pd.DataFrame(sample_data)


def generate_demo_batch_csv(include_dirty_rows: bool = True) -> pd.DataFrame:
    """Build a multi-tier demo batch spanning LOW, MEDIUM, and HIGH risk plus optional ETL edge cases."""
    rows: List[Dict[str, object]] = [
        _build_preset(18.75, {"V14": 0.3, "V4": -0.2, "V10": 0.1}),
        _build_preset(49.50, {"V14": 0.15, "V4": 0.1, "V12": 0.08}),
        _build_preset(112.40, {"V14": -0.1, "V4": -0.15, "V17": 0.05}),
        _build_preset(245.00, {"V14": 0.05, "V4": 0.25, "V3": 0.12}),
        _build_preset(64.99, {"V14": -0.35, "V10": 0.2, "V12": -0.1}),
        _build_preset(15.20, {"V14": 0.4, "V4": -0.1}),
        _build_preset(
            285.00,
            {"V14": -4.4, "V4": 2.8, "V10": -2.6, "V12": -3.3, "V17": -2.6, "V11": 2.1, "V16": -1.5, "V3": -1.8},
        ),
        _build_preset(
            420.00,
            {"V14": -4.5, "V4": 2.9, "V10": -2.7, "V12": -3.4, "V17": -2.7, "V11": 2.2, "V16": -1.6, "V3": -1.9},
        ),
        _build_preset(
            1850.50,
            {"V14": -9.5, "V4": 6.2, "V10": -6.0, "V12": -7.5, "V17": -8.0, "V11": 5.0, "V16": -4.5, "V3": -5.0},
        ),
        _build_preset(
            940.50,
            {"V14": -8.4, "V4": 5.1, "V10": -4.8, "V12": -5.9, "V17": -6.2, "V11": 4.2, "V16": -3.8, "V3": -4.1},
        ),
        _build_preset(
            2310.00,
            {"V14": -10.4, "V4": 6.5, "V10": -6.8, "V12": -8.1, "V17": -8.8, "V11": 5.4, "V16": -4.9, "V3": -5.3},
        ),
    ]
    df = pd.DataFrame(rows)[FEATURE_COLUMNS].copy()
    if include_dirty_rows:
        # Include 3 realistic ETL rejection cases: missing value, negative amount, exact duplicate
        null_row = df.iloc[[0]].copy().astype(object)
        null_row["V14"] = None
        neg_row = df.iloc[[1]].copy()
        neg_row["Amount"] = -45.00
        dup_row = df.iloc[[2]].copy()
        df = pd.concat([df.astype(object), null_row, neg_row.astype(object), dup_row.astype(object)], ignore_index=True)
    return df
