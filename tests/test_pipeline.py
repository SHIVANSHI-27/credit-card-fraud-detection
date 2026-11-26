"""Tests verifying leakage-free preprocessing and metric computation in pipeline/."""

import numpy as np
import pandas as pd

from pipeline.config import FEATURE_COLUMNS
from pipeline.trainer import build_model_pipeline, build_preprocessor, compute_threshold_curve
from sklearn.ensemble import RandomForestClassifier


def test_preprocessor_preserves_canonical_feature_order() -> None:
    """ColumnTransformer outputs a pandas DataFrame in exact FEATURE_COLUMNS order."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(20, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["Amount"] = np.abs(df["Amount"]) * 100.0

    # Shuffle input column order intentionally
    shuffled = df[list(reversed(FEATURE_COLUMNS))]
    pre = build_preprocessor()
    transformed = pre.fit_transform(shuffled)

    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == FEATURE_COLUMNS


def test_pipeline_scaler_fits_only_on_training_split() -> None:
    """Fitting Pipeline on X_train ignores extreme Amount outliers held out in X_test (zero leakage)."""
    rng = np.random.default_rng(7)
    X_train = pd.DataFrame(rng.normal(size=(30, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    X_train["Amount"] = 50.0 + rng.normal(scale=5.0, size=30)
    y_train = pd.Series([0] * 25 + [1] * 5)

    X_test = pd.DataFrame(rng.normal(size=(10, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    X_test["Amount"] = 1_000_000.0  # Massive test-only outlier that would corrupt leaked scaling

    pipe = build_model_pipeline(RandomForestClassifier(n_estimators=10, random_state=42))
    pipe.fit(X_train, y_train)

    scaler = pipe.named_steps["preprocessor"].named_transformers_["amount_scaler"]
    assert np.isclose(scaler.mean_[0], X_train["Amount"].mean(), atol=1e-9)
    assert np.isclose(scaler.scale_[0], X_train["Amount"].std(ddof=0), atol=1e-9)
    assert scaler.mean_[0] < 100.0


def test_compute_threshold_curve_counts() -> None:
    """Threshold curve calculates exact confusion counts and precision/recall."""
    y_true = pd.Series([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.9])
    curve = compute_threshold_curve(y_true, y_proba, thresholds=[0.5])

    assert len(curve) == 1
    pt = curve[0]
    assert pt["tp"] == 2 and pt["tn"] == 2 and pt["fp"] == 0 and pt["fn"] == 0
    assert pt["precision"] == 1.0 and pt["recall"] == 1.0 and pt["f1_score"] == 1.0
