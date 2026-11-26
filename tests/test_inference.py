"""Tests for artifact loading, validation, single predictions, and batch scoring."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from pipeline.config import FEATURE_COLUMNS
from services.inference_service import (
    ArtifactBundle,
    InferenceError,
    classify_risk,
    load_artifacts_from_paths,
    score_batch_dataframe,
    score_single_transaction,
)
from utils.sample_data import SCENARIO_PRESETS
from utils.validators import validate_single_transaction


def test_production_pipeline_model_and_scaler_load(artifact_bundle: ArtifactBundle) -> None:
    """Persisted Pipeline, model.joblib, and scaler.joblib load cleanly with matching stats."""
    assert artifact_bundle.is_ml_ready
    assert artifact_bundle.pipeline is not None
    assert artifact_bundle.model is not None
    assert artifact_bundle.scaler is not None
    assert artifact_bundle.pipeline_error is None
    assert artifact_bundle.model_error is None
    assert artifact_bundle.scaler_error is None


def test_missing_and_corrupted_artifact_errors(tmp_path: Path) -> None:
    """Missing or corrupted artifacts surface explicit error messages rather than failing silently."""
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not-a-valid-joblib-pickle")

    missing_bundle = load_artifacts_from_paths(
        pipeline_path=tmp_path / "missing_pipe.joblib",
        model_path=corrupt,
        scaler_path=tmp_path / "missing_scaler.joblib",
    )
    assert not missing_bundle.is_ml_ready
    assert "not found" in (missing_bundle.pipeline_error or "")
    assert missing_bundle.model_error is not None
    assert "not found" in (missing_bundle.scaler_error or "")


def test_pipeline_and_legacy_artifacts_produce_identical_probabilities(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
) -> None:
    """Unified Pipeline and legacy model+scaler produce identical probabilities on raw inputs."""
    raw = sample_df[FEATURE_COLUMNS]
    pipe_probs = artifact_bundle.pipeline.predict_proba(raw)[:, 1]

    scaled = artifact_bundle.scaler.transform(raw[["Amount"]])
    assert isinstance(scaled, np.ndarray)
    manual = raw.copy()
    manual["Amount"] = scaled.ravel()
    legacy_probs = artifact_bundle.model.predict_proba(manual)[:, 1]

    assert np.allclose(pipe_probs, legacy_probs, atol=1e-12)


def test_single_transaction_validation_and_scoring(artifact_bundle: ArtifactBundle) -> None:
    """Single validation rejects invalid inputs and scores low, medium, and high-risk presets accurately."""
    normal = SCENARIO_PRESETS["Typical Normal Purchase ($35.00)"]
    borderline = SCENARIO_PRESETS["Borderline Anomaly ($420.00)"]
    high = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]

    ok_norm, errs_norm = validate_single_transaction(normal)
    assert ok_norm and not errs_norm

    ok_bool, errs_bool = validate_single_transaction(dict(normal, Amount=True))  # type: ignore[arg-type]
    assert not ok_bool and any("amount" in e.lower() for e in errs_bool)

    bad_neg = dict(normal, Amount=-10.0)
    ok_neg, errs_neg = validate_single_transaction(bad_neg)
    assert not ok_neg and any("negative" in e.lower() for e in errs_neg)

    bad_nan = dict(normal, V14=math.nan)
    ok_nan, errs_nan = validate_single_transaction(bad_nan)
    assert not ok_nan and any("V14" in e for e in errs_nan)

    res_norm = score_single_transaction(normal, artifact_bundle)
    res_med = score_single_transaction(borderline, artifact_bundle)
    res_high = score_single_transaction(high, artifact_bundle)
    assert res_norm.used_ml_model and not res_norm.used_fallback_scaler
    assert res_norm.assessment.risk_level == "LOW RISK"
    assert res_med.assessment.risk_level == "MEDIUM RISK"
    assert res_med.assessment.decision == "2FA CHALLENGE"
    assert res_high.assessment.risk_level == "HIGH RISK"
    assert res_high.assessment.decision == "BLOCK"
    assert res_high.assessment.probability > 0.50


def test_batch_scoring_and_risk_classification(artifact_bundle: ArtifactBundle, sample_df: pd.DataFrame) -> None:
    """Batch scoring enriches dataframe with risk tiers and raises InferenceError on invalid calls."""
    scored, summary = score_batch_dataframe(sample_df, artifact_bundle)
    assert len(scored) == 5
    assert summary["total_valid"] == 5
    assert summary["flagged_high_risk"] == 2
    assert summary["low_risk"] == 3
    assert summary["used_ml_model"]

    assert classify_risk(0.10).decision == "APPROVE"
    assert classify_risk(0.35).decision == "2FA CHALLENGE"
    assert classify_risk(0.85).decision == "BLOCK"

    with pytest.raises(InferenceError):
        score_batch_dataframe(pd.DataFrame(), artifact_bundle)

    with pytest.raises(InferenceError):
        score_batch_dataframe(sample_df.drop(columns=["V1"]), artifact_bundle)
