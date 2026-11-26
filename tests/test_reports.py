"""Tests for CSV report generation and ETL stage summary formatting."""

import io
import json
from pathlib import Path
import pandas as pd

from pipeline.etl import run_batch_etl
from services.explainability_service import explain_single_prediction
from services.inference_service import ArtifactBundle, score_single_transaction
from services.report_service import (
    build_etl_stage_summary,
    dataframe_to_csv_text,
    generate_rejected_records_report,
    generate_scored_batch_report,
    generate_single_audit_json,
)
from utils.sample_data import SCENARIO_PRESETS


def test_report_generation_scored_and_rejected_csvs(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Scored and rejected CSV exports parse cleanly and include Batch_ID and Rejection_Reason."""
    dirty = sample_df.copy()
    dirty.loc[0, "Amount"] = -99.0

    report = run_batch_etl(
        dirty.to_csv(index=False).encode("utf-8"),
        "report_test.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.load is not None

    scored_csv = generate_scored_batch_report(report.load.scored_df, report.batch_id)
    parsed_scored = pd.read_csv(io.StringIO(scored_csv))
    assert len(parsed_scored) == 4
    assert "Batch_ID" in parsed_scored.columns
    assert (parsed_scored["Batch_ID"] == report.batch_id).all()

    assert report.transform is not None
    rejected_csv = generate_rejected_records_report(report.transform.rejected_df)
    parsed_rejected = pd.read_csv(io.StringIO(rejected_csv))
    assert len(parsed_rejected) == 1
    assert "Rejection_Reason" in parsed_rejected.columns

    stage_table = build_etl_stage_summary(report)
    assert list(stage_table["ETL Stage"]) == ["1. Extract", "2. Transform", "3. Load & Score"]
    assert stage_table.iloc[2]["Status"] == "PARTIAL"


def test_empty_dataframe_to_csv_returns_empty_string() -> None:
    """Empty DataFrames return empty CSV strings safely."""
    assert dataframe_to_csv_text(pd.DataFrame()) == ""
    assert generate_scored_batch_report(pd.DataFrame(), "BATCH-EMPTY") == ""


def test_single_audit_json_export(artifact_bundle: ArtifactBundle) -> None:
    """Single transaction audit JSON contains prediction, inputs, and SHAP attributions."""
    payload = SCENARIO_PRESETS["Borderline Anomaly ($420.00)"]
    result = score_single_transaction(payload, artifact_bundle)
    explanation = explain_single_prediction(payload, artifact_bundle, top_k=5)
    raw_json = generate_single_audit_json(result, payload, explanation, artifact_bundle.model_label)
    parsed = json.loads(raw_json)
    assert parsed["transaction_id"] == result.transaction_id
    assert parsed["risk_level"] == "MEDIUM RISK"
    assert len(parsed["explanation"]["top_contributions"]) == 5
