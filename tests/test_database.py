"""Tests for SQLite schema, CRUD, deduplication, SQL analytics, and error handling."""

from pathlib import Path
import pandas as pd
import pytest

from database import DatabaseError, initialize_database
from database.repository import (
    clear_audit_history,
    fetch_amount_analytics_by_risk,
    fetch_batch_analytics_summary,
    fetch_batch_history,
    fetch_dashboard_kpis,
    fetch_high_risk_transactions,
    fetch_prediction_history,
    fetch_prediction_timeline,
    fetch_risk_breakdown,
    fetch_source_breakdown,
    record_batch_run_db,
    record_single_prediction_db,
)
from services.inference_service import ArtifactBundle, score_batch_dataframe, score_single_transaction
from utils.sample_data import SCENARIO_PRESETS


def test_single_insert_and_transaction_deduplication(artifact_bundle: ArtifactBundle, temp_db: Path) -> None:
    """Repeated single evaluations log prediction events while deduplicating transactions table."""
    features = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
    res = score_single_transaction(features, artifact_bundle)

    for _ in range(2):
        record_single_prediction_db(
            transaction_id=res.transaction_id,
            features=features,
            fraud_probability=res.assessment.probability,
            risk_level=res.assessment.risk_level,
            decision=res.assessment.decision,
            inference_mode=artifact_bundle.model_label,
            db_path=temp_db,
        )

    kpis = fetch_dashboard_kpis(temp_db)
    assert kpis["total_predictions"] == 2
    assert kpis["unique_transactions"] == 1
    assert kpis["high_risk_count"] == 2


def test_batch_insert_idempotency_and_sql_analytics(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Batch records persist atomically, prevent duplicate batch_id entries, and support SQL analytics."""
    scored_df, summary = score_batch_dataframe(sample_df, artifact_bundle)

    for _ in range(2):
        record_batch_run_db(
            batch_id="BATCH-UNIT-001",
            filename="sample_transactions.csv",
            file_sha256="sha_unit_001",
            total_records=5,
            valid_records=5,
            rejected_records=0,
            flagged_records=summary["flagged_high_risk"],
            total_volume=summary["total_volume"],
            capital_at_risk=summary["capital_at_risk"],
            scored_df=scored_df,
            inference_mode=artifact_bundle.model_label,
            db_path=temp_db,
        )

    kpis = fetch_dashboard_kpis(temp_db)
    assert kpis["total_predictions"] == 5
    assert kpis["batch_count"] == 1
    assert kpis["high_risk_count"] == 2
    assert kpis["low_risk_count"] == 3

    risk_df = fetch_risk_breakdown(temp_db)
    assert set(risk_df["Risk_Level"]) == {"HIGH RISK", "LOW RISK"}

    amt_df = fetch_amount_analytics_by_risk(temp_db)
    assert len(amt_df) == 2
    assert amt_df["Share (%)"].sum() == pytest.approx(100.0, abs=0.1)

    batch_summary = fetch_batch_analytics_summary(db_path=temp_db)
    assert len(batch_summary) == 1
    assert batch_summary.iloc[0]["Fraud_Rate (%)"] == 40.0

    high_df = fetch_high_risk_transactions(db_path=temp_db)
    assert len(high_df) == 2


def test_parameterized_filtering_and_sql_injection_safety(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Search and risk filters work safely via SQL parameters without injection vulnerability."""
    scored_df, summary = score_batch_dataframe(sample_df, artifact_bundle)
    record_batch_run_db(
        batch_id="BATCH-SQLI-TEST",
        filename="sqli_test.csv",
        file_sha256="sha_sqli",
        total_records=5,
        valid_records=5,
        rejected_records=0,
        flagged_records=summary["flagged_high_risk"],
        total_volume=summary["total_volume"],
        capital_at_risk=summary["capital_at_risk"],
        scored_df=scored_df,
        inference_mode=artifact_bundle.model_label,
        db_path=temp_db,
    )

    filtered = fetch_prediction_history(
        search="BTX-",
        risk_levels=["HIGH RISK"],
        sources=["Batch"],
        db_path=temp_db,
    )
    assert len(filtered) == 2

    sqli_df = fetch_prediction_history(search="'; DROP TABLE transactions; --", db_path=temp_db)
    assert sqli_df.empty
    assert fetch_dashboard_kpis(temp_db)["total_predictions"] == 5
    assert len(fetch_batch_history(search="sqli_test", db_path=temp_db)) == 1


def test_database_error_raised_for_invalid_path(tmp_path: Path) -> None:
    """Attempting to open a directory path as SQLite DB raises DatabaseError cleanly."""
    with pytest.raises(DatabaseError):
        initialize_database(tmp_path)


def test_severity_ordering_timeline_source_breakdown_and_clear(
    artifact_bundle: ArtifactBundle,
    temp_db: Path,
) -> None:
    """High-risk rows sort ahead of medium-risk rows, and timeline/source/clear helpers work."""
    med = SCENARIO_PRESETS["Borderline Anomaly ($420.00)"]
    high = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
    res_med = score_single_transaction(med, artifact_bundle)
    res_high = score_single_transaction(high, artifact_bundle)

    # Insert high first, then medium so recency alone would put medium first
    record_single_prediction_db(
        transaction_id=res_high.transaction_id,
        features=high,
        fraud_probability=res_high.assessment.probability,
        risk_level=res_high.assessment.risk_level,
        decision=res_high.assessment.decision,
        inference_mode=artifact_bundle.model_label,
        db_path=temp_db,
    )
    record_single_prediction_db(
        transaction_id=res_med.transaction_id,
        features=med,
        fraud_probability=res_med.assessment.probability,
        risk_level=res_med.assessment.risk_level,
        decision=res_med.assessment.decision,
        inference_mode=artifact_bundle.model_label,
        db_path=temp_db,
    )

    high_df = fetch_high_risk_transactions(db_path=temp_db)
    assert list(high_df["Risk_Level"]) == ["HIGH RISK", "MEDIUM RISK"]
    assert len(fetch_source_breakdown(db_path=temp_db)) == 2
    assert len(fetch_prediction_timeline(db_path=temp_db)) == 2

    clear_audit_history(db_path=temp_db)
    assert fetch_dashboard_kpis(db_path=temp_db)["total_predictions"] == 0
