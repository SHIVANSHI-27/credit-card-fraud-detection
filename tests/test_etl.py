"""Tests for Extract-Transform-Load CSV processing and validation edge cases."""

from pathlib import Path
import pandas as pd

from database.repository import fetch_batch_history, fetch_dashboard_kpis
from pipeline.etl import extract_csv, run_batch_etl
from services.inference_service import ArtifactBundle
from services.report_service import dataframe_to_csv_text


def test_valid_csv_etl_completed(artifact_bundle: ArtifactBundle, sample_df: pd.DataFrame, temp_db: Path) -> None:
    """Valid CSV runs through Extract, Transform, and Load cleanly and persists to SQLite."""
    csv_bytes = dataframe_to_csv_text(sample_df).encode("utf-8")
    report = run_batch_etl(csv_bytes, "valid_batch.csv", artifact_bundle, db_path=temp_db)

    assert report.status == "COMPLETED"
    assert report.extract.is_valid
    assert report.transform is not None
    assert report.transform.valid_count == 5
    assert report.transform.rejected_count == 0
    assert "Deterministically derived" in report.transform.id_generation_method
    assert report.load is not None
    assert report.load.persisted_to_db
    assert len(report.load.scored_df) == 5
    assert report.load.scored_report_csv

    kpis = fetch_dashboard_kpis(temp_db)
    assert kpis["total_predictions"] == 5
    assert kpis["batch_count"] == 1


def test_empty_and_corrupted_csv_files(artifact_bundle: ArtifactBundle, sample_df: pd.DataFrame, temp_db: Path) -> None:
    """Empty files, header-only files, wrong extensions, and binary payloads fail gracefully."""
    header_only = ",".join(sample_df.columns).encode("utf-8")
    cases = [
        (b"", "empty.csv", "empty"),
        (header_only, "headers_only.csv", "zero transaction rows"),
        (b"col1,col2\n1,2\n", "not_csv.txt", "Unsupported file format"),
        (b"\x00\xff\xfe\x01binary", "corrupt.csv", "binary or corrupted"),
    ]
    for raw_bytes, filename, expected_substr in cases:
        report = run_batch_etl(raw_bytes, filename, artifact_bundle, db_path=temp_db)
        assert report.status == "FAILED"
        assert not report.extract.is_valid
        assert any(expected_substr in err for err in report.extract.errors)
        assert report.load is not None and report.load.persisted_to_db

    batches = fetch_batch_history(db_path=temp_db)
    assert len(batches) == len(cases)
    assert all(status == "FAILED" for status in batches["Status"])


def test_missing_required_columns_rejected(artifact_bundle: ArtifactBundle, sample_df: pd.DataFrame, temp_db: Path) -> None:
    """CSV missing required model features fails Extract with explicit column list."""
    bad_df = sample_df.drop(columns=["V14", "Amount"])
    report = run_batch_etl(
        bad_df.to_csv(index=False).encode("utf-8"),
        "missing_cols.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.status == "FAILED"
    assert "V14" in report.extract.missing_columns
    assert "Amount" in report.extract.missing_columns


def test_unexpected_columns_detected_without_breaking_scoring(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Unexpected columns are surfaced in Extract metadata while valid rows still score."""
    df_extra = sample_df.copy()
    df_extra["Merchant_Note"] = ["coffee", "groceries", "hotel", "wire", "electronics"]
    report = run_batch_etl(
        df_extra.to_csv(index=False).encode("utf-8"),
        "extra_col.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.status == "COMPLETED"
    assert report.extract.unexpected_columns == ["Merchant_Note"]
    assert report.load is not None and len(report.load.scored_df) == 5


def test_dirty_rows_duplicates_missing_invalid_numeric_isolated(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Missing values, non-numeric cells, negative Amounts, duplicates, and bad IDs are rejected separately."""
    dirty = sample_df.copy()
    dirty["Transaction_ID"] = ["ID-1", "ID-2", "ID-3", "ID-4", "ID-5"]
    dirty["V14"] = dirty["V14"].astype(object)
    dirty["V10"] = dirty["V10"].astype(object)

    dirty.loc[0, "V14"] = None                # Missing value
    dirty.loc[1, "V10"] = "invalid_num"       # Non-numeric value
    dirty.loc[2, "Amount"] = -12.50           # Invalid negative amount
    # Row 3 & Row 4 remain valid; append a duplicate feature row + duplicate ID
    dup_row = dirty.iloc[[3]].copy()
    dup_row["Transaction_ID"] = "ID-DUP"
    dirty = pd.concat([dirty, dup_row], ignore_index=True)

    report = run_batch_etl(
        dirty.to_csv(index=False).encode("utf-8"),
        "dirty.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.status == "PARTIAL"
    assert report.transform is not None
    assert report.transform.valid_count == 2
    assert report.transform.rejected_count == 4
    assert report.transform.missing_value_rows == 1
    assert report.transform.invalid_numeric_rows == 1
    assert report.transform.invalid_amount_rows == 1
    assert report.transform.duplicate_count == 1
    assert report.load is not None and report.load.rejected_report_csv
    assert "Rejection_Reason" in report.transform.rejected_df.columns


def test_all_rows_invalid_marks_batch_failed(artifact_bundle: ArtifactBundle, sample_df: pd.DataFrame, temp_db: Path) -> None:
    """When every row fails row-level checks, batch logs FAILED status and provides rejected CSV."""
    all_bad = sample_df.iloc[:2].copy()
    all_bad["Amount"] = [-1.0, -50.0]

    report = run_batch_etl(
        all_bad.to_csv(index=False).encode("utf-8"),
        "all_bad.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.status == "FAILED"
    assert report.transform is not None and report.transform.valid_count == 0
    assert report.load is not None and report.load.rejected_report_csv


def test_duplicate_detection_ignores_prior_rejected_rows_and_compares_floats(
    artifact_bundle: ArtifactBundle,
    sample_df: pd.DataFrame,
    temp_db: Path,
) -> None:
    """Valid rows are not rejected as duplicates of earlier invalid rows, while numeric equivalents deduplicate."""
    df = sample_df.iloc[[0, 0, 1]].copy().reset_index(drop=True)
    df["Transaction_ID"] = ["", "VALID-1", "VALID-2"]
    df["Amount"] = df["Amount"].astype(object)
    df.loc[1, "Amount"] = "24.500"  # Numerically identical to row 0, which failed blank ID

    report = run_batch_etl(
        df.to_csv(index=False).encode("utf-8"),
        "dup_after_invalid.csv",
        artifact_bundle,
        db_path=temp_db,
    )
    assert report.status == "PARTIAL"
    assert report.transform is not None
    assert report.transform.valid_count == 2
    assert report.transform.rejected_count == 1
    assert report.transform.duplicate_count == 0
