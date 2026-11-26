"""Structured Extract, Transform, and Load (ETL) pipeline for batch CSV processing."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import numpy as np
import pandas as pd

from database import DatabaseError, initialize_database
from database.repository import record_batch_run_db
from pipeline.config import FEATURE_COLUMNS, OPTIONAL_CSV_COLUMNS
from services.inference_service import (
    ArtifactBundle,
    scale_amount_series,
    score_batch_dataframe,
)
from services.report_service import (
    generate_rejected_records_report,
    generate_scored_batch_report,
)
from utils.validators import BatchValidationResult, validate_batch_dataframe


@dataclass
class ExtractResult:
    """Output of the CSV Extract phase."""

    filename: str
    file_sha256: str
    raw_df: pd.DataFrame
    total_rows: int
    columns_found: List[str] = field(default_factory=list)
    missing_columns: List[str] = field(default_factory=list)
    unexpected_columns: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when CSV parsed cleanly and includes all required columns."""
        return not self.errors and not self.missing_columns and self.total_rows > 0


@dataclass
class TransformResult:
    """Output of the Transform & Data-Quality phase."""

    valid_raw_df: pd.DataFrame
    preprocessed_df: pd.DataFrame
    rejected_df: pd.DataFrame
    valid_count: int
    rejected_count: int
    duplicate_count: int
    missing_value_rows: int
    invalid_numeric_rows: int
    invalid_amount_rows: int
    invalid_id_rows: int
    id_generation_method: str
    preprocessing_applied: str


@dataclass
class LoadResult:
    """Output of the Load, Scoring, and Audit Logging phase."""

    scored_df: pd.DataFrame
    loaded_predictions: int
    flagged_high_risk: int
    medium_risk: int
    low_risk: int
    fraud_rate_pct: float
    total_volume: float
    capital_at_risk: float
    inference_mode: str
    persisted_to_db: bool
    db_error: Optional[str] = None
    scored_report_csv: str = ""
    rejected_report_csv: str = ""


@dataclass
class ETLReport:
    """End-to-end batch ETL execution summary across Extract, Transform, and Load."""

    batch_id: str
    status: str
    extract: ExtractResult
    transform: Optional[TransformResult] = None
    load: Optional[LoadResult] = None


def extract_csv(file_bytes: bytes, filename: str) -> ExtractResult:
    """Extract CSV bytes safely, checking format, emptiness, corruption, and schema headers."""
    file_sha256 = hashlib.sha256(file_bytes or b"").hexdigest()

    if not filename.lower().endswith(".csv"):
        return ExtractResult(
            filename=filename,
            file_sha256=file_sha256,
            raw_df=pd.DataFrame(),
            total_rows=0,
            errors=[f"Unsupported file format for '{filename}'. Expected a .csv file."],
        )

    if not file_bytes or not file_bytes.strip():
        return ExtractResult(
            filename=filename,
            file_sha256=file_sha256,
            raw_df=pd.DataFrame(),
            total_rows=0,
            errors=[f"File '{filename}' is empty."],
        )

    if b"\x00" in file_bytes:
        return ExtractResult(
            filename=filename,
            file_sha256=file_sha256,
            raw_df=pd.DataFrame(),
            total_rows=0,
            errors=[f"File '{filename}' appears to be binary or corrupted (contains NUL bytes)."],
        )

    raw_df: Optional[pd.DataFrame] = None
    parse_error: Optional[str] = None
    for encoding in ("utf-8", "latin-1"):
        try:
            raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return ExtractResult(
                filename=filename,
                file_sha256=file_sha256,
                raw_df=pd.DataFrame(),
                total_rows=0,
                errors=[f"File '{filename}' contains no readable CSV columns or rows."],
            )
        except Exception as exc:
            parse_error = f"Corrupted or malformed CSV '{filename}': {type(exc).__name__}: {exc}"
            break

    if parse_error:
        return ExtractResult(
            filename=filename,
            file_sha256=file_sha256,
            raw_df=pd.DataFrame(),
            total_rows=0,
            errors=[parse_error],
        )

    if raw_df is None:
        return ExtractResult(
            filename=filename,
            file_sha256=file_sha256,
            raw_df=pd.DataFrame(),
            total_rows=0,
            errors=[f"Could not decode CSV file '{filename}' as UTF-8 or Latin-1."],
        )

    columns_found = [str(c) for c in raw_df.columns]
    missing_cols = [col for col in FEATURE_COLUMNS if col not in raw_df.columns]
    allowed_cols = set(FEATURE_COLUMNS) | set(OPTIONAL_CSV_COLUMNS)
    unexpected_cols = [col for col in columns_found if col not in allowed_cols]

    errors: List[str] = []
    if raw_df.empty:
        errors.append(f"CSV '{filename}' has valid headers but zero transaction rows.")
    if missing_cols:
        errors.append("Missing required columns: " + ", ".join(missing_cols))

    return ExtractResult(
        filename=filename,
        file_sha256=file_sha256,
        raw_df=raw_df,
        total_rows=len(raw_df),
        columns_found=columns_found,
        missing_columns=missing_cols,
        unexpected_columns=unexpected_cols,
        errors=errors,
    )


def transform_transactions(
    extract_res: ExtractResult,
    bundle: ArtifactBundle,
) -> TransformResult:
    """Clean, validate, deduplicate, order features, and apply the saved preprocessing pipeline."""
    validation: BatchValidationResult = validate_batch_dataframe(extract_res.raw_df)
    valid_raw_df = validation.valid_df.copy()

    id_method = (
        "Preserved from CSV 'Transaction_ID' column"
        if "Transaction_ID" in extract_res.columns_found
        else "Deterministically derived as BTX-<SHA256(V1..V28, Amount)[:10]>"
    )

    preprocessed_df = pd.DataFrame(columns=FEATURE_COLUMNS)
    preprocessing_desc = "Skipped (no valid rows)"

    if not valid_raw_df.empty:
        ordered_raw = valid_raw_df[FEATURE_COLUMNS].copy()
        if bundle.pipeline is not None and "preprocessor" in getattr(bundle.pipeline, "named_steps", {}):
            transformed = bundle.pipeline.named_steps["preprocessor"].transform(ordered_raw)
            preprocessed_df = pd.DataFrame(transformed, columns=FEATURE_COLUMNS, index=ordered_raw.index)
            preprocessing_desc = "Saved Pipeline ColumnTransformer (training-fitted StandardScaler on Amount)"
        else:
            scaled_amt, used_fallback, _ = scale_amount_series(ordered_raw["Amount"], bundle)
            preprocessed_df = ordered_raw.copy()
            preprocessed_df["Amount"] = scaled_amt
            preprocessing_desc = (
                "Fallback Amount scaling"
                if used_fallback
                else "Saved StandardScaler on Amount"
            )

        # Final sanity assertion: preprocessed matrix must be finite floats
        if not np.all(np.isfinite(preprocessed_df.to_numpy(dtype=float))):
            raise ValueError("Preprocessed feature matrix contains non-finite values after transform.")

    return TransformResult(
        valid_raw_df=valid_raw_df,
        preprocessed_df=preprocessed_df,
        rejected_df=validation.rejected_df,
        valid_count=len(valid_raw_df),
        rejected_count=len(validation.rejected_df),
        duplicate_count=validation.duplicate_count,
        missing_value_rows=validation.missing_value_rows,
        invalid_numeric_rows=validation.invalid_numeric_rows,
        invalid_amount_rows=validation.invalid_amount_rows,
        invalid_id_rows=validation.invalid_id_rows,
        id_generation_method=id_method,
        preprocessing_applied=preprocessing_desc,
    )


def _persist_etl_batch(
    batch_id: str,
    filename: str,
    file_sha256: str,
    total_records: int,
    valid_records: int,
    rejected_records: int,
    flagged_records: int,
    total_volume: float,
    capital_at_risk: float,
    scored_df: pd.DataFrame,
    inference_mode: str,
    processing_status: str,
    db_path: Optional[Path] = None,
) -> tuple[bool, Optional[str]]:
    """Persist batch ETL metadata and records to SQLite, surfacing any DB errors cleanly."""
    try:
        initialize_database(db_path)
        record_batch_run_db(
            batch_id=batch_id,
            filename=filename,
            file_sha256=file_sha256,
            total_records=total_records,
            valid_records=valid_records,
            rejected_records=rejected_records,
            flagged_records=flagged_records,
            total_volume=total_volume,
            capital_at_risk=capital_at_risk,
            scored_df=scored_df,
            inference_mode=inference_mode,
            processing_status=processing_status,
            db_path=db_path,
        )
        return True, None
    except DatabaseError as exc:
        return False, str(exc)


def run_batch_etl(
    file_bytes: bytes,
    filename: str,
    bundle: ArtifactBundle,
    db_path: Optional[Path] = None,
) -> ETLReport:
    """Execute full Extract -> Transform -> Load workflow with audit persistence and CSV exports."""
    extract_res = extract_csv(file_bytes, filename)
    batch_id = (
        f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-"
        f"{uuid.uuid4().hex[:6].upper()}"
    )

    if not extract_res.is_valid:
        persisted, db_err = _persist_etl_batch(
            batch_id=batch_id,
            filename=filename,
            file_sha256=extract_res.file_sha256,
            total_records=extract_res.total_rows,
            valid_records=0,
            rejected_records=extract_res.total_rows,
            flagged_records=0,
            total_volume=0.0,
            capital_at_risk=0.0,
            scored_df=pd.DataFrame(),
            inference_mode=bundle.model_label,
            processing_status="FAILED",
            db_path=db_path,
        )
        return ETLReport(
            batch_id=batch_id,
            status="FAILED",
            extract=extract_res,
            transform=None,
            load=LoadResult(
                scored_df=pd.DataFrame(),
                loaded_predictions=0,
                flagged_high_risk=0,
                medium_risk=0,
                low_risk=0,
                fraud_rate_pct=0.0,
                total_volume=0.0,
                capital_at_risk=0.0,
                inference_mode=bundle.model_label,
                persisted_to_db=persisted,
                db_error=db_err,
            ),
        )

    transform_res = transform_transactions(extract_res, bundle)
    rejected_csv = generate_rejected_records_report(transform_res.rejected_df)

    if transform_res.valid_count == 0:
        persisted, db_err = _persist_etl_batch(
            batch_id=batch_id,
            filename=filename,
            file_sha256=extract_res.file_sha256,
            total_records=extract_res.total_rows,
            valid_records=0,
            rejected_records=transform_res.rejected_count,
            flagged_records=0,
            total_volume=0.0,
            capital_at_risk=0.0,
            scored_df=pd.DataFrame(),
            inference_mode=bundle.model_label,
            processing_status="FAILED",
            db_path=db_path,
        )
        return ETLReport(
            batch_id=batch_id,
            status="FAILED",
            extract=extract_res,
            transform=transform_res,
            load=LoadResult(
                scored_df=pd.DataFrame(),
                loaded_predictions=0,
                flagged_high_risk=0,
                medium_risk=0,
                low_risk=0,
                fraud_rate_pct=0.0,
                total_volume=0.0,
                capital_at_risk=0.0,
                inference_mode=bundle.model_label,
                persisted_to_db=persisted,
                db_error=db_err,
                rejected_report_csv=rejected_csv,
            ),
        )

    scored_df, summary = score_batch_dataframe(transform_res.valid_raw_df, bundle)
    mode_label = bundle.model_label if summary["used_ml_model"] else "Heuristic Fallback"
    status = "COMPLETED" if transform_res.rejected_count == 0 else "PARTIAL"

    persisted, db_err = _persist_etl_batch(
        batch_id=batch_id,
        filename=filename,
        file_sha256=extract_res.file_sha256,
        total_records=extract_res.total_rows,
        valid_records=summary["total_valid"],
        rejected_records=transform_res.rejected_count,
        flagged_records=summary["flagged_high_risk"],
        total_volume=summary["total_volume"],
        capital_at_risk=summary["capital_at_risk"],
        scored_df=scored_df,
        inference_mode=mode_label,
        processing_status=status,
        db_path=db_path,
    )
    scored_csv = generate_scored_batch_report(scored_df, batch_id=batch_id)

    return ETLReport(
        batch_id=batch_id,
        status=status,
        extract=extract_res,
        transform=transform_res,
        load=LoadResult(
            scored_df=scored_df,
            loaded_predictions=summary["total_valid"],
            flagged_high_risk=summary["flagged_high_risk"],
            medium_risk=summary["medium_risk"],
            low_risk=summary["low_risk"],
            fraud_rate_pct=summary["fraud_rate_pct"],
            total_volume=summary["total_volume"],
            capital_at_risk=summary["capital_at_risk"],
            inference_mode=mode_label,
            persisted_to_db=persisted,
            db_error=db_err,
            scored_report_csv=scored_csv,
            rejected_report_csv=rejected_csv,
        ),
    )
