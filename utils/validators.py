"""Input and batch CSV schema validation helpers."""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from pipeline.config import FEATURE_COLUMNS, OPTIONAL_CSV_COLUMNS


@dataclass
class BatchValidationResult:
    """Structured outcome of validating an uploaded transaction dataframe."""

    valid_df: pd.DataFrame
    rejected_df: pd.DataFrame
    total_rows: int
    duplicate_count: int
    missing_value_rows: int = 0
    invalid_numeric_rows: int = 0
    invalid_amount_rows: int = 0
    invalid_id_rows: int = 0
    missing_columns: List[str] = field(default_factory=list)
    unexpected_columns: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        """Return True when file schema is valid and at least one valid row exists."""
        return not self.errors and not self.missing_columns and len(self.valid_df) > 0


def _is_valid_finite_number(val: Any) -> bool:
    """Return True when val is a real numeric scalar (excluding bool) and finite."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_single_transaction(features: Dict[str, float]) -> Tuple[bool, List[str]]:
    """Validate single-transaction inputs before running model inference."""
    errors: List[str] = []

    amount = features.get("Amount")
    if not _is_valid_finite_number(amount):
        errors.append("Transaction Amount must be a valid finite number.")
    elif float(amount) < 0:
        errors.append("Transaction Amount cannot be negative.")

    for col in FEATURE_COLUMNS:
        if col == "Amount":
            continue
        val = features.get(col)
        if not _is_valid_finite_number(val):
            errors.append(f"Feature {col} must be a valid finite number.")

    return len(errors) == 0, errors


def validate_batch_dataframe(raw_df: pd.DataFrame) -> BatchValidationResult:
    """Validate uploaded CSV structure, required columns, nulls, numeric types, Amount bounds, and duplicates."""
    if raw_df is None or raw_df.empty:
        return BatchValidationResult(
            valid_df=pd.DataFrame(),
            rejected_df=pd.DataFrame(),
            total_rows=0,
            duplicate_count=0,
            errors=["The uploaded CSV file contains no data rows."],
        )

    missing_cols = [col for col in FEATURE_COLUMNS if col not in raw_df.columns]
    allowed_cols = set(FEATURE_COLUMNS) | set(OPTIONAL_CSV_COLUMNS)
    unexpected_cols = [col for col in raw_df.columns if col not in allowed_cols]

    if missing_cols:
        return BatchValidationResult(
            valid_df=pd.DataFrame(),
            rejected_df=pd.DataFrame(),
            total_rows=len(raw_df),
            duplicate_count=0,
            missing_columns=missing_cols,
            unexpected_columns=unexpected_cols,
            errors=["Missing required columns: " + ", ".join(missing_cols)],
        )

    working = raw_df.copy()
    working["Source_Row"] = np.arange(1, len(working) + 1)

    rejection_reasons: Dict[Any, List[str]] = {idx: [] for idx in working.index}
    numeric_df = pd.DataFrame(index=working.index)

    has_missing_row: Dict[Any, bool] = {idx: False for idx in working.index}
    has_invalid_num_row: Dict[Any, bool] = {idx: False for idx in working.index}
    has_invalid_amt_row: Dict[Any, bool] = {idx: False for idx in working.index}
    has_invalid_id_row: Dict[Any, bool] = {idx: False for idx in working.index}

    for col in FEATURE_COLUMNS:
        raw_series = working[col]
        blank_mask = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
        converted = pd.to_numeric(raw_series, errors="coerce")
        numeric_df[col] = converted
        non_finite_mask = (~blank_mask) & (
            converted.isna() | ~converted.map(lambda x: math.isfinite(float(x)) if pd.notna(x) else False)
        )

        for idx in working.index[blank_mask]:
            has_missing_row[idx] = True
            rejection_reasons[idx].append(f"Missing value in {col}")

        for idx in working.index[non_finite_mask]:
            has_invalid_num_row[idx] = True
            rejection_reasons[idx].append(f"Non-numeric or infinite value in {col}")

    neg_amount_mask = numeric_df["Amount"].notna() & (numeric_df["Amount"] < 0)
    for idx in working.index[neg_amount_mask]:
        has_invalid_amt_row[idx] = True
        rejection_reasons[idx].append("Invalid negative Amount (< 0)")

    # Validate optional Transaction_ID if provided in source CSV
    if "Transaction_ID" in working.columns:
        tx_ids = working["Transaction_ID"].astype(str).str.strip()
        blank_id_mask = working["Transaction_ID"].isna() | (tx_ids == "") | (tx_ids.str.lower() == "nan")
        for idx in working.index[blank_id_mask]:
            has_invalid_id_row[idx] = True
            rejection_reasons[idx].append("Blank Transaction_ID")

        valid_id_candidates = ~blank_id_mask
        dup_id_mask = valid_id_candidates & tx_ids.duplicated(keep="first")
        for idx in working.index[dup_id_mask]:
            has_invalid_id_row[idx] = True
            rejection_reasons[idx].append("Duplicate Transaction_ID in batch")

    # Detect exact duplicate feature rows strictly across otherwise valid rows using coerced floats
    prior_valid_mask = pd.Series(
        [len(rejection_reasons[idx]) == 0 for idx in working.index],
        index=working.index,
    )
    candidate_numeric = numeric_df.loc[prior_valid_mask, FEATURE_COLUMNS].astype(float)
    dup_feature_mask = candidate_numeric.duplicated(keep="first")
    duplicate_count = int(dup_feature_mask.sum())
    for idx in candidate_numeric.index[dup_feature_mask]:
        rejection_reasons[idx].append("Duplicate transaction feature row")

    is_rejected = pd.Series(
        [len(rejection_reasons[idx]) > 0 for idx in working.index],
        index=working.index,
    )

    valid_df = working.loc[~is_rejected].copy()
    for col in FEATURE_COLUMNS:
        valid_df[col] = numeric_df.loc[~is_rejected, col].astype(float)

    if "Transaction_ID" in valid_df.columns:
        valid_df["Transaction_ID"] = valid_df["Transaction_ID"].astype(str).str.strip()

    # Preserve optional finite numeric Time if valid, else set NaN
    if "Time" in valid_df.columns:
        coerced_time = pd.to_numeric(valid_df["Time"], errors="coerce")
        valid_df["Time"] = coerced_time.where(np.isfinite(coerced_time), np.nan)

    valid_df = valid_df.drop(columns=["Source_Row"]).reset_index(drop=True)

    rejected_df = working.loc[is_rejected].copy()
    if not rejected_df.empty:
        rejected_df["Rejection_Reason"] = [
            "; ".join(rejection_reasons[idx]) for idx in rejected_df.index
        ]
    rejected_df = rejected_df.reset_index(drop=True)

    return BatchValidationResult(
        valid_df=valid_df,
        rejected_df=rejected_df,
        total_rows=len(raw_df),
        duplicate_count=duplicate_count,
        missing_value_rows=sum(1 for v in has_missing_row.values() if v),
        invalid_numeric_rows=sum(1 for v in has_invalid_num_row.values() if v),
        invalid_amount_rows=sum(1 for v in has_invalid_amt_row.values() if v),
        invalid_id_rows=sum(1 for v in has_invalid_id_row.values() if v),
        missing_columns=[],
        unexpected_columns=unexpected_cols,
        errors=[],
    )
