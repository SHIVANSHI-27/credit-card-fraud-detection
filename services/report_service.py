"""Report generation helpers for batch ETL outputs, single evaluations, and SQL audit logs."""

import io
import json
from typing import Any, Dict
import pandas as pd


def dataframe_to_csv_text(df: pd.DataFrame) -> str:
    """Serialize a DataFrame cleanly into UTF-8 CSV string without index column."""
    if df is None or df.empty:
        return ""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def generate_scored_batch_report(scored_df: pd.DataFrame, batch_id: str) -> str:
    """Attach Batch_ID column and return scored CSV audit report text."""
    if scored_df is None or scored_df.empty:
        return ""
    export_df = scored_df.copy()
    if "Batch_ID" not in export_df.columns:
        export_df.insert(0, "Batch_ID", batch_id)
    return dataframe_to_csv_text(export_df)


def generate_rejected_records_report(rejected_df: pd.DataFrame) -> str:
    """Export rejected batch records with Source_Row and Rejection_Reason."""
    return dataframe_to_csv_text(rejected_df)


def generate_single_audit_json(
    result: Any,
    payload: Dict[str, float],
    explanation: Any,
    inference_mode: str,
) -> str:
    """Serialize a single transaction prediction and SHAP attribution report as JSON."""
    data = {
        "transaction_id": result.transaction_id,
        "inference_mode": inference_mode,
        "fraud_probability": round(float(result.assessment.probability), 6),
        "fraud_probability_pct": round(float(result.assessment.probability) * 100.0, 2),
        "risk_level": result.assessment.risk_level,
        "decision": result.assessment.decision,
        "scaled_amount": round(float(result.scaled_amount), 6),
        "inputs": {k: round(float(v), 6) for k, v in payload.items()},
        "explanation": {
            "method": explanation.method_name,
            "is_shap": explanation.is_shap,
            "base_value": round(float(explanation.base_value), 6),
            "contribution_sum": round(float(explanation.contribution_sum), 6),
            "top_contributions": [
                {
                    "feature": item.feature,
                    "raw_value": round(float(item.raw_value), 6),
                    "contribution": round(float(item.contribution), 6),
                }
                for item in explanation.top_contributions
            ],
        },
    }
    return json.dumps(data, indent=2)


def build_etl_stage_summary(etl_report: Any) -> pd.DataFrame:
    """Create a structured Extract-Transform-Load stage execution summary table."""
    extract = etl_report.extract
    transform = etl_report.transform
    load = etl_report.load

    rows: list[Dict[str, str]] = [
        {
            "ETL Stage": "1. Extract",
            "Status": "PASSED" if extract.is_valid else "FAILED",
            "Details": (
                f"File '{extract.filename}' ({extract.total_rows:,} rows, {len(extract.columns_found)} cols)"
                if extract.is_valid
                else "; ".join(extract.errors)
            ),
        },
        {
            "ETL Stage": "2. Transform",
            "Status": (
                "PASSED"
                if transform and transform.valid_count > 0 and transform.rejected_count == 0
                else ("PARTIAL" if transform and transform.valid_count > 0 else "FAILED")
            ),
            "Details": (
                f"{transform.valid_count:,} valid rows prepared in canonical order | "
                f"{transform.rejected_count:,} rejected "
                f"(duplicates={transform.duplicate_count}, nulls={transform.missing_value_rows}, "
                f"bad_numeric={transform.invalid_numeric_rows}, bad_amount={transform.invalid_amount_rows}) | "
                f"Preprocessing applied: {transform.preprocessing_applied}"
                if transform
                else "Skipped due to Extract stage failure"
            ),
        },
        {
            "ETL Stage": "3. Load & Score",
            "Status": etl_report.status,
            "Details": (
                f"Scored {load.loaded_predictions:,} rows ({load.flagged_high_risk:,} High Risk, "
                f"${load.capital_at_risk:,.2f} capital at risk) | "
                f"SQLite persistence: {'Committed' if load.persisted_to_db else f'Failed ({load.db_error})'}"
                if load
                else "Skipped"
            ),
        },
    ]
    return pd.DataFrame(rows)
