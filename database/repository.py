"""Parameterized SQL repository for transactions, predictions, batches, and analytics."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import pandas as pd

from database.connection import get_connection
from pipeline.config import FEATURE_COLUMNS, PCA_FEATURES

_PCA_LOWER_COLS = [feat.lower() for feat in PCA_FEATURES]
_TX_COLUMNS = [
    "transaction_id",
    "source",
    "batch_id",
    *_PCA_LOWER_COLS,
    "amount",
    "source_time",
    "feature_hash",
    "ingested_at",
]
_TX_PLACEHOLDERS = ", ".join(["?"] * len(_TX_COLUMNS))
_INSERT_TX_SQL = f"""
    INSERT INTO transactions ({", ".join(_TX_COLUMNS)})
    VALUES ({_TX_PLACEHOLDERS})
    ON CONFLICT(transaction_id) DO NOTHING;
"""

_INSERT_PRED_SQL = """
    INSERT INTO prediction_results (
        transaction_id,
        batch_id,
        fraud_probability,
        predicted_class,
        risk_level,
        decision,
        inference_mode,
        prediction_timestamp
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(transaction_id, batch_id) WHERE batch_id IS NOT NULL DO NOTHING;
"""

_INSERT_BATCH_SQL = """
    INSERT INTO batch_audit_logs (
        batch_id,
        filename,
        file_sha256,
        total_records,
        valid_records,
        rejected_records,
        flagged_records,
        total_volume,
        capital_at_risk,
        processing_timestamp,
        processing_status
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(batch_id) DO NOTHING;
"""


def _utc_now_str() -> str:
    """Return standardized UTC timestamp string for SQL storage."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def compute_feature_hash(features: Dict[str, Any]) -> str:
    """Compute a stable SHA-256 fingerprint over V1..V28 and Amount."""
    canonical = "|".join(f"{col}:{float(features[col]):.6f}" for col in FEATURE_COLUMNS)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_tx_tuple(
    transaction_id: str,
    source: str,
    batch_id: Optional[str],
    features: Dict[str, Any],
    ingested_at: str,
) -> Tuple[Any, ...]:
    """Construct an ordered parameter tuple matching _INSERT_TX_SQL."""
    raw_time = features.get("Time")
    source_time = float(raw_time) if raw_time is not None and pd.notna(raw_time) else None
    return (
        str(transaction_id),
        source,
        batch_id,
        *[float(features[feat]) for feat in PCA_FEATURES],
        float(features["Amount"]),
        source_time,
        compute_feature_hash(features),
        ingested_at,
    )


def record_single_prediction_db(
    transaction_id: str,
    features: Dict[str, float],
    fraud_probability: float,
    risk_level: str,
    decision: str,
    inference_mode: str,
    db_path: Optional[Path] = None,
) -> None:
    """Persist a single scored transaction and its prediction result atomically."""
    now = _utc_now_str()
    tx_row = _build_tx_tuple(
        transaction_id=transaction_id,
        source="Single",
        batch_id=None,
        features=features,
        ingested_at=now,
    )
    prob = float(min(max(fraud_probability, 0.0), 1.0))
    pred_row = (
        str(transaction_id),
        None,
        prob,
        int(prob > 0.50),
        risk_level,
        decision,
        inference_mode,
        now,
    )

    with get_connection(db_path) as conn:
        conn.execute(_INSERT_TX_SQL, tx_row)
        conn.execute(_INSERT_PRED_SQL, pred_row)


def record_batch_run_db(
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
    processing_status: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Persist batch audit metadata, validated transactions, and predictions atomically."""
    now = _utc_now_str()
    if processing_status is None:
        processing_status = (
            "COMPLETED"
            if rejected_records == 0 and valid_records > 0
            else ("PARTIAL" if valid_records > 0 else "FAILED")
        )

    batch_row = (
        batch_id,
        filename,
        file_sha256,
        int(total_records),
        int(valid_records),
        int(rejected_records),
        int(flagged_records),
        round(float(total_volume), 2),
        round(float(capital_at_risk), 2),
        now,
        processing_status,
    )

    tx_rows: List[Tuple[Any, ...]] = []
    pred_rows: List[Tuple[Any, ...]] = []

    if scored_df is not None and not scored_df.empty:
        for row_dict in scored_df.to_dict(orient="records"):
            tx_id = str(row_dict["Transaction_ID"])
            tx_rows.append(
                _build_tx_tuple(
                    transaction_id=tx_id,
                    source="Batch",
                    batch_id=batch_id,
                    features=row_dict,
                    ingested_at=now,
                )
            )
            prob = float(row_dict["Fraud_Probability (%)"]) / 100.0
            prob = float(min(max(prob, 0.0), 1.0))
            risk_level = str(row_dict["Risk_Level"])
            pred_rows.append(
                (
                    tx_id,
                    batch_id,
                    prob,
                    1 if risk_level == "HIGH RISK" else 0,
                    risk_level,
                    str(row_dict["Decision"]),
                    inference_mode,
                    now,
                )
            )

    with get_connection(db_path) as conn:
        conn.execute(_INSERT_BATCH_SQL, batch_row)
        if tx_rows:
            conn.executemany(_INSERT_TX_SQL, tx_rows)
        if pred_rows:
            conn.executemany(_INSERT_PRED_SQL, pred_rows)


def fetch_dashboard_kpis(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute core dashboard metrics directly via parameterized SQL aggregation."""
    query = """
        SELECT
            COUNT(pr.prediction_id) AS total_predictions,
            COUNT(DISTINCT pr.transaction_id) AS unique_transactions,
            COALESCE(SUM(CASE WHEN pr.risk_level = 'HIGH RISK' THEN 1 ELSE 0 END), 0) AS high_risk_count,
            COALESCE(SUM(CASE WHEN pr.risk_level = 'MEDIUM RISK' THEN 1 ELSE 0 END), 0) AS medium_risk_count,
            COALESCE(SUM(CASE WHEN pr.risk_level = 'LOW RISK' THEN 1 ELSE 0 END), 0) AS low_risk_count,
            COALESCE(SUM(tx.amount), 0.0) AS total_volume,
            COALESCE(SUM(CASE WHEN pr.risk_level = 'HIGH RISK' THEN tx.amount ELSE 0.0 END), 0.0) AS capital_at_risk,
            COALESCE(AVG(tx.amount), 0.0) AS avg_transaction_amount
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id;
    """
    batch_count_sql = "SELECT COUNT(*) AS batch_count FROM batch_audit_logs;"

    with get_connection(db_path) as conn:
        row = dict(conn.execute(query).fetchone())
        batch_row = conn.execute(batch_count_sql).fetchone()
        row["batch_count"] = int(batch_row["batch_count"]) if batch_row else 0

    total = int(row["total_predictions"])
    high = int(row["high_risk_count"])
    row["flagged_count"] = high + int(row["medium_risk_count"])
    row["fraud_pct"] = (high / total * 100.0) if total > 0 else 0.0
    return row


def fetch_risk_breakdown(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Aggregate transaction counts, dollar volumes, and mean probabilities by risk tier."""
    query = """
        SELECT
            pr.risk_level AS Risk_Level,
            COUNT(*) AS Transaction_Count,
            ROUND(COALESCE(SUM(tx.amount), 0.0), 2) AS Total_Amount,
            ROUND(COALESCE(AVG(pr.fraud_probability) * 100.0, 0.0), 2) AS Avg_Probability_Pct
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        GROUP BY pr.risk_level;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query).fetchall()]
    return pd.DataFrame(rows)


def fetch_amount_analytics_by_risk(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Compute SQL amount statistics (count, share %, total, avg, min, max) per risk tier."""
    query = """
        WITH totals AS (
            SELECT COUNT(*) AS grand_total FROM prediction_results
        )
        SELECT
            pr.risk_level AS Risk_Level,
            COUNT(*) AS Transactions,
            ROUND(COUNT(*) * 100.0 / NULLIF(totals.grand_total, 0), 2) AS "Share (%)",
            ROUND(COALESCE(SUM(tx.amount), 0.0), 2) AS "Total_Amount ($)",
            ROUND(COALESCE(AVG(tx.amount), 0.0), 2) AS "Avg_Amount ($)",
            ROUND(COALESCE(MIN(tx.amount), 0.0), 2) AS "Min_Amount ($)",
            ROUND(COALESCE(MAX(tx.amount), 0.0), 2) AS "Max_Amount ($)",
            ROUND(COALESCE(AVG(pr.fraud_probability) * 100.0, 0.0), 2) AS "Avg_Fraud_Prob (%)"
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        CROSS JOIN totals
        GROUP BY pr.risk_level
        ORDER BY CASE pr.risk_level
            WHEN 'HIGH RISK' THEN 1
            WHEN 'MEDIUM RISK' THEN 2
            ELSE 3
        END;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query).fetchall()]
    return pd.DataFrame(rows)


def fetch_batch_analytics_summary(limit: int = 25, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Compute batch-wise SQL summary including rejection and fraud rates."""
    query = """
        SELECT
            batch_id AS Batch_ID,
            filename AS Filename,
            processing_status AS Status,
            total_records AS Total_Records,
            valid_records AS Valid_Records,
            rejected_records AS Rejected_Records,
            ROUND(CASE WHEN total_records > 0 THEN rejected_records * 100.0 / total_records ELSE 0.0 END, 2) AS "Rejection_Rate (%)",
            flagged_records AS Flagged_Fraud,
            ROUND(CASE WHEN valid_records > 0 THEN flagged_records * 100.0 / valid_records ELSE 0.0 END, 2) AS "Fraud_Rate (%)",
            ROUND(total_volume, 2) AS "Total_Volume ($)",
            ROUND(capital_at_risk, 2) AS "Capital_at_Risk ($)",
            processing_timestamp AS Timestamp
        FROM batch_audit_logs
        ORDER BY rowid DESC
        LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, (int(limit),)).fetchall()]
    return pd.DataFrame(rows)


def fetch_recent_transaction_amounts(limit: int = 500, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Retrieve recent transaction amounts and risk predictions for distribution plots."""
    query = """
        SELECT
            pr.transaction_id AS Transaction_ID,
            tx.source AS Source,
            tx.amount AS Amount,
            ROUND(pr.fraud_probability * 100.0, 2) AS "Fraud_Probability (%)",
            pr.risk_level AS Risk_Level,
            pr.decision AS Decision,
            pr.prediction_timestamp AS Timestamp
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        ORDER BY pr.prediction_id DESC
        LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, (int(limit),)).fetchall()]
    return pd.DataFrame(rows)


def fetch_high_risk_transactions(limit: int = 20, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Retrieve recent medium- and high-risk predictions ordered by severity and recency."""
    query = """
        SELECT
            pr.prediction_timestamp AS Timestamp,
            pr.transaction_id AS Transaction_ID,
            tx.source AS Source,
            COALESCE(pr.batch_id, '-') AS Batch_ID,
            ROUND(tx.amount, 2) AS Amount,
            ROUND(pr.fraud_probability * 100.0, 2) AS "Fraud_Probability (%)",
            pr.risk_level AS Risk_Level,
            pr.decision AS Decision,
            pr.inference_mode AS Inference_Mode
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        WHERE pr.risk_level IN ('HIGH RISK', 'MEDIUM RISK')
        ORDER BY
            CASE pr.risk_level WHEN 'HIGH RISK' THEN 1 ELSE 2 END ASC,
            pr.fraud_probability DESC,
            pr.prediction_id DESC
        LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, (int(limit),)).fetchall()]
    return pd.DataFrame(rows)


def fetch_source_breakdown(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Aggregate scored prediction counts and dollar volumes by ingestion source and risk level."""
    query = """
        SELECT
            tx.source AS Source,
            pr.risk_level AS Risk_Level,
            COUNT(*) AS Transaction_Count,
            ROUND(COALESCE(SUM(tx.amount), 0.0), 2) AS Total_Amount
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        GROUP BY tx.source, pr.risk_level
        ORDER BY tx.source, pr.risk_level;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query).fetchall()]
    return pd.DataFrame(rows)


def fetch_prediction_timeline(limit: int = 200, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Retrieve recent scored predictions in chronological order for probability/volume telemetry."""
    query = """
        SELECT * FROM (
            SELECT
                pr.prediction_id AS Prediction_ID,
                pr.prediction_timestamp AS Timestamp,
                pr.transaction_id AS Transaction_ID,
                tx.source AS Source,
                tx.amount AS Amount,
                ROUND(pr.fraud_probability * 100.0, 2) AS "Fraud_Probability (%)",
                pr.risk_level AS Risk_Level
            FROM prediction_results pr
            INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
            ORDER BY pr.prediction_id DESC
            LIMIT ?
        )
        ORDER BY Prediction_ID ASC;
    """
    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, (int(limit),)).fetchall()]
    return pd.DataFrame(rows)


def clear_audit_history(db_path: Optional[Path] = None) -> None:
    """Remove all stored predictions, transactions, and batch logs atomically."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM prediction_results;")
        conn.execute("DELETE FROM transactions;")
        conn.execute("DELETE FROM batch_audit_logs;")


def fetch_prediction_history(
    search: str = "",
    risk_levels: Optional[Sequence[str]] = None,
    sources: Optional[Sequence[str]] = None,
    limit: int = 1000,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Query prediction audit logs joined with transaction features using parameterized filters."""
    clauses: List[str] = []
    params: List[Any] = []

    if risk_levels:
        placeholders = ", ".join(["?"] * len(risk_levels))
        clauses.append(f"pr.risk_level IN ({placeholders})")
        params.extend(list(risk_levels))
    elif risk_levels is not None:
        return pd.DataFrame()

    if sources:
        placeholders = ", ".join(["?"] * len(sources))
        clauses.append(f"tx.source IN ({placeholders})")
        params.extend(list(sources))
    elif sources is not None:
        return pd.DataFrame()

    if search.strip():
        like_term = f"%{search.strip()}%"
        clauses.append("(pr.transaction_id LIKE ? OR COALESCE(pr.batch_id, '') LIKE ? OR COALESCE(bal.filename, '') LIKE ?)")
        params.extend([like_term, like_term, like_term])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            pr.prediction_id AS Prediction_ID,
            pr.prediction_timestamp AS Timestamp,
            pr.transaction_id AS Transaction_ID,
            tx.source AS Source,
            COALESCE(pr.batch_id, '-') AS Batch_ID,
            COALESCE(bal.filename, '-') AS Filename,
            ROUND(tx.amount, 2) AS Amount,
            ROUND(pr.fraud_probability * 100.0, 2) AS "Fraud_Probability (%)",
            pr.predicted_class AS Predicted_Class,
            pr.risk_level AS Risk_Level,
            pr.decision AS Decision,
            pr.inference_mode AS Inference_Mode
        FROM prediction_results pr
        INNER JOIN transactions tx ON pr.transaction_id = tx.transaction_id
        LEFT JOIN batch_audit_logs bal ON pr.batch_id = bal.batch_id
        {where_sql}
        ORDER BY pr.prediction_id DESC
        LIMIT ?;
    """
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, tuple(params)).fetchall()]

    if not rows:
        return pd.DataFrame(
            columns=[
                "Prediction_ID",
                "Timestamp",
                "Transaction_ID",
                "Source",
                "Batch_ID",
                "Filename",
                "Amount",
                "Fraud_Probability (%)",
                "Predicted_Class",
                "Risk_Level",
                "Decision",
                "Inference_Mode",
            ]
        )
    return pd.DataFrame(rows)


def fetch_batch_history(
    search: str = "",
    statuses: Optional[Sequence[str]] = None,
    limit: int = 200,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Query persisted batch audit logs with optional filename, batch_id, or status filtering."""
    clauses: List[str] = []
    params: List[Any] = []

    if statuses:
        placeholders = ", ".join(["?"] * len(statuses))
        clauses.append(f"processing_status IN ({placeholders})")
        params.extend(list(statuses))
    elif statuses is not None:
        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Batch_ID",
                "Filename",
                "Total_Records",
                "Valid_Records",
                "Rejected_Records",
                "Flagged_Fraud",
                "Total_Volume ($)",
                "Capital_at_Risk ($)",
                "Status",
            ]
        )

    if search.strip():
        like_term = f"%{search.strip()}%"
        clauses.append("(filename LIKE ? OR batch_id LIKE ?)")
        params.extend([like_term, like_term])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            processing_timestamp AS Timestamp,
            batch_id AS Batch_ID,
            filename AS Filename,
            total_records AS Total_Records,
            valid_records AS Valid_Records,
            rejected_records AS Rejected_Records,
            flagged_records AS Flagged_Fraud,
            ROUND(total_volume, 2) AS "Total_Volume ($)",
            ROUND(capital_at_risk, 2) AS "Capital_at_Risk ($)",
            processing_status AS Status
        FROM batch_audit_logs
        {where_sql}
        ORDER BY rowid DESC
        LIMIT ?;
    """
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, tuple(params)).fetchall()]

    if not rows:
        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Batch_ID",
                "Filename",
                "Total_Records",
                "Valid_Records",
                "Rejected_Records",
                "Flagged_Fraud",
                "Total_Volume ($)",
                "Capital_at_Risk ($)",
                "Status",
            ]
        )
    return pd.DataFrame(rows)
