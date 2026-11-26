"""SQLite relational schema definitions for SentinelGuard."""

from pathlib import Path
from typing import Optional

from database.connection import get_connection
from pipeline.config import PCA_FEATURES

_PCA_COL_DEFS = ",\n    ".join(f"{feat.lower()} REAL NOT NULL" for feat in PCA_FEATURES)

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS batch_audit_logs (
        batch_id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        file_sha256 TEXT,
        total_records INTEGER NOT NULL CHECK (total_records >= 0),
        valid_records INTEGER NOT NULL CHECK (valid_records >= 0),
        rejected_records INTEGER NOT NULL CHECK (rejected_records >= 0),
        flagged_records INTEGER NOT NULL DEFAULT 0 CHECK (flagged_records >= 0),
        total_volume REAL NOT NULL DEFAULT 0.0,
        capital_at_risk REAL NOT NULL DEFAULT 0.0,
        processing_timestamp TEXT NOT NULL,
        processing_status TEXT NOT NULL CHECK (processing_status IN ('COMPLETED', 'PARTIAL', 'FAILED'))
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        source TEXT NOT NULL CHECK (source IN ('Single', 'Batch')),
        batch_id TEXT,
        {_PCA_COL_DEFS},
        amount REAL NOT NULL CHECK (amount >= 0.0),
        source_time REAL,
        feature_hash TEXT NOT NULL,
        ingested_at TEXT NOT NULL,
        FOREIGN KEY (batch_id) REFERENCES batch_audit_logs(batch_id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS prediction_results (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        transaction_id TEXT NOT NULL,
        batch_id TEXT,
        fraud_probability REAL NOT NULL CHECK (fraud_probability >= 0.0 AND fraud_probability <= 1.0),
        predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
        risk_level TEXT NOT NULL CHECK (risk_level IN ('LOW RISK', 'MEDIUM RISK', 'HIGH RISK')),
        decision TEXT NOT NULL CHECK (decision IN ('APPROVE', '2FA CHALLENGE', 'BLOCK')),
        inference_mode TEXT NOT NULL,
        prediction_timestamp TEXT NOT NULL,
        FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id) ON DELETE CASCADE,
        FOREIGN KEY (batch_id) REFERENCES batch_audit_logs(batch_id) ON DELETE SET NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_tx_feature_hash ON transactions(feature_hash);",
    "CREATE INDEX IF NOT EXISTS idx_tx_batch_id ON transactions(batch_id);",
    "CREATE INDEX IF NOT EXISTS idx_pred_risk_level ON prediction_results(risk_level);",
    "CREATE INDEX IF NOT EXISTS idx_pred_timestamp ON prediction_results(prediction_timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_pred_tx_id ON prediction_results(transaction_id);",
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_pred_unique_batch_tx "
        "ON prediction_results(transaction_id, batch_id) WHERE batch_id IS NOT NULL;"
    ),
    "CREATE INDEX IF NOT EXISTS idx_batch_timestamp ON batch_audit_logs(processing_timestamp);",
]


def initialize_database(db_path: Optional[Path] = None) -> None:
    """Create tables and indexes idempotently."""
    with get_connection(db_path) as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
