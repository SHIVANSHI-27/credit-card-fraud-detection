"""Central configuration constants and feature definitions for SentinelGuard."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_DATASET_PATH = DATA_DIR / "creditcard.csv"
DB_PATH = DATA_DIR / "sentinelguard.db"
PIPELINE_PATH = MODELS_DIR / "fraud_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
REFERENCE_BASELINE_PATH = MODELS_DIR / "reference_baseline.json"

# Legacy artifact paths retained for compatibility with existing programmatic snippets
MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"

PCA_FEATURES: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS: list[str] = PCA_FEATURES + ["Amount"]
OPTIONAL_CSV_COLUMNS: tuple[str, ...] = ("Time", "Class", "Transaction_ID")

# Key diagnostic features surfaced prominently in Single Transaction Analysis
PRIMARY_DIAGNOSTIC_FEATURES: tuple[str, ...] = (
    "V14",
    "V4",
    "V10",
    "V12",
    "V17",
    "V11",
    "V16",
    "V3",
)

# Risk tier probability boundaries
LOW_RISK_MAX_PROB = 0.20
HIGH_RISK_MIN_PROB = 0.50

# Historical dataset summary constants (ULB Credit Card Fraud dataset)
DATASET_TOTAL_ROWS = 284_807
DATASET_FRAUD_ROWS = 492
DATASET_FRAUD_RATE_PCT = 0.17

# Fallback scaling constants (used only when training-fitted scaler fails to load)
FALLBACK_AMOUNT_MEAN = 88.39
FALLBACK_AMOUNT_STD = 245.77
