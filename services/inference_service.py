"""Model loading, risk classification, and transaction scoring service."""

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pipeline.config import (
    FALLBACK_AMOUNT_MEAN,
    FALLBACK_AMOUNT_STD,
    FEATURE_COLUMNS,
    HIGH_RISK_MIN_PROB,
    LOW_RISK_MAX_PROB,
    METRICS_PATH,
    MODEL_PATH,
    PIPELINE_PATH,
    SCALER_PATH,
)

logger = logging.getLogger(__name__)


class InferenceError(Exception):
    """Domain exception raised when scoring cannot proceed safely."""


@dataclass
class ArtifactBundle:
    """Loaded ML pipeline/legacy artifacts plus explicit diagnostic errors."""

    pipeline: Optional[Any] = None
    model: Optional[Any] = None
    scaler: Optional[Any] = None
    pipeline_error: Optional[str] = None
    model_error: Optional[str] = None
    scaler_error: Optional[str] = None

    @property
    def is_ml_ready(self) -> bool:
        """Return True when either the unified Pipeline or standalone model is loaded."""
        return self.pipeline is not None or self.model is not None

    @property
    def active_scaler(self) -> Optional[Any]:
        """Return the training-fitted StandardScaler from Pipeline or legacy scaler."""
        if self.pipeline is not None:
            named_steps = getattr(self.pipeline, "named_steps", {})
            preprocessor = named_steps.get("preprocessor")
            named_transformers = getattr(preprocessor, "named_transformers_", {})
            if "amount_scaler" in named_transformers:
                return named_transformers["amount_scaler"]
        return self.scaler

    @property
    def model_label(self) -> str:
        """Human-readable label describing the active scoring artifact."""
        if self.pipeline is not None:
            named_steps = getattr(self.pipeline, "named_steps", {})
            clf = named_steps.get("classifier", self.pipeline)
            name = type(clf).__name__
            estimators = getattr(clf, "n_estimators", None)
            if estimators is not None:
                return f"Pipeline: {name} ({estimators} trees)"
            return f"Pipeline: {name}"
        if self.model is not None:
            name = type(self.model).__name__
            estimators = getattr(self.model, "n_estimators", None)
            if estimators is not None:
                return f"{name} ({estimators} trees)"
            return name
        return "Heuristic Fallback (Model Unavailable)"


@dataclass
class RiskAssessment:
    """Standardized 3-tier fraud risk classification and decision playbook."""

    probability: float
    risk_level: str
    decision: str
    badge_variant: str
    headline: str
    actions: List[str]


@dataclass
class SinglePredictionResult:
    """Full scoring output for a single transaction evaluation."""

    transaction_id: str
    assessment: RiskAssessment
    scaled_amount: float
    used_ml_model: bool
    used_fallback_scaler: bool
    scaler_warning: Optional[str] = None


def _load_single_artifact(path: Path, label: str) -> Tuple[Optional[Any], Optional[str]]:
    """Load one joblib artifact and return (object, explicit_error_message)."""
    if not path.exists():
        return None, f"{label} file not found at {path}"
    try:
        return joblib.load(path), None
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        logger.warning("Failed to load %s artifact at %s: %s", label, path, err)
        return None, err


def load_artifacts_from_paths(
    pipeline_path: Path = PIPELINE_PATH,
    model_path: Path = MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
) -> ArtifactBundle:
    """Load unified Pipeline and legacy artifacts from explicit paths without caching."""
    pipeline, pipeline_error = _load_single_artifact(pipeline_path, "Pipeline")
    model, model_error = _load_single_artifact(model_path, "Model")
    scaler, scaler_error = _load_single_artifact(scaler_path, "Scaler")

    return ArtifactBundle(
        pipeline=pipeline,
        model=model,
        scaler=scaler,
        pipeline_error=pipeline_error,
        model_error=model_error,
        scaler_error=scaler_error,
    )


@st.cache_resource(show_spinner=False)
def load_artifacts() -> ArtifactBundle:
    """Load persisted unified Pipeline (preferred) and legacy artifacts with Streamlit caching."""
    return load_artifacts_from_paths()


@st.cache_data(show_spinner=False)
def load_evaluation_metrics(metrics_path: Path = METRICS_PATH) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load persisted test-split evaluation report JSON if available."""
    if not metrics_path.exists():
        return None, f"Evaluation metrics file not found at {metrics_path}"
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return data, None
    except Exception as exc:
        err = f"Failed to read evaluation metrics: {type(exc).__name__}: {exc}"
        logger.warning(err)
        return None, err


def classify_risk(probability: float) -> RiskAssessment:
    """Map fraud probability in [0, 1] to SentinelGuard's 3-tier operational playbook."""
    prob = float(min(max(probability, 0.0), 1.0))

    if prob > HIGH_RISK_MIN_PROB:
        return RiskAssessment(
            probability=prob,
            risk_level="HIGH RISK",
            decision="BLOCK",
            badge_variant="high",
            headline="High Risk: Fraud Alert Triggered",
            actions=[
                "Decline and block transaction prior to settlement.",
                "Trigger out-of-band SMS/Push verification to cardholder.",
                "Escalate incident to Fraud Operations review queue.",
            ],
        )

    if prob > LOW_RISK_MAX_PROB:
        return RiskAssessment(
            probability=prob,
            risk_level="MEDIUM RISK",
            decision="2FA CHALLENGE",
            badge_variant="med",
            headline="Medium Risk: Step-Up Authentication Required",
            actions=[
                "Hold transaction in pending authorization state.",
                "Require biometric confirmation or One-Time Password (OTP).",
                "Release hold automatically once verification succeeds.",
            ],
        )

    return RiskAssessment(
        probability=prob,
        risk_level="LOW RISK",
        decision="APPROVE",
        badge_variant="low",
        headline="Low Risk: Standard Authorization",
        actions=[
            "Approve transaction with zero customer friction.",
            "Continue normal clearing and settlement workflow.",
        ],
    )


def scale_amount_series(amounts: pd.Series, bundle: ArtifactBundle) -> Tuple[pd.Series, bool, Optional[str]]:
    """Scale Amount using the training-fitted StandardScaler with explicit fallback reporting."""
    scaler = bundle.active_scaler
    if scaler is not None:
        try:
            amount_frame = pd.DataFrame({"Amount": amounts.astype(float)})
            scaled_vals = np.asarray(scaler.transform(amount_frame), dtype=float).ravel()
            return pd.Series(scaled_vals, index=amounts.index, dtype=float), False, None
        except (AttributeError, ValueError, TypeError) as exc:
            warn = f"Scaler transform failed ({type(exc).__name__}: {exc}); used fallback z-score."
            logger.warning(warn)
            fallback_scaled = (amounts.astype(float) - FALLBACK_AMOUNT_MEAN) / FALLBACK_AMOUNT_STD
            return fallback_scaled, True, warn

    warn = bundle.scaler_error or "No fitted StandardScaler loaded; used fallback z-score."
    fallback_scaled = (amounts.astype(float) - FALLBACK_AMOUNT_MEAN) / FALLBACK_AMOUNT_STD
    return fallback_scaled, True, warn


def compute_deterministic_tx_id(row: pd.Series, prefix: str = "TX") -> str:
    """Build a short deterministic identifier from canonical feature values."""
    payload = "|".join(f"{col}:{float(row[col]):.6f}" for col in FEATURE_COLUMNS)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10].upper()
    return f"{prefix}-{digest}"


def _heuristic_probability(df_features: pd.DataFrame) -> np.ndarray:
    """Explicit heuristic fallback used strictly when no serialized ML model is available."""
    v14 = df_features["V14"].to_numpy(dtype=float)
    v4 = df_features["V4"].to_numpy(dtype=float)
    v12 = df_features["V12"].to_numpy(dtype=float)
    v10 = df_features["V10"].to_numpy(dtype=float)
    amt = df_features["Amount"].to_numpy(dtype=float)
    score = -3.0 + (-v14 * 0.25) + (v4 * 0.20) + (-v12 * 0.20) + (-v10 * 0.15) + (amt / 4.0)
    return 1.0 / (1.0 + np.exp(-np.clip(score, -30.0, 30.0)))


def _predict_probabilities(
    raw_features_df: pd.DataFrame,
    bundle: ArtifactBundle,
) -> Tuple[np.ndarray, pd.Series, bool, bool, Optional[str]]:
    """Run unified Pipeline inference (preferred) or legacy model+scaler fallback cleanly."""
    missing = [col for col in FEATURE_COLUMNS if col not in raw_features_df.columns]
    if missing:
        raise InferenceError("Missing required feature columns for inference: " + ", ".join(missing))

    ordered_raw = raw_features_df[FEATURE_COLUMNS].copy()
    scaled_series, used_fallback_scaler, scaler_warning = scale_amount_series(ordered_raw["Amount"], bundle)

    if bundle.pipeline is not None:
        try:
            probs = bundle.pipeline.predict_proba(ordered_raw)[:, 1]
            return np.asarray(probs, dtype=float), scaled_series, True, used_fallback_scaler, scaler_warning
        except Exception as exc:
            raise InferenceError(f"Pipeline prediction failed: {type(exc).__name__}: {exc}") from exc

    scaled_input = ordered_raw.copy()
    scaled_input["Amount"] = scaled_series

    if bundle.model is not None:
        try:
            probs = bundle.model.predict_proba(scaled_input)[:, 1]
            return np.asarray(probs, dtype=float), scaled_series, True, used_fallback_scaler, scaler_warning
        except Exception as exc:
            raise InferenceError(f"Model prediction failed: {type(exc).__name__}: {exc}") from exc

    probs = _heuristic_probability(scaled_input)
    return np.asarray(probs, dtype=float), scaled_series, False, used_fallback_scaler, scaler_warning


def score_single_transaction(
    raw_features: Dict[str, float],
    bundle: ArtifactBundle,
) -> SinglePredictionResult:
    """Score a single validated transaction payload."""
    row_df = pd.DataFrame([{col: float(raw_features.get(col, 0.0)) for col in FEATURE_COLUMNS}])
    tx_id = compute_deterministic_tx_id(row_df.iloc[0], prefix="TX")

    probs, scaled_series, used_ml, used_fallback_scaler, scaler_warning = _predict_probabilities(row_df, bundle)
    probability = float(probs[0])
    scaled_amount = float(scaled_series.iloc[0])

    assessment = classify_risk(probability)

    return SinglePredictionResult(
        transaction_id=tx_id,
        assessment=assessment,
        scaled_amount=scaled_amount,
        used_ml_model=used_ml,
        used_fallback_scaler=used_fallback_scaler,
        scaler_warning=scaler_warning,
    )


def score_batch_dataframe(
    valid_df: pd.DataFrame,
    bundle: ArtifactBundle,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score a validated batch DataFrame and return enriched results + summary metrics."""
    if valid_df is None or valid_df.empty:
        raise InferenceError("Cannot score an empty transaction DataFrame.")

    missing = [col for col in FEATURE_COLUMNS if col not in valid_df.columns]
    if missing:
        raise InferenceError("Missing required feature columns for inference: " + ", ".join(missing))

    scored = valid_df.copy()

    if "Transaction_ID" not in scored.columns:
        scored.insert(
            0,
            "Transaction_ID",
            [compute_deterministic_tx_id(scored.iloc[i], prefix="BTX") for i in range(len(scored))],
        )
    else:
        scored["Transaction_ID"] = scored["Transaction_ID"].astype(str)

    probabilities, _, used_ml, used_fallback_scaler, scaler_warning = _predict_probabilities(scored, bundle)

    assessments = [classify_risk(p) for p in probabilities]
    scored["Fraud_Probability (%)"] = np.round(probabilities * 100.0, 2)
    scored["Risk_Level"] = [a.risk_level for a in assessments]
    scored["Decision"] = [a.decision for a in assessments]

    high_mask = scored["Risk_Level"] == "HIGH RISK"
    med_mask = scored["Risk_Level"] == "MEDIUM RISK"
    low_mask = scored["Risk_Level"] == "LOW RISK"

    total_count = len(scored)
    flagged_count = int(high_mask.sum())
    total_volume = float(scored["Amount"].sum())
    capital_at_risk = float(scored.loc[high_mask, "Amount"].sum())

    summary = {
        "total_valid": total_count,
        "flagged_high_risk": flagged_count,
        "medium_risk": int(med_mask.sum()),
        "low_risk": int(low_mask.sum()),
        "fraud_rate_pct": (flagged_count / total_count * 100.0) if total_count > 0 else 0.0,
        "total_volume": total_volume,
        "capital_at_risk": capital_at_risk,
        "used_ml_model": used_ml,
        "used_fallback_scaler": used_fallback_scaler,
        "scaler_warning": scaler_warning,
    }
    return scored, summary
