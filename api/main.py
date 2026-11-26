"""Versioned FastAPI REST scoring endpoint sharing SentinelGuard validation, ML, and SQL layers."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import math
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException, Query
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from database import DatabaseError, initialize_database
from database.repository import record_batch_run_db, record_single_prediction_db
from pipeline.config import FEATURE_COLUMNS, PCA_FEATURES
from services.drift_service import analyze_batch_drift
from services.explainability_service import explain_single_prediction
from services.inference_service import (
    ArtifactBundle,
    InferenceError,
    load_artifacts_from_paths,
    score_batch_dataframe,
    score_single_transaction,
)
from utils.validators import validate_batch_dataframe, validate_single_transaction


class TransactionInput(BaseModel):
    """Schema for one credit-card transaction payload (V1..V28 + non-negative Amount)."""

    model_config = ConfigDict(extra="ignore")

    Transaction_ID: Optional[str] = None
    Time: Optional[float] = None
    Amount: float = Field(..., ge=0.0, description="Non-negative transaction amount ($)")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    @field_validator("Amount", *PCA_FEATURES)
    @classmethod
    def check_finite_numeric(cls, value: float) -> float:
        """Ensure every model feature is finite."""
        if not math.isfinite(float(value)):
            raise ValueError("Feature values must be finite numbers.")
        return float(value)

    def to_feature_dict(self) -> Dict[str, float]:
        """Extract canonical ordered feature mapping."""
        payload = {col: float(getattr(self, col)) for col in FEATURE_COLUMNS}
        if self.Time is not None and math.isfinite(float(self.Time)):
            payload["Time"] = float(self.Time)
        return payload


class SinglePredictRequest(BaseModel):
    """Request body for single transaction risk scoring."""

    transaction: TransactionInput
    include_explanation: bool = False
    top_k: int = Field(default=8, ge=1, le=29)
    persist: bool = False


class BatchPredictRequest(BaseModel):
    """Request body for batch transaction scoring and drift analysis."""

    filename: str = Field(default="api_batch.json", min_length=1, max_length=128)
    transactions: List[Dict[str, Any]] = Field(..., min_length=1, max_length=5000)
    persist: bool = False


def create_app(bundle: Optional[ArtifactBundle] = None) -> FastAPI:
    """Build configured FastAPI scoring application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if getattr(application.state, "bundle", None) is None:
            application.state.bundle = load_artifacts_from_paths()
        try:
            initialize_database()
            application.state.db_ready = True
            application.state.db_error = None
        except DatabaseError as exc:
            application.state.db_ready = False
            application.state.db_error = str(exc)
        yield

    application = FastAPI(
        title="SentinelGuard Fraud Scoring API",
        version="1.0.0",
        description="Leakage-free Scikit-learn Pipeline scoring, SHAP explainability, and drift monitoring API.",
        lifespan=lifespan,
    )
    application.state.bundle = bundle
    application.state.db_ready = False
    application.state.db_error = None

    def _get_bundle() -> ArtifactBundle:
        active = getattr(application.state, "bundle", None)
        if active is None:
            active = load_artifacts_from_paths()
            application.state.bundle = active
        return active

    @application.get("/health")
    def health_check() -> Dict[str, Any]:
        """Report model readiness and SQLite connectivity."""
        active_bundle = _get_bundle()
        return {
            "status": "ok",
            "ml_ready": active_bundle.is_ml_ready,
            "model_label": active_bundle.model_label,
            "database_ready": bool(getattr(application.state, "db_ready", False)),
            "database_error": getattr(application.state, "db_error", None),
        }

    @application.post("/v1/predict")
    def predict_single(request: SinglePredictRequest) -> Dict[str, Any]:
        """Score a single credit card transaction and optionally attach SHAP drivers."""
        active_bundle = _get_bundle()
        features = request.transaction.to_feature_dict()
        ok, errs = validate_single_transaction(features)
        if not ok:
            raise HTTPException(status_code=422, detail=errs)

        try:
            result = score_single_transaction(features, active_bundle)
        except InferenceError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        tx_id = request.transaction.Transaction_ID.strip() if request.transaction.Transaction_ID else result.transaction_id
        mode_label = active_bundle.model_label if result.used_ml_model else "Heuristic Fallback"

        persisted = False
        if request.persist:
            try:
                initialize_database()
                record_single_prediction_db(
                    transaction_id=tx_id,
                    features=features,
                    fraud_probability=result.assessment.probability,
                    risk_level=result.assessment.risk_level,
                    decision=result.assessment.decision,
                    inference_mode=mode_label,
                )
                persisted = True
            except DatabaseError as exc:
                raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

        response: Dict[str, Any] = {
            "transaction_id": tx_id,
            "fraud_probability": round(result.assessment.probability, 6),
            "fraud_probability_pct": round(result.assessment.probability * 100.0, 2),
            "risk_level": result.assessment.risk_level,
            "decision": result.assessment.decision,
            "headline": result.assessment.headline,
            "actions": result.assessment.actions,
            "scaled_amount": round(result.scaled_amount, 6),
            "inference_mode": mode_label,
            "persisted": persisted,
        }

        if request.include_explanation:
            explanation = explain_single_prediction(features, active_bundle, top_k=request.top_k)
            response["explanation"] = {
                "method": explanation.method_name,
                "is_shap": explanation.is_shap,
                "base_value": round(explanation.base_value, 6),
                "contribution_sum": round(explanation.contribution_sum, 6),
                "top_contributions": [
                    {
                        "feature": item.feature,
                        "raw_value": round(item.raw_value, 6),
                        "contribution": round(item.contribution, 6),
                    }
                    for item in explanation.top_contributions
                ],
                "note": explanation.note,
            }

        return response

    @application.post("/v1/predict/batch")
    def predict_batch(
        request: BatchPredictRequest,
        include_drift: bool = Query(default=True, description="Include PSI feature drift metrics."),
    ) -> Dict[str, Any]:
        """Validate, score, and optionally audit-log a batch of transactions."""
        active_bundle = _get_bundle()
        raw_df = pd.DataFrame(request.transactions)
        validation = validate_batch_dataframe(raw_df)

        if validation.errors or validation.missing_columns:
            raise HTTPException(
                status_code=422,
                detail={
                    "errors": validation.errors,
                    "missing_columns": validation.missing_columns,
                },
            )

        batch_id = (
            f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-"
            f"{uuid.uuid4().hex[:6].upper()}"
        )

        if validation.valid_df.empty:
            return {
                "batch_id": batch_id,
                "status": "FAILED",
                "summary": {
                    "total_records": validation.total_rows,
                    "valid_records": 0,
                    "rejected_records": len(validation.rejected_df),
                },
                "scored_transactions": [],
                "rejected_transactions": json.loads(validation.rejected_df.to_json(orient="records")),
            }

        scored_df, summary = score_batch_dataframe(validation.valid_df, active_bundle)
        mode_label = active_bundle.model_label if summary["used_ml_model"] else "Heuristic Fallback"
        status = "COMPLETED" if validation.rejected_df.empty else "PARTIAL"

        persisted = False
        if request.persist:
            try:
                initialize_database()
                record_batch_run_db(
                    batch_id=batch_id,
                    filename=request.filename,
                    file_sha256="api-json-payload",
                    total_records=validation.total_rows,
                    valid_records=summary["total_valid"],
                    rejected_records=len(validation.rejected_df),
                    flagged_records=summary["flagged_high_risk"],
                    total_volume=summary["total_volume"],
                    capital_at_risk=summary["capital_at_risk"],
                    scored_df=scored_df,
                    inference_mode=mode_label,
                    processing_status=status,
                )
                persisted = True
            except DatabaseError as exc:
                raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

        drift_payload: Optional[Dict[str, Any]] = None
        if include_drift:
            drift = analyze_batch_drift(validation.valid_df, batch_fraud_rate_pct=summary["fraud_rate_pct"])
            drift_payload = {
                "baseline_available": drift.baseline_available,
                "overall_status": drift.overall_status,
                "max_psi": drift.max_psi,
                "mean_psi": drift.mean_psi,
                "drifted_features": drift.drifted_features,
                "moderate_features": drift.moderate_features,
                "batch_fraud_rate_pct": drift.batch_fraud_rate_pct,
                "baseline_fraud_rate_pct": drift.baseline_fraud_rate_pct,
            }

        return {
            "batch_id": batch_id,
            "status": status,
            "persisted": persisted,
            "inference_mode": mode_label,
            "summary": {
                **summary,
                "total_records": validation.total_rows,
                "rejected_records": len(validation.rejected_df),
            },
            "drift": drift_payload,
            "scored_transactions": scored_df[
                ["Transaction_ID", "Amount", "Fraud_Probability (%)", "Risk_Level", "Decision"]
            ].to_dict(orient="records"),
            "rejected_transactions": json.loads(validation.rejected_df.to_json(orient="records"))
            if not validation.rejected_df.empty
            else [],
        }

    return application


app = create_app()
