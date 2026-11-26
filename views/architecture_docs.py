"""System Architecture & Documentation page."""

import pandas as pd
import streamlit as st

from components.cards import render_page_header
from services.inference_service import ArtifactBundle, load_evaluation_metrics


def render_architecture_docs(bundle: ArtifactBundle) -> None:
    """Render SentinelGuard system architecture, module roles, API reference, and Python integration guide."""
    render_page_header(
        section="System",
        title="Architecture & Documentation",
        subtitle="End-to-end training & serving pipeline, drift monitor, FastAPI scoring endpoint, and SQLite audit schema.",
    )

    report, _ = load_evaluation_metrics()
    dataset_caption = "284,807 raw / 283,726 deduplicated transactions (0.167% fraud)"
    if report and "dataset_summary" in report:
        ds = report["dataset_summary"]
        dataset_caption = (
            f"{ds['raw_rows']:,} raw / {ds['clean_rows']:,} deduplicated transactions "
            f"({ds['clean_fraud_rate_pct']:.3f}% fraud; 80/20 stratified split)"
        )

    st.subheader("Application Data & ML Pipeline Flow")
    st.code(
        """
┌───────────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
│  UI / FastAPI / Batch CSV │ ───> │  Schema Validation & ETL  │ ───> │  Sklearn Pipeline         │
│  (V1..V28 + raw Amount)   │      │  (Numeric, Bounds, Dups)  │      │  ColumnTransformer + RF   │
└───────────────────────────┘      └───────────────────────────┘      └─────────────┬─────────────┘
                                                                                    │
                                                                                    ▼
┌───────────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
│  SHAP, Drift & SQL Views  │ <─── │  SQLite Relational Store  │ <─── │  3-Tier Decision Engine   │
│  (TreeExplainer + PSI)    │      │  (tx, predictions, logs)  │      │  <=20% / 20–50% / >50%    │
└───────────────────────────┘      └───────────────────────────┘      └───────────────────────────┘
        """,
        language="text",
    )

    st.subheader("Modular Component Directory")
    arch_df = pd.DataFrame(
        [
            {"Module": "app.py", "Responsibility": "Streamlit entrypoint, DB initialization, artifact loading, grouped st.navigation"},
            {"Module": "pages/ & views/", "Responsibility": "Multipage entrypoints and modular view renderers across 4 navigation sections"},
            {"Module": "components/", "Responsibility": "Reusable fintech CSS, KPI cards, risk pills, and Plotly visualizations"},
            {"Module": "services/", "Responsibility": "Pipeline inference, SHAP TreeExplainer, PSI drift monitor, SQL analytics, and JSON/CSV reports"},
            {"Module": "api/main.py", "Responsibility": "Versioned FastAPI REST service (/health, /v1/predict, /v1/predict/batch) sharing core services"},
            {"Module": "database/", "Responsibility": "SQLite schema, connection handling, parameterized CRUD, and SQL analytics queries"},
            {"Module": "pipeline/", "Responsibility": "Canonical feature schema, leakage-free sklearn Pipeline trainer, and batch ETL orchestration"},
            {"Module": "models/", "Responsibility": "Serialized fraud_pipeline.joblib, evaluation_metrics.json, and training reference_baseline.json"},
            {"Module": "utils/ & .github/", "Responsibility": "Transaction & CSV validators, scenario presets, and GitHub Actions pytest CI"},
        ]
    )
    st.dataframe(arch_df, width="stretch", hide_index=True)

    st.subheader("SQLite Database Schema")
    schema_df = pd.DataFrame(
        [
            {"Table": "transactions", "Primary Key": "transaction_id", "Role": "Deduplicated transaction features (v1..v28, amount, source_time, feature_hash)"},
            {"Table": "prediction_results", "Primary Key": "prediction_id", "Role": "Scored probability, predicted_class, risk_level, decision, timestamp (FK -> transactions, batch_audit_logs)"},
            {"Table": "batch_audit_logs", "Primary Key": "batch_id", "Role": "Batch filename, SHA-256 hash, total/valid/rejected/flagged counts, volume, status"},
        ]
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)

    st.subheader("3-Tier Risk Policy")
    policy_df = pd.DataFrame(
        [
            {"Probability Range": "0% – 20%", "Risk Classification": "LOW RISK", "Decision": "APPROVE", "Operational Action": "Instant authorization"},
            {"Probability Range": "> 20% – 50%", "Risk Classification": "MEDIUM RISK", "Decision": "2FA CHALLENGE", "Operational Action": "Step-up OTP / biometric check"},
            {"Probability Range": "> 50% – 100%", "Risk Classification": "HIGH RISK", "Decision": "BLOCK", "Operational Action": "Decline transaction & escalate"},
        ]
    )
    st.dataframe(policy_df, width="stretch", hide_index=True)

    st.subheader("Dataset & Deployment Transparency")
    st.info(
        f"SentinelGuard is an academic/portfolio fraud analytics application built on the anonymized historical "
        f"ULB European Credit Card Fraud dataset ({dataset_caption}). "
        f"It is not connected to a live banking processor or real cardholder network."
    )
    st.caption(f"Active inference status: **{bundle.model_label}**")

    st.subheader("FastAPI REST Endpoint & Python Integration")
    st.code(
        """
# Start REST scoring API locally:
# uvicorn api.main:app --host 127.0.0.1 --port 8000

import joblib
import pandas as pd

# Programmatic unified Pipeline (handles Amount scaling and feature order automatically)
pipeline = joblib.load("models/fraud_pipeline.joblib")

transaction = {f"V{i}": 0.0 for i in range(1, 29)}
transaction["V14"] = -9.5
transaction["V4"] = 6.2
transaction["Amount"] = 1850.50  # Raw unscaled Amount

ordered_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
input_df = pd.DataFrame([transaction])[ordered_cols]

fraud_prob = float(pipeline.predict_proba(input_df)[0][1])
print(f"Fraud Probability: {fraud_prob * 100:.2f}%")
        """,
        language="python",
    )
