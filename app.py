"""SentinelGuard — Credit Card Fraud Detection & Transaction Analytics Entrypoint."""

import html
import streamlit as st

from components.styles import inject_global_styles
from database import DatabaseError, initialize_database
from database.repository import fetch_dashboard_kpis
from pipeline.config import (
    DATASET_FRAUD_RATE_PCT,
    DATASET_TOTAL_ROWS,
    HIGH_RISK_MIN_PROB,
    LOW_RISK_MAX_PROB,
)
from services.inference_service import load_artifacts, load_evaluation_metrics


def main() -> None:
    """Configure page settings, initialize DB, load artifacts, and route navigation."""
    st.set_page_config(
        page_title="SentinelGuard | Fraud Detection & Analytics",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_global_styles()

    db_error: str | None = None
    live_kpis: dict | None = None
    try:
        initialize_database()
        live_kpis = fetch_dashboard_kpis()
    except DatabaseError as exc:
        db_error = str(exc)

    bundle = load_artifacts()
    eval_report, _ = load_evaluation_metrics()

    with st.sidebar:
        st.markdown(
            """
            <div class="sg-sidebar-brand">
                <div class="sg-sidebar-title">SentinelGuard</div>
                <div class="sg-sidebar-sub">Fraud Detection & Transaction Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pages = {
        "Overview": [
            st.Page(
                "pages/dashboard.py",
                title="Dashboard",
                url_path="dashboard",
                default=True,
            ),
        ],
        "Fraud Detection": [
            st.Page(
                "pages/single_analysis.py",
                title="Single Transaction Analysis",
                url_path="single-analysis",
            ),
            st.Page(
                "pages/batch_processing.py",
                title="Batch Transaction Processing",
                url_path="batch-processing",
            ),
        ],
        "Analytics": [
            st.Page(
                "pages/model_performance.py",
                title="Model Performance",
                url_path="model-performance",
            ),
            st.Page(
                "pages/audit_reports.py",
                title="Audit & Reports",
                url_path="audit-reports",
            ),
        ],
        "System": [
            st.Page(
                "pages/architecture.py",
                title="Architecture & Documentation",
                url_path="architecture",
            ),
        ],
    }

    selected_page = st.navigation(pages, position="sidebar", expanded=True)

    with st.sidebar:
        st.divider()
        if bundle.is_ml_ready:
            st.success(f"Model Active: {bundle.model_label}")
        else:
            st.warning("Model Unavailable — Heuristic Fallback Active")
            err = bundle.pipeline_error or bundle.model_error
            if err:
                st.caption(f"Load diagnostic: `{err}`")

        if db_error:
            st.error(f"Database Unavailable: `{db_error}`")
        else:
            total_scored = int(live_kpis["total_predictions"]) if live_kpis else 0
            batches_logged = int(live_kpis["batch_count"]) if live_kpis else 0
            high_flagged = int(live_kpis["high_risk_count"]) if live_kpis else 0
            st.markdown(
                f"""
                <div class="sg-sidebar-card">
                    <strong>Audit Store (SQLite)</strong><br>
                    {total_scored:,} scored · {high_flagged:,} high-risk · {batches_logged:,} batches
                </div>
                """,
                unsafe_allow_html=True,
            )

        if eval_report and "dataset_summary" in eval_report:
            ds = eval_report["dataset_summary"]
            sm = eval_report["selected_metrics"]
            model_info = (
                f"<strong>Benchmark ({html.escape(str(eval_report['selected_model']))})</strong><br>"
                f"F1: {sm['f1_score']:.4f} · Prec: {sm['precision']:.4f} · PR-AUC: {sm['pr_auc']:.4f}<br>"
                f"Dataset: {ds['clean_rows']:,} clean ({ds['clean_fraud_rate_pct']:.3f}% fraud)"
            )
        else:
            model_info = (
                f"<strong>Reference Dataset</strong><br>"
                f"{DATASET_TOTAL_ROWS:,} rows ({DATASET_FRAUD_RATE_PCT:.2f}% fraud baseline)"
            )

        st.markdown(
            f"""
            <div class="sg-sidebar-card">
                {model_info}<br>
                <strong>Policy:</strong> ≤{int(LOW_RISK_MAX_PROB * 100)}% Approve · ≤{int(HIGH_RISK_MIN_PROB * 100)}% 2FA · &gt;{int(HIGH_RISK_MIN_PROB * 100)}% Block
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("REST API available via `uvicorn api.main:app`")

    selected_page.run()


if __name__ == "__main__":
    main()
