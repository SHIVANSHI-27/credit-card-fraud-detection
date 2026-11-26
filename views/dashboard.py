"""Overview Dashboard page powered by SQLite transaction and batch analytics."""

import streamlit as st

from components.cards import render_artifact_diagnostics, render_kpi_card, render_page_header
from components.charts import (
    plot_amount_distribution_by_risk,
    plot_batch_processing_summary,
    plot_probability_histogram,
    plot_risk_distribution,
    plot_source_risk_breakdown,
    plot_volume_by_risk,
    render_chart,
)
from components.styles import PALETTE
from database import DatabaseError
from database.repository import clear_audit_history, record_single_prediction_db
from pipeline.etl import run_batch_etl
from services.analytics_service import load_dashboard_analytics
from services.inference_service import ArtifactBundle, score_single_transaction
from services.report_service import dataframe_to_csv_text
from utils.sample_data import SCENARIO_PRESETS, generate_demo_batch_csv


def _seed_demo_audit_data(bundle: ArtifactBundle) -> None:
    """Populate SQLite with a realistic demo batch (with ETL rejections) and single evaluations."""
    demo_df = generate_demo_batch_csv(include_dirty_rows=True)
    demo_bytes = dataframe_to_csv_text(demo_df).encode("utf-8")
    run_batch_etl(demo_bytes, "demo_mixed_batch.csv", bundle)

    for preset_name in ("Typical Normal Purchase ($35.00)", "Borderline Anomaly ($420.00)"):
        features = SCENARIO_PRESETS[preset_name]
        result = score_single_transaction(features, bundle)
        mode_label = bundle.model_label if result.used_ml_model else "Heuristic Fallback"
        record_single_prediction_db(
            transaction_id=result.transaction_id,
            features=features,
            fraud_probability=result.assessment.probability,
            risk_level=result.assessment.risk_level,
            decision=result.assessment.decision,
            inference_mode=mode_label,
        )


def render_dashboard(bundle: ArtifactBundle) -> None:
    """Render Overview Dashboard with risk, volume, channel, amount, batch, and high-risk analytics."""
    render_page_header(
        section="Overview",
        title="Fraud Operations Dashboard",
        subtitle="SQL-backed telemetry covering fraud-risk distribution, channel mix, transaction amounts, batch ETL runs, and flagged activity.",
    )
    render_artifact_diagnostics(bundle)

    try:
        analytics = load_dashboard_analytics()
    except DatabaseError as exc:
        st.error(f"Could not load dashboard metrics from SQLite: {exc}")
        return

    kpis = analytics.kpis
    total_tx = int(kpis["total_predictions"])
    high_count = int(kpis["high_risk_count"])
    med_count = int(kpis["medium_risk_count"])
    low_count = int(kpis["low_risk_count"])
    flagged_total = int(kpis["flagged_count"])
    fraud_pct = float(kpis["fraud_pct"])
    total_amount = float(kpis["total_volume"])
    at_risk_amount = float(kpis["capital_at_risk"])
    avg_amount = float(kpis["avg_transaction_amount"])
    batch_count = int(kpis["batch_count"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Transactions Processed",
            f"{total_tx:,}",
            note=f"{kpis['unique_transactions']:,} unique IDs · {batch_count:,} batches",
            accent_color=PALETTE["navy"],
        )
    with c2:
        render_kpi_card(
            "Flagged Transactions",
            f"{flagged_total:,}",
            note=f"{high_count:,} High Risk · {med_count:,} Medium Risk",
            accent_color=PALETTE["high_bar"],
        )
    with c3:
        render_kpi_card(
            "High-Risk Fraud Rate",
            f"{fraud_pct:.2f}%",
            note=f"Avg ticket size: ${avg_amount:,.2f}",
            accent_color=PALETTE["med_bar"],
        )
    with c4:
        render_kpi_card(
            "Total Volume Processed",
            f"${total_amount:,.2f}",
            note=f"${at_risk_amount:,.2f} blocked as High Risk",
            accent_color=PALETTE["low_bar"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if total_tx == 0 and analytics.batch_summary_df.empty:
        st.info(
            "No scored transactions exist in SQLite yet. "
            "Run **Single Transaction Analysis** or **Batch Transaction Processing**, "
            "or load a synthetic demo batch below to inspect live dashboard telemetry."
        )
        if st.button("Populate Demo Audit History (13 Scored + 3 ETL Rejected)", type="primary"):
            try:
                _seed_demo_audit_data(bundle)
                st.rerun()
            except DatabaseError as exc:
                st.error(f"Could not populate demo audit history: {exc}")
        return

    if total_tx > 0:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            risk_counts = {
                "LOW RISK": low_count,
                "MEDIUM RISK": med_count,
                "HIGH RISK": high_count,
            }
            render_chart(plot_risk_distribution(risk_counts))

        with chart_col2:
            render_chart(plot_volume_by_risk(analytics.risk_breakdown_df))

        mix_col1, mix_col2 = st.columns(2)
        with mix_col1:
            if not analytics.source_breakdown_df.empty:
                render_chart(plot_source_risk_breakdown(analytics.source_breakdown_df))
        with mix_col2:
            if not analytics.recent_amounts_df.empty:
                render_chart(
                    plot_probability_histogram(
                        analytics.recent_amounts_df["Fraud_Probability (%)"],
                        title="Recent Fraud Probability Distribution (%)",
                    )
                )

        st.subheader("Transaction Amount Analysis by Risk Tier")
        amt_col1, amt_col2 = st.columns([1.1, 1.1])
        with amt_col1:
            st.dataframe(analytics.amount_by_risk_df, width="stretch", hide_index=True)
        with amt_col2:
            if not analytics.recent_amounts_df.empty:
                render_chart(plot_amount_distribution_by_risk(analytics.recent_amounts_df))

    st.subheader("Batch-Wise Processing Summary")
    if analytics.batch_summary_df.empty:
        st.caption("No batch CSV files have been processed yet.")
    else:
        b_col1, b_col2 = st.columns([1.05, 1.35])
        with b_col1:
            render_chart(plot_batch_processing_summary(analytics.batch_summary_df))
        with b_col2:
            st.dataframe(analytics.batch_summary_df, width="stretch", hide_index=True)

    st.subheader("High-Risk & Flagged Transaction Summary")
    if analytics.high_risk_df.empty:
        st.caption("No medium- or high-risk transactions flagged yet.")
    else:
        st.dataframe(analytics.high_risk_df, width="stretch", hide_index=True)

    with st.expander("Demo & Audit Store Management", expanded=False):
        st.caption("Append synthetic demonstration records or reset local SQLite audit tables.")
        d_col1, d_col2, d_col3 = st.columns([1.2, 1.2, 1.2])
        with d_col1:
            if st.button("Append Demo Batch & Single Checks", width="stretch"):
                _seed_demo_audit_data(bundle)
                st.rerun()
        with d_col2:
            confirm_reset = st.checkbox("Confirm audit reset", key="sg_confirm_db_reset")
        with d_col3:
            if st.button("Clear SQLite Audit History", disabled=not confirm_reset, width="stretch"):
                clear_audit_history()
                st.session_state.pop("sg_last_batch_etl_report", None)
                st.session_state.pop("sg_last_single_result", None)
                st.rerun()
