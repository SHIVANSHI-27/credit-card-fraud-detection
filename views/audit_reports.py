"""Audit & Reports page powered by parameterized SQLite history queries."""

import streamlit as st

from components.cards import render_kpi_card, render_page_header
from components.styles import PALETTE
from database import DatabaseError, initialize_database
from database.repository import fetch_batch_history, fetch_prediction_history
from services.report_service import dataframe_to_csv_text


def render_audit_reports() -> None:
    """Render SQL-filtered prediction and batch histories with downloadable CSV exports."""
    render_page_header(
        section="Analytics",
        title="Audit & Compliance Reports",
        subtitle="Query persisted transaction predictions and batch execution logs from SQLite (`sentinelguard.db`).",
    )

    try:
        initialize_database()
    except DatabaseError as exc:
        st.error(f"Database initialization error: {exc}")
        return

    tab_pred, tab_batch = st.tabs(["Prediction History", "Batch Processing History"])

    with tab_pred:
        c1, c2, c3, c4 = st.columns([2, 1.5, 1.2, 1], vertical_alignment="bottom")
        with c1:
            query = st.text_input(
                "Search Transaction, Batch ID, or Filename",
                placeholder="TX-... or BTX-... or sample",
                key="sg_audit_pred_search",
            ).strip()
        with c2:
            risks = st.multiselect(
                "Risk Level",
                options=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
                default=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
                key="sg_audit_risk_filter",
            )
        with c3:
            sources = st.multiselect(
                "Source",
                options=["Single", "Batch"],
                default=["Single", "Batch"],
                key="sg_audit_source_filter",
            )

        try:
            filtered = fetch_prediction_history(
                search=query,
                risk_levels=risks,
                sources=sources,
            )
        except DatabaseError as exc:
            st.error(f"Failed to query prediction history: {exc}")
            return

        with c4:
            st.download_button(
                label="Export Filtered CSV",
                data=dataframe_to_csv_text(filtered),
                file_name="sentinelguard_prediction_audit.csv",
                mime="text/csv",
                width="stretch",
                disabled=filtered.empty,
            )

        if filtered.empty:
            st.info("No prediction records match the current SQL filters (or no predictions have been logged yet).")
        else:
            high_cnt = int((filtered["Risk_Level"] == "HIGH RISK").sum())
            med_cnt = int((filtered["Risk_Level"] == "MEDIUM RISK").sum())
            vol_sum = float(filtered["Amount"].sum())
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                render_kpi_card("Matching Records", f"{len(filtered):,}", accent_color=PALETTE["navy"])
            with s2:
                render_kpi_card("High Risk", f"{high_cnt:,}", accent_color=PALETTE["high_bar"])
            with s3:
                render_kpi_card("Medium Risk", f"{med_cnt:,}", accent_color=PALETTE["med_bar"])
            with s4:
                render_kpi_card("Filtered Volume", f"${vol_sum:,.2f}", accent_color=PALETTE["low_bar"])

            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            st.dataframe(filtered, width="stretch", hide_index=True)

    with tab_batch:
        b1, b2, b3 = st.columns([2.2, 1.5, 1], vertical_alignment="bottom")
        with b1:
            batch_query = st.text_input(
                "Search Filename or Batch ID",
                placeholder="sample_transactions.csv or BATCH-...",
                key="sg_audit_batch_search",
            ).strip()
        with b2:
            batch_statuses = st.multiselect(
                "Processing Status",
                options=["COMPLETED", "PARTIAL", "FAILED"],
                default=["COMPLETED", "PARTIAL", "FAILED"],
                key="sg_audit_batch_status_filter",
            )

        try:
            filtered_batches = fetch_batch_history(search=batch_query, statuses=batch_statuses)
        except DatabaseError as exc:
            st.error(f"Failed to query batch history: {exc}")
            return

        with b3:
            st.download_button(
                label="Export Batch Log CSV",
                data=dataframe_to_csv_text(filtered_batches),
                file_name="sentinelguard_batch_audit.csv",
                mime="text/csv",
                width="stretch",
                disabled=filtered_batches.empty,
            )

        if filtered_batches.empty:
            st.info("No batch execution logs match the current SQL filters.")
        else:
            st.dataframe(filtered_batches, width="stretch", hide_index=True)
