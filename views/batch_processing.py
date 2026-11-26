"""Batch Transaction Processing page powered by ETL, PSI drift checks, and SHAP drill-down."""

import pandas as pd
import streamlit as st

from components.cards import render_artifact_diagnostics, render_kpi_card, render_page_header
from components.charts import (
    plot_batch_drift_bars,
    plot_probability_histogram,
    plot_shap_contributions,
    render_chart,
)
from components.styles import PALETTE
from pipeline.config import FEATURE_COLUMNS
from pipeline.etl import ETLReport, extract_csv, run_batch_etl
from services.drift_service import analyze_batch_drift
from services.explainability_service import explain_single_prediction
from services.inference_service import ArtifactBundle, InferenceError
from services.report_service import build_etl_stage_summary, dataframe_to_csv_text
from utils.sample_data import generate_demo_batch_csv, generate_sample_csv

LAST_ETL_REPORT_KEY = "sg_last_batch_etl_report"
MAX_STYLED_ROWS = 500


def _highlight_risk_row(row: pd.Series) -> list[str]:
    """Highlight medium- and high-risk rows in the scored preview table."""
    risk = row.get("Risk_Level", "")
    if risk == "HIGH RISK":
        return ["background-color: #FEE2E2; color: #991B1B; font-weight: 600;"] * len(row)
    if risk == "MEDIUM RISK":
        return ["background-color: #FEF3C7; color: #92400E;"] * len(row)
    return [""] * len(row)


def render_batch_processing(bundle: ArtifactBundle) -> None:
    """Render Batch CSV Scanner backed by Extract, Transform, Load, Drift, and SHAP drill-down."""
    render_page_header(
        section="Fraud Detection",
        title="Batch Transaction Processing",
        subtitle="Execute structured Extract–Transform–Load (ETL) ingestion, schema validation, PSI drift monitoring, and SQL audit loading.",
    )
    render_artifact_diagnostics(bundle)

    top_left, top_mid, top_right = st.columns([2.2, 1.1, 1.1])
    with top_left:
        with st.expander("Expected CSV Format & ETL Quality Rules", expanded=False):
            st.markdown(
                f"""
                - **Required Columns ({len(FEATURE_COLUMNS)}):** `V1` through `V28` (numeric PCA features) and `Amount` (non-negative finite numeric).
                - **Optional Columns:** `Transaction_ID`, `Time`, `Class` (`Time` and `Class` are excluded from model inference).
                - **Extract Checks:** Verifies `.csv` format, non-empty payload, readable UTF-8/Latin-1 structure, and required schema headers.
                - **Transform Checks:** Separately isolates missing values, non-numeric entries, negative amounts, invalid IDs, and duplicate rows (`BTX-<SHA256[:10]>` derived when IDs are absent).
                - **Load & Monitor Stage:** Persists batch metadata, valid transactions, and predictions to SQLite (`sentinelguard.db`), computes PSI feature drift, and exports CSV audit reports.
                """
            )
    with top_mid:
        sample_df = generate_sample_csv()
        st.download_button(
            label="Download Sample CSV",
            data=dataframe_to_csv_text(sample_df),
            file_name="sample_transactions.csv",
            mime="text/csv",
            width="stretch",
        )
    with top_right:
        if st.button("Run Built-in Demo Batch", width="stretch"):
            demo_df = generate_demo_batch_csv(include_dirty_rows=True)
            demo_bytes = dataframe_to_csv_text(demo_df).encode("utf-8")
            st.session_state[LAST_ETL_REPORT_KEY] = run_batch_etl(
                demo_bytes,
                "demo_mixed_batch.csv",
                bundle,
            )

    uploaded_file = st.file_uploader("Upload Transaction Batch (CSV)", type=["csv"])
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        extract_preview = extract_csv(raw_bytes, uploaded_file.name)

        if extract_preview.errors:
            for err in extract_preview.errors:
                st.error(err)
            if st.button("Log Failed Batch Attempt & Clear", width="stretch"):
                report = run_batch_etl(raw_bytes, uploaded_file.name, bundle)
                st.session_state[LAST_ETL_REPORT_KEY] = report
            return

        st.write(
            f"**Extracted `{extract_preview.filename}`** — {extract_preview.total_rows:,} rows, "
            f"{len(extract_preview.columns_found)} columns (SHA-256: `{extract_preview.file_sha256[:12]}`)."
        )
        if extract_preview.unexpected_columns:
            st.info("Unexpected columns ignored by model input: " + ", ".join(extract_preview.unexpected_columns))

        with st.expander("Preview Extracted Records (First 5 Rows)", expanded=False):
            st.dataframe(extract_preview.raw_df.head(5), width="stretch", hide_index=True)

        if st.button("Run Batch ETL & Fraud Scan", type="primary", width="stretch"):
            try:
                report = run_batch_etl(raw_bytes, uploaded_file.name, bundle)
                st.session_state[LAST_ETL_REPORT_KEY] = report
            except (InferenceError, ValueError) as exc:
                st.error(f"Batch ETL failed: {exc}")
                return

    report: ETLReport | None = st.session_state.get(LAST_ETL_REPORT_KEY)
    if report is None:
        return

    st.divider()
    st.subheader(f"Batch ETL Execution Summary — {report.batch_id} ({report.status})")

    stage_df = build_etl_stage_summary(report)
    st.dataframe(stage_df, width="stretch", hide_index=True)

    if report.transform:
        st.caption(f"Transaction ID Strategy: {report.transform.id_generation_method}")

    if report.load and report.load.db_error:
        st.warning(f"ETL scoring succeeded, but SQLite logging returned an error: {report.load.db_error}")

    if report.status == "FAILED" and report.transform is None:
        for err in report.extract.errors:
            st.error(err)
        return

    transform = report.transform
    load = report.load
    assert transform is not None and load is not None

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Uploaded Records", f"{report.extract.total_rows:,}")
    with k2:
        render_kpi_card("Valid Scored", f"{transform.valid_count:,}", accent_color=PALETTE["low_bar"])
    with k3:
        render_kpi_card(
            "Rejected Records",
            f"{transform.rejected_count:,}",
            note=f"Dups: {transform.duplicate_count} | Nulls: {transform.missing_value_rows}",
            accent_color=PALETTE["med_bar"] if transform.rejected_count > 0 else PALETTE["border"],
        )
    with k4:
        render_kpi_card(
            "Flagged High Risk",
            f"{load.flagged_high_risk:,}",
            note=f"{load.medium_risk:,} Med · {load.fraud_rate_pct:.2f}% High",
            accent_color=PALETTE["high_bar"],
        )
    with k5:
        render_kpi_card(
            "Capital at Risk",
            f"${load.capital_at_risk:,.2f}",
            note=f"Total volume: ${load.total_volume:,.2f}",
            accent_color=PALETTE["navy"],
        )

    if not load.scored_df.empty:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        tab_scored, tab_drift, tab_drill = st.tabs(
            [
                "Scored Transactions",
                "Distribution & Data Drift (PSI)",
                "Row-Level SHAP Drill-Down",
            ]
        )

        with tab_scored:
            f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1], vertical_alignment="bottom")
            with f_col1:
                search_query = st.text_input(
                    "Search by Transaction ID",
                    placeholder="e.g. BTX-...",
                    key="sg_batch_search",
                ).strip()
            with f_col2:
                risk_filter = st.multiselect(
                    "Filter by Risk Level",
                    options=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
                    default=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
                    key="sg_batch_risk_filter",
                )
            with f_col3:
                st.download_button(
                    label="Export Scored CSV",
                    data=load.scored_report_csv,
                    file_name=f"{report.batch_id}_scored_report.csv",
                    mime="text/csv",
                    width="stretch",
                )

            filtered_df = load.scored_df[load.scored_df["Risk_Level"].isin(risk_filter)].copy()
            if search_query:
                filtered_df = filtered_df[
                    filtered_df["Transaction_ID"].astype(str).str.contains(search_query, case=False, na=False)
                ]

            ordered_df = filtered_df.sort_values(by="Fraud_Probability (%)", ascending=False)
            if ordered_df.empty:
                st.info("No scored records match the selected risk or Transaction ID filters.")
            elif len(ordered_df) <= MAX_STYLED_ROWS:
                st.caption(f"Showing {len(ordered_df):,} of {len(load.scored_df):,} valid scored records.")
                st.dataframe(ordered_df.style.apply(_highlight_risk_row, axis=1), width="stretch", hide_index=True)
            else:
                st.caption(
                    f"Showing top {MAX_STYLED_ROWS:,} highest-risk matches out of {len(ordered_df):,} filtered rows "
                    "(download Scored CSV for complete export)."
                )
                st.dataframe(
                    ordered_df.head(MAX_STYLED_ROWS).style.apply(_highlight_risk_row, axis=1),
                    width="stretch",
                    hide_index=True,
                )

        with tab_drift:
            drift = analyze_batch_drift(
                transform.valid_raw_df,
                batch_fraud_rate_pct=load.fraud_rate_pct,
            )
            dist_col, drift_col = st.columns([1, 1.15])
            with dist_col:
                render_chart(
                    plot_probability_histogram(
                        load.scored_df["Fraud_Probability (%)"],
                        title="Batch Fraud Probability Distribution (%)",
                    )
                )
            with drift_col:
                if not drift.baseline_available:
                    st.info(drift.note or "Reference training baseline unavailable.")
                else:
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Overall Drift", drift.overall_status)
                    d2.metric("Max PSI", f"{drift.max_psi:.3f}")
                    d3.metric(
                        "Alert Rate vs Baseline",
                        f"{drift.batch_fraud_rate_pct:.2f}%",
                        delta=f"{drift.batch_fraud_rate_pct - drift.baseline_fraud_rate_pct:+.2f} pp",
                    )
                    render_chart(plot_batch_drift_bars(drift.feature_drift_df))

            if drift.baseline_available:
                if drift.note:
                    st.caption(drift.note)
                with st.expander("Full Feature-Level Drift Metrics (29 Model Features)", expanded=False):
                    st.dataframe(drift.feature_drift_df, width="stretch", hide_index=True)

        with tab_drill:
            sorted_ids = (
                load.scored_df.sort_values(by="Fraud_Probability (%)", ascending=False)["Transaction_ID"]
                .astype(str)
                .tolist()
            )
            chosen_tx = st.selectbox(
                "Select Scored Transaction to Explain",
                options=sorted_ids,
                key="sg_batch_shap_tx",
            )
            tx_row = load.scored_df.loc[load.scored_df["Transaction_ID"].astype(str) == chosen_tx].iloc[0]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Amount", f"${float(tx_row['Amount']):,.2f}")
            s2.metric("Fraud Probability", f"{float(tx_row['Fraud_Probability (%)']):.2f}%")
            s3.metric("Risk Tier", str(tx_row["Risk_Level"]))
            s4.metric("Decision", str(tx_row["Decision"]))

            tx_payload = {col: float(tx_row[col]) for col in FEATURE_COLUMNS}
            with st.spinner("Computing SHAP feature attributions for selected batch record..."):
                explanation = explain_single_prediction(tx_payload, bundle, top_k=10)
            if explanation.top_contributions:
                render_chart(plot_shap_contributions(explanation))
                st.caption(explanation.note)
            else:
                st.info(explanation.note)

    if not transform.rejected_df.empty:
        with st.expander(f"Rejected Records Report ({transform.rejected_count:,} rows)", expanded=load.scored_df.empty):
            st.download_button(
                label="Download Rejected Records CSV",
                data=load.rejected_report_csv,
                file_name=f"{report.batch_id}_rejected_records.csv",
                mime="text/csv",
            )
            st.dataframe(transform.rejected_df, width="stretch", hide_index=True)
