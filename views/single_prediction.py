"""Single Transaction Analysis page with persistent state, validation, and SHAP explainability."""

from typing import Dict
import pandas as pd
import streamlit as st

from components.cards import (
    render_artifact_diagnostics,
    render_decision_callout,
    render_kpi_card,
    render_page_header,
    render_risk_badge,
)
from components.charts import plot_probability_gauge, plot_shap_contributions, render_chart
from components.styles import PALETTE
from database import DatabaseError, initialize_database
from database.repository import record_single_prediction_db
from pipeline.config import PCA_FEATURES, PRIMARY_DIAGNOSTIC_FEATURES
from services.explainability_service import explain_single_prediction
from services.inference_service import ArtifactBundle, InferenceError, score_single_transaction
from services.report_service import generate_single_audit_json
from utils.sample_data import SCENARIO_PRESETS
from utils.validators import validate_single_transaction

PRESET_KEY = "sg_single_preset"
INPUT_PREFIX = "sg_single_feat_"
LAST_SINGLE_RESULT_KEY = "sg_last_single_result"


def _initialize_single_inputs() -> None:
    """Seed widget session keys once from the default Custom Transaction preset."""
    if PRESET_KEY not in st.session_state:
        st.session_state[PRESET_KEY] = "Custom Transaction"
    defaults = SCENARIO_PRESETS[st.session_state[PRESET_KEY]]
    for key, val in defaults.items():
        widget_key = f"{INPUT_PREFIX}{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = float(val)


def _apply_preset_callback() -> None:
    """Synchronize all feature widget keys whenever the selected scenario preset changes."""
    selected = st.session_state[PRESET_KEY]
    preset_values = SCENARIO_PRESETS[selected]
    for key, val in preset_values.items():
        st.session_state[f"{INPUT_PREFIX}{key}"] = float(val)


def render_single_prediction(bundle: ArtifactBundle) -> None:
    """Render the Single Transaction Analysis form and real-time diagnostic panel."""
    render_page_header(
        section="Fraud Detection",
        title="Single Transaction Analysis",
        subtitle="Score an individual transaction payload, inspect its operational playbook, and view exact SHAP feature drivers.",
    )
    render_artifact_diagnostics(bundle)
    _initialize_single_inputs()

    st.selectbox(
        "Transaction Scenario Preset",
        options=list(SCENARIO_PRESETS.keys()),
        key=PRESET_KEY,
        on_change=_apply_preset_callback,
        help="Select a preset to populate realistic PCA feature vectors spanning Low, Medium (2FA), and High Risk.",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.number_input(
            "Transaction Amount ($)",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            key=f"{INPUT_PREFIX}Amount",
        )
        st.slider(
            "V14 (Primary Negative Indicator)",
            min_value=-20.0,
            max_value=10.0,
            step=0.1,
            key=f"{INPUT_PREFIX}V14",
            help="Strong negative values frequently correlate with illicit transaction patterns.",
        )
        st.slider(
            "V4 (Primary Positive Indicator)",
            min_value=-10.0,
            max_value=20.0,
            step=0.1,
            key=f"{INPUT_PREFIX}V4",
        )

    with col2:
        st.slider("V10", -20.0, 10.0, step=0.1, key=f"{INPUT_PREFIX}V10")
        st.slider("V12", -20.0, 10.0, step=0.1, key=f"{INPUT_PREFIX}V12")
        st.slider("V17", -20.0, 10.0, step=0.1, key=f"{INPUT_PREFIX}V17")

    with col3:
        st.slider("V11", -10.0, 20.0, step=0.1, key=f"{INPUT_PREFIX}V11")
        st.slider("V16", -15.0, 15.0, step=0.1, key=f"{INPUT_PREFIX}V16")
        st.slider("V3", -20.0, 10.0, step=0.1, key=f"{INPUT_PREFIX}V3")

    remaining_pca = [f for f in PCA_FEATURES if f not in PRIMARY_DIAGNOSTIC_FEATURES]
    with st.expander("Advanced PCA Components (V1 – V28)"):
        st.caption("Unspecified PCA dimensions default to 0.0 (centered near dataset mean).")
        adv_cols = st.columns(4)
        for idx, feat in enumerate(remaining_pca):
            with adv_cols[idx % 4]:
                st.number_input(
                    feat,
                    step=0.1,
                    format="%.2f",
                    key=f"{INPUT_PREFIX}{feat}",
                )

    persist_to_db = st.checkbox(
        "Log evaluation to SQLite audit store (`sentinelguard.db`)",
        value=True,
        key="sg_single_persist",
    )

    act_col1, act_col2 = st.columns([3, 1])
    with act_col1:
        analyze_clicked = st.button("Analyze Transaction Risk", type="primary", width="stretch")
    with act_col2:
        reset_clicked = st.button(
            "Reset to Preset",
            width="stretch",
            on_click=_apply_preset_callback,
        )

    if reset_clicked:
        st.session_state.pop(LAST_SINGLE_RESULT_KEY, None)

    if analyze_clicked:
        payload: Dict[str, float] = {
            feat: float(st.session_state[f"{INPUT_PREFIX}{feat}"])
            for feat in PCA_FEATURES
        }
        payload["Amount"] = float(st.session_state[f"{INPUT_PREFIX}Amount"])

        is_valid, validation_errors = validate_single_transaction(payload)
        if not is_valid:
            for err in validation_errors:
                st.error(err)
            return

        try:
            result = score_single_transaction(payload, bundle)
        except InferenceError as exc:
            st.error(f"Could not score transaction: {exc}")
            return

        mode_label = bundle.model_label if result.used_ml_model else "Heuristic Fallback"
        db_warning: str | None = None
        persisted = False
        if persist_to_db:
            try:
                initialize_database()
                record_single_prediction_db(
                    transaction_id=result.transaction_id,
                    features=payload,
                    fraud_probability=result.assessment.probability,
                    risk_level=result.assessment.risk_level,
                    decision=result.assessment.decision,
                    inference_mode=mode_label,
                )
                persisted = True
            except DatabaseError as exc:
                db_warning = str(exc)

        with st.spinner("Computing local feature attributions..."):
            explanation = explain_single_prediction(payload, bundle, top_k=10)

        st.session_state[LAST_SINGLE_RESULT_KEY] = {
            "payload": payload,
            "result": result,
            "explanation": explanation,
            "mode_label": mode_label,
            "persisted": persisted,
            "db_warning": db_warning,
        }

    saved = st.session_state.get(LAST_SINGLE_RESULT_KEY)
    if not saved:
        return

    payload = saved["payload"]
    result = saved["result"]
    explanation = saved["explanation"]
    mode_label = saved["mode_label"]

    if result.scaler_warning and bundle.is_ml_ready and bundle.pipeline is None:
        st.warning(result.scaler_warning)
    if saved.get("db_warning"):
        st.warning(f"Prediction scored, but SQLite audit logging failed: {saved['db_warning']}")

    st.divider()
    st.subheader("Diagnostic Risk Assessment")

    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card(
            "Transaction ID",
            result.transaction_id,
            note="Persisted to SQLite" if saved["persisted"] else "What-if evaluation (not logged)",
        )
    with m2:
        render_kpi_card(
            "Fraud Probability",
            f"{result.assessment.probability * 100:.2f}%",
            note=f"Scoring mode: {mode_label}",
            accent_color=PALETTE["navy"],
        )
    with m3:
        render_kpi_card(
            "Recommended Decision",
            result.assessment.decision,
            note=f"Scaled Amount: {result.scaled_amount:+.3f}",
        )

    res_col1, res_col2 = st.columns([1, 1.15])
    with res_col1:
        render_chart(plot_probability_gauge(result.assessment.probability))
        render_risk_badge(result.assessment.risk_level, result.assessment.badge_variant)
        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        render_decision_callout(result.assessment)

        audit_json = generate_single_audit_json(result, payload, explanation, mode_label)
        st.download_button(
            label="Export Single Audit Report (JSON)",
            data=audit_json,
            file_name=f"{result.transaction_id}_audit.json",
            mime="application/json",
            width="stretch",
        )

    with res_col2:
        if explanation.top_contributions:
            b1, b2, b3 = st.columns(3)
            b1.metric("Base Rate", f"{explanation.base_value * 100:.2f}%")
            b2.metric("Net SHAP Shift", f"{explanation.contribution_sum * 100:+.2f} pp")
            b3.metric("Predicted Score", f"{explanation.predicted_probability * 100:.2f}%")

            render_chart(plot_shap_contributions(explanation))
            st.caption(explanation.note)
            with st.expander("Feature Attribution Breakdown (Top 10 Drivers)", expanded=False):
                exp_df = pd.DataFrame(
                    [
                        {
                            "Feature": item.feature,
                            "Input Value": round(item.raw_value, 4),
                            "SHAP Contribution" if explanation.is_shap else "Contribution": round(item.contribution, 5),
                            "Direction": "Increases Fraud Risk" if item.contribution > 0 else "Lowers Fraud Risk",
                        }
                        for item in explanation.top_contributions
                    ]
                )
                st.dataframe(exp_df, width="stretch", hide_index=True)
        else:
            st.info(explanation.note)
