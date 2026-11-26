"""Model Performance page backed by real leakage-free test-split evaluation artifacts."""

import pandas as pd
import streamlit as st

from components.cards import render_kpi_card, render_page_header
from components.charts import (
    plot_confusion_matrix,
    plot_global_feature_importance,
    plot_model_benchmark,
    plot_roc_pr_curves,
    plot_threshold_tradeoff,
    render_chart,
)
from components.styles import PALETTE
from services.explainability_service import get_active_classifier_name, get_global_feature_importance
from services.inference_service import ArtifactBundle, load_evaluation_metrics


def render_model_performance(bundle: ArtifactBundle) -> None:
    """Render real test-split model metrics, dynamic threshold confusion matrix, curves, and cost simulator."""
    render_page_header(
        section="Analytics",
        title="Model Performance & Benchmarking",
        subtitle="Leakage-free evaluation across candidate architectures on the stratified unseen 20% test split.",
    )

    report, load_err = load_evaluation_metrics()
    if report is None:
        st.error(
            f"Evaluation report unavailable ({load_err}). "
            "Run `python train_models.py` to train the Scikit-learn Pipeline and generate verified metrics."
        )
        return

    selected = report["selected_metrics"]
    ds = report["dataset_summary"]
    sa = report["scaler_audit"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{selected['accuracy']:.4f}", note=selected["model"], accent_color=PALETTE["navy"])
    with k2:
        render_kpi_card("Precision", f"{selected['precision']:.4f}", note="Low false-alarm rate", accent_color=PALETTE["low_bar"])
    with k3:
        render_kpi_card("Recall", f"{selected['recall']:.4f}", note="Test-set catch rate", accent_color=PALETTE["med_bar"])
    with k4:
        render_kpi_card("F1-Score", f"{selected['f1_score']:.4f}", note="Primary selection metric", accent_color=PALETTE["navy"])
    with k5:
        render_kpi_card(
            "ROC-AUC",
            f"{selected['roc_auc']:.4f}",
            note=f"PR-AUC: {selected['pr_auc']:.4f}",
            accent_color=PALETTE["slate"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    with st.expander("Leakage-Free Preprocessing & Split Audit", expanded=False):
        st.markdown(
            f"""
            - **Pipeline Methodology:** {report['preprocessing_summary']}
            - **Dataset Deduplication:** {ds['raw_rows']:,} raw rows → {ds['duplicates_removed']:,} exact duplicates removed → **{ds['clean_rows']:,} clean rows** ({ds['clean_fraud_rows']:,} fraud, {ds['clean_fraud_rate_pct']:.3f}%).
            - **Stratified Split (`random_state={ds['random_state']}`):** {ds['train_rows']:,} training rows ({ds['train_fraud_rows']:,} fraud) / **{ds['test_rows']:,} test rows** ({ds['test_fraud_rows']:,} fraud).
            - **Training-Only `StandardScaler` (`Amount`):** Fitted exclusively on `X_train` (`mean = {sa['train_only_amount_mean']:.4f}`, `std = {sa['train_only_amount_std']:.4f}` vs. leaked full-dataset `mean = {sa['full_clean_amount_mean_if_leaked']:.4f}`, `std = {sa['full_clean_amount_std_if_leaked']:.4f}`).
            - **TensorFlow Status:** {report['tensorflow_status']}
            - **Active Runtime Artifact:** `{bundle.model_label}` (evaluated `{report['generated_at_utc']}`)
            """
        )

    comparison_df = pd.DataFrame(
        [
            {
                "Model": m["model"],
                "Paradigm": m["paradigm"],
                "Accuracy": round(m["accuracy"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "F1-Score": round(m["f1_score"], 4),
                "ROC-AUC": round(m["roc_auc"], 4),
                "PR-AUC": round(m["pr_auc"], 4),
                "Train (s)": m["train_seconds"],
            }
            for m in report["models"]
        ]
    )

    st.subheader("Multi-Model Benchmark Comparison")
    st.dataframe(
        comparison_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
            color="#DCFCE7",
        ),
        width="stretch",
        hide_index=True,
    )
    render_chart(plot_model_benchmark(comparison_df))

    st.divider()
    model_names = [m["model"] for m in report["models"]]
    default_idx = model_names.index(report["selected_model"]) if report["selected_model"] in model_names else 0
    chosen_name = st.selectbox("Inspect Model Confusion Matrix & Threshold Tradeoff", model_names, index=default_idx)
    chosen_model = next(m for m in report["models"] if m["model"] == chosen_name)

    curve_df = pd.DataFrame(chosen_model["threshold_curve"])
    available_thresholds = [float(t) for t in curve_df["threshold"].tolist()]
    best_f1_row = curve_df.loc[curve_df["f1_score"].idxmax()]

    selected_thresh = st.select_slider(
        "Evaluate Measured Decision Threshold",
        options=available_thresholds,
        value=0.50 if 0.50 in available_thresholds else available_thresholds[len(available_thresholds) // 2],
    )
    point = curve_df.loc[curve_df["threshold"] == selected_thresh].iloc[0]
    live_cm = {
        "tn": int(point["tn"]),
        "fp": int(point["fp"]),
        "fn": int(point["fn"]),
        "tp": int(point["tp"]),
    }

    col_cm, col_thresh = st.columns([1, 1.3])
    with col_cm:
        render_chart(plot_confusion_matrix(live_cm, chosen_name, threshold=selected_thresh))
        st.caption(
            f"At threshold {selected_thresh:.2f} on {ds['test_rows']:,} test transactions: "
            f"{live_cm['tp']:,} caught frauds (TP), {live_cm['fn']:,} missed frauds (FN), {live_cm['fp']:,} false alarms (FP)."
        )

    with col_thresh:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Precision", f"{point['precision'] * 100:.1f}%")
        t2.metric("Recall", f"{point['recall'] * 100:.1f}%")
        t3.metric("F1-Score", f"{point['f1_score']:.4f}")
        t4.metric("False Alarms (FP)", f"{live_cm['fp']:,}")

        render_chart(plot_threshold_tradeoff(curve_df, selected_thresh, chosen_name))
        st.caption(
            f"Max-F1 operating point on measured grid: threshold **{best_f1_row['threshold']:.2f}** "
            f"(F1={best_f1_row['f1_score']:.4f}, Precision={best_f1_row['precision'] * 100:.1f}%, "
            f"Recall={best_f1_row['recall'] * 100:.1f}%)."
        )

    render_chart(
        plot_roc_pr_curves(
            curve_df=curve_df,
            roc_auc=float(chosen_model["roc_auc"]),
            pr_auc=float(chosen_model["pr_auc"]),
            selected_threshold=selected_thresh,
            model_name=chosen_name,
        )
    )

    st.subheader("Asymmetric Cost-Benefit Threshold Simulator")
    cost_c1, cost_c2, cost_c3, cost_c4 = st.columns(4)
    with cost_c1:
        fn_cost = st.number_input("Avg Missed Fraud Loss (FN $)", min_value=1.0, value=150.0, step=10.0)
    with cost_c2:
        fp_cost = st.number_input("2FA / Review Friction Cost (FP $)", min_value=0.0, value=5.0, step=1.0)

    curve_df["total_cost"] = curve_df["fn"] * fn_cost + curve_df["fp"] * fp_cost
    opt_cost_row = curve_df.loc[curve_df["total_cost"].idxmin()]
    selected_cost = float(live_cm["fn"]) * fn_cost + float(live_cm["fp"]) * fp_cost
    no_ml_baseline_cost = float(live_cm["tp"] + live_cm["fn"]) * fn_cost
    net_savings = no_ml_baseline_cost - selected_cost

    with cost_c3:
        st.metric(
            f"Net Fraud Savings (t={selected_thresh:.2f})",
            f"${net_savings:,.0f}",
            delta=f"Total loss+friction: ${selected_cost:,.0f}",
        )
    with cost_c4:
        st.metric(
            "Cost-Optimal Threshold",
            f"{opt_cost_row['threshold']:.2f}",
            delta=f"Min cost: ${opt_cost_row['total_cost']:,.0f}",
        )

    st.divider()
    st.subheader("Global Model Feature Importance (Production Artifact)")
    importance_df = get_global_feature_importance(bundle, top_k=15)
    if importance_df.empty:
        st.caption("Feature importance unavailable because the active classifier does not expose split importances.")
    else:
        clf_name = get_active_classifier_name(bundle)
        imp_col1, imp_col2 = st.columns([1.4, 1])
        with imp_col1:
            render_chart(plot_global_feature_importance(importance_df, model_name=clf_name))
        with imp_col2:
            st.dataframe(importance_df, width="stretch", hide_index=True)

    st.subheader("Asymmetric Cost-Benefit Tradeoff Matrix")
    st.markdown(
        """
        | Outcome | Operational Meaning | Typical Business Impact |
        | :--- | :--- | :--- |
        | **True Positive (TP)** | Fraudulent transaction blocked | Prevented fraud loss and chargeback overhead |
        | **False Positive (FP)** | Legitimate customer challenged | Step-up 2FA verification friction |
        | **False Negative (FN)** | Fraudulent transaction missed | Direct capital loss and dispute penalties |
        | **True Negative (TN)** | Legitimate transaction approved | Frictionless checkout experience |
        """
    )
