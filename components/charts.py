"""Professional Plotly visualizations for SentinelGuard analytics, explainability, and drift."""

from typing import TYPE_CHECKING, Dict, Optional
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from components.styles import PALETTE

if TYPE_CHECKING:
    from services.explainability_service import LocalExplanation

PLOTLY_CONFIG = {"displayModeBar": False}


def render_chart(fig: go.Figure, key: Optional[str] = None) -> None:
    """Render a Plotly figure in Streamlit with uniform stretch sizing and clean modebar."""
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)


def _apply_fintech_layout(
    fig: go.Figure,
    title: str,
    height: int = 330,
    xaxis_title: str = "",
    yaxis_title: str = "",
    has_legend: bool = False,
    legend_y: float = -0.22,
    bottom_margin: Optional[int] = None,
    right_margin: int = 20,
) -> go.Figure:
    """Apply uniform clean typography, gridlines, and non-overlapping margins across Plotly charts."""
    b_margin = bottom_margin if bottom_margin is not None else (76 if has_legend else 40)
    layout_kwargs: Dict[str, object] = dict(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=14, color=PALETTE["navy"]),
        ),
        height=height,
        margin=dict(l=20, r=right_margin, t=52, b=b_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="sans-serif", size=12, color=PALETTE["charcoal"]),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            automargin=True,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            automargin=True,
        ),
        showlegend=has_legend,
    )
    if has_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        )
    fig.update_layout(**layout_kwargs)
    return fig


def plot_probability_gauge(probability: float) -> go.Figure:
    """Render a clean thresholded fraud probability gauge."""
    pct = round(min(max(probability, 0.0), 1.0) * 100.0, 2)
    bar_color = (
        PALETTE["high_bar"]
        if pct > 50.0
        else PALETTE["med_bar"]
        if pct > 20.0
        else PALETTE["low_bar"]
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 30, "color": PALETTE["navy"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["muted"]},
                "bar": {"color": bar_color, "thickness": 0.35},
                "bgcolor": "#F1F5F9",
                "borderwidth": 1,
                "bordercolor": PALETTE["border"],
                "steps": [
                    {"range": [0, 20], "color": "#F0FDF4"},
                    {"range": [20, 50], "color": "#FFFBEB"},
                    {"range": [50, 100], "color": "#FEF2F2"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["navy"], "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["charcoal"]),
    )
    return fig


def plot_shap_contributions(explanation: "LocalExplanation") -> go.Figure:
    """Render horizontal bar chart of genuine SHAP (or exact tree-path) feature contributions."""
    ordered = list(reversed(explanation.top_contributions))
    labels = [f"{item.feature} ({item.raw_value:.2f})" for item in ordered]
    values = [item.contribution for item in ordered]
    colors = [
        PALETTE["high_bar"] if val > 0 else PALETTE["low_bar"]
        for val in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.5f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=PALETTE["muted"])
    return _apply_fintech_layout(
        fig,
        title=f"{explanation.method_name} — Top Drivers",
        height=350,
        xaxis_title="Probability Contribution (+ Fraud, − Legitimate)",
        right_margin=56,
    )


def plot_amount_distribution_by_risk(recent_df: pd.DataFrame) -> go.Figure:
    """Render transaction amount distribution across Low, Medium, and High risk tiers."""
    categories = [
        ("LOW RISK", PALETTE["low_bar"]),
        ("MEDIUM RISK", PALETTE["med_bar"]),
        ("HIGH RISK", PALETTE["high_bar"]),
    ]
    fig = go.Figure()
    for risk_label, color in categories:
        subset = recent_df.loc[recent_df["Risk_Level"] == risk_label, "Amount"]
        if not subset.empty:
            fig.add_trace(
                go.Box(
                    y=subset,
                    name=risk_label,
                    marker_color=color,
                    boxmean=True,
                )
            )
    return _apply_fintech_layout(
        fig,
        title="Amount Distribution by Risk Tier",
        height=350,
        yaxis_title="Transaction Amount ($)",
        has_legend=True,
        legend_y=-0.18,
        bottom_margin=72,
    )


def plot_probability_histogram(probs_pct: pd.Series, title: str = "Fraud Probability Distribution") -> go.Figure:
    """Render fraud probability histogram with policy threshold markers at 20% and 50%."""
    fig = go.Figure(
        go.Histogram(
            x=probs_pct,
            nbinsx=20,
            marker_color=PALETTE["navy"],
            opacity=0.85,
            hovertemplate="Probability bin: %{x}%<br>Count: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=20.0, line_width=1.5, line_dash="dash", line_color=PALETTE["med_bar"])
    fig.add_vline(x=50.0, line_width=1.5, line_dash="dash", line_color=PALETTE["high_bar"])
    fig = _apply_fintech_layout(
        fig,
        title=title,
        height=340,
        xaxis_title="Fraud Probability (%)",
        yaxis_title="Transactions",
        bottom_margin=52,
    )
    fig.update_xaxes(range=[-2, 102])
    return fig


def plot_source_risk_breakdown(source_df: pd.DataFrame) -> go.Figure:
    """Render Single vs Batch transaction counts stacked by risk classification."""
    sources = ["Single", "Batch"]
    tiers = [
        ("LOW RISK", PALETTE["low_bar"]),
        ("MEDIUM RISK", PALETTE["med_bar"]),
        ("HIGH RISK", PALETTE["high_bar"]),
    ]
    lookup = {
        (row["Source"], row["Risk_Level"]): int(row["Transaction_Count"])
        for _, row in source_df.iterrows()
    }
    fig = go.Figure()
    for tier_name, color in tiers:
        counts = [lookup.get((src, tier_name), 0) for src in sources]
        fig.add_trace(
            go.Bar(
                name=tier_name,
                x=sources,
                y=counts,
                marker_color=color,
                text=counts,
                textposition="auto",
            )
        )
    fig.update_layout(barmode="stack")
    return _apply_fintech_layout(
        fig,
        title="Volume by Ingestion Channel (Single vs Batch)",
        height=340,
        yaxis_title="Predictions",
        has_legend=True,
        legend_y=-0.18,
        bottom_margin=72,
    )


def plot_batch_processing_summary(batch_df: pd.DataFrame) -> go.Figure:
    """Render batch-wise valid, rejected, and flagged transaction counts."""
    ordered = batch_df.iloc[::-1].tail(10).reset_index(drop=True)
    labels = [
        f"#{idx + 1} ({row['Batch_ID'][-6:]})"
        for idx, row in ordered.iterrows()
    ]
    custom_files = ordered["Filename"].astype(str).tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Approved / 2FA",
            x=labels,
            y=(ordered["Valid_Records"] - ordered["Flagged_Fraud"]).clip(lower=0),
            customdata=custom_files,
            marker_color=PALETTE["navy"],
            hovertemplate="<b>%{customdata}</b> (%{x})<br>Approved / 2FA: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="High Risk",
            x=labels,
            y=ordered["Flagged_Fraud"],
            customdata=custom_files,
            marker_color=PALETTE["high_bar"],
            hovertemplate="<b>%{customdata}</b> (%{x})<br>High Risk: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Rejected",
            x=labels,
            y=ordered["Rejected_Records"],
            customdata=custom_files,
            marker_color=PALETTE["med_bar"],
            hovertemplate="<b>%{customdata}</b> (%{x})<br>Rejected (ETL): %{y}<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")
    return _apply_fintech_layout(
        fig,
        title="Batch Outcomes (Last 10 Runs)",
        height=360,
        yaxis_title="Records",
        has_legend=True,
        legend_y=-0.22,
        bottom_margin=86,
    )


def plot_batch_drift_bars(drift_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Render top feature PSI scores against operational stability thresholds."""
    subset = drift_df.head(top_n).iloc[::-1]
    colors = [
        PALETTE["high_bar"]
        if status == "Significant Drift"
        else PALETTE["med_bar"]
        if status == "Moderate Shift"
        else PALETTE["low_bar"]
        for status in subset["Status"]
    ]
    fig = go.Figure(
        go.Bar(
            x=subset["PSI"],
            y=subset["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:.3f}" for val in subset["PSI"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>PSI: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.10, line_width=1.4, line_dash="dash", line_color=PALETTE["med_bar"])
    fig.add_vline(x=0.25, line_width=1.4, line_dash="dash", line_color=PALETTE["high_bar"])
    return _apply_fintech_layout(
        fig,
        title=f"Population Stability Index (Top {len(subset)} Features)",
        height=350,
        xaxis_title="PSI (< 0.10 Stable · 0.10–0.25 Moderate · ≥ 0.25 Drift)",
        bottom_margin=52,
        right_margin=52,
    )


def plot_global_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str = "Random Forest",
) -> go.Figure:
    """Render horizontal bar chart of actual trained model feature importances."""
    ordered = importance_df.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=ordered["Share (%)"],
            y=ordered["Feature"],
            orientation="h",
            marker_color=PALETTE["navy"],
            text=[f"{v:.2f}%" for v in ordered["Share (%)"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    return _apply_fintech_layout(
        fig,
        title=f"Trained {model_name} Global Feature Importance",
        height=390,
        xaxis_title="Relative Split Importance (%)",
        bottom_margin=52,
        right_margin=52,
    )


def plot_risk_distribution(risk_counts: Dict[str, int]) -> go.Figure:
    """Render transaction count distribution across Low, Medium, and High risk tiers."""
    categories = ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
    counts = [int(risk_counts.get(cat, 0)) for cat in categories]
    colors = [PALETTE["low_bar"], PALETTE["med_bar"], PALETTE["high_bar"]]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=counts,
            marker_color=colors,
            text=counts,
            textposition="auto",
        )
    )
    return _apply_fintech_layout(
        fig,
        title="Transactions by Risk Classification",
        height=330,
        yaxis_title="Transaction Count",
    )


def plot_volume_by_risk(df: pd.DataFrame) -> go.Figure:
    """Render total dollar transaction volume grouped by risk tier."""
    categories = ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
    if df.empty:
        grouped = {}
    elif "Total_Amount" in df.columns:
        grouped = dict(zip(df["Risk_Level"], df["Total_Amount"]))
    else:
        grouped = df.groupby("Risk_Level")["Amount"].sum().to_dict()
    volumes = [round(float(grouped.get(cat, 0.0)), 2) for cat in categories]
    colors = [PALETTE["low_bar"], PALETTE["med_bar"], PALETTE["high_bar"]]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=volumes,
            marker_color=colors,
            text=[f"${v:,.2f}" for v in volumes],
            textposition="auto",
        )
    )
    return _apply_fintech_layout(
        fig,
        title="Transaction Volume ($) by Risk Tier",
        height=330,
        yaxis_title="Amount ($)",
    )


def plot_model_benchmark(benchmark_df: pd.DataFrame) -> go.Figure:
    """Render grouped comparison chart across evaluated models."""
    metrics = [col for col in ("Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC") if col in benchmark_df.columns]
    colors = [PALETTE["navy"], PALETTE["slate"], "#94A3B8", "#CBD5E1"]

    fig = go.Figure()
    for idx, (_, row) in enumerate(benchmark_df.iterrows()):
        fig.add_trace(
            go.Bar(
                name=row["Model"],
                x=metrics,
                y=[row[m] for m in metrics],
                marker_color=colors[idx % len(colors)],
                text=[f"{row[m]:.3f}" for m in metrics],
                textposition="outside",
                cliponaxis=False,
            )
        )

    fig.update_layout(barmode="group")
    fig = _apply_fintech_layout(
        fig,
        title="Leakage-Free Test-Set Model Comparison",
        height=400,
        yaxis_title="Score (0.0 – 1.0)",
        has_legend=True,
        legend_y=-0.16,
        bottom_margin=72,
    )
    fig.update_yaxes(range=[0.6, 1.08])
    return fig


def plot_confusion_matrix(
    cm: Dict[str, int],
    model_name: str,
    threshold: Optional[float] = None,
) -> go.Figure:
    """Render a clean 2x2 confusion matrix heatmap from real test-split counts."""
    tn = int(cm["tn"])
    fp = int(cm["fp"])
    fn = int(cm["fn"])
    tp = int(cm["tp"])

    z = [[tn, fp], [fn, tp]]
    labels = [
        [f"TN: {tn:,}", f"FP: {fp:,}"],
        [f"FN: {fn:,}", f"TP: {tp:,}"],
    ]
    thresh_suffix = f" (t={threshold:.2f})" if threshold is not None else ""

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Legitimate (0)", "Predicted Fraud (1)"],
            y=["Actual Legitimate (0)", "Actual Fraud (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 13, "color": PALETTE["navy"]},
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#CBD5E1"], [1.0, "#64748B"]],
            showscale=False,
        )
    )
    fig = _apply_fintech_layout(
        fig,
        title=f"Confusion Matrix — {model_name}{thresh_suffix}",
        height=330,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_threshold_tradeoff(
    curve_df: pd.DataFrame,
    selected_threshold: float,
    model_name: str,
) -> go.Figure:
    """Plot measured Precision, Recall, and F1-Score across decision thresholds."""
    fig = go.Figure()
    series_cfg = [
        ("precision", "Precision", PALETTE["low_bar"]),
        ("recall", "Recall", PALETTE["high_bar"]),
        ("f1_score", "F1-Score", PALETTE["navy"]),
    ]
    for col, label, color in series_cfg:
        fig.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.2),
            )
        )

    fig.add_vline(
        x=selected_threshold,
        line_width=1.5,
        line_dash="dash",
        line_color=PALETTE["med_bar"],
    )
    fig = _apply_fintech_layout(
        fig,
        title=f"Threshold Tradeoff — {model_name}",
        height=365,
        xaxis_title="Decision Probability Threshold",
        yaxis_title="Score (0.0 – 1.0)",
        has_legend=True,
        legend_y=-0.28,
        bottom_margin=92,
    )
    fig.update_yaxes(range=[0.0, 1.05])
    return fig


def plot_roc_pr_curves(
    curve_df: pd.DataFrame,
    roc_auc: float,
    pr_auc: float,
    selected_threshold: float,
    model_name: str,
) -> go.Figure:
    """Render measured ROC (TPR vs FPR) and Precision–Recall operating curves."""
    ordered = curve_df.sort_values(by="threshold", ascending=True).copy()
    ordered["fpr"] = ordered["fp"] / (ordered["fp"] + ordered["tn"]).clip(lower=1)

    roc_ordered = ordered.sort_values(by="fpr", ascending=True)
    pr_ordered = ordered.sort_values(by="recall", ascending=True)
    selected_row = ordered.loc[ordered["threshold"] == selected_threshold].iloc[0]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"ROC Operating Curve (AUC = {roc_auc:.4f})",
            f"Precision–Recall Curve (AP = {pr_auc:.4f})",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(
            x=roc_ordered["fpr"],
            y=roc_ordered["recall"],
            mode="lines+markers",
            name="ROC Curve",
            line=dict(color=PALETTE["navy"], width=2.2),
            text=[f"t={t:.2f}" for t in roc_ordered["threshold"]],
            hovertemplate="FPR: %{x:.5f}<br>Recall (TPR): %{y:.3f}<br>%{text}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(selected_row["fpr"])],
            y=[float(selected_row["recall"])],
            mode="markers",
            name=f"Selected (t={selected_threshold:.2f})",
            marker=dict(color=PALETTE["med_bar"], size=10, symbol="diamond"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=pr_ordered["recall"],
            y=pr_ordered["precision"],
            mode="lines+markers",
            name="PR Curve",
            line=dict(color=PALETTE["low_bar"], width=2.2),
            text=[f"t={t:.2f}" for t in pr_ordered["threshold"]],
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<br>%{text}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(selected_row["recall"])],
            y=[float(selected_row["precision"])],
            mode="markers",
            name="Selected Point",
            marker=dict(color=PALETTE["med_bar"], size=10, symbol="diamond"),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text=f"Measured Operating Curves (0.05–0.95 Grid) — {model_name}",
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=14, color=PALETTE["navy"]),
        ),
        height=360,
        margin=dict(l=20, r=20, t=78, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="sans-serif", size=12, color=PALETTE["charcoal"]),
        showlegend=False,
    )
    fig.update_xaxes(title_text="False Positive Rate (FPR)", gridcolor=PALETTE["border"], automargin=True, row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[0.0, 1.05], gridcolor=PALETTE["border"], automargin=True, row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0.0, 1.05], gridcolor=PALETTE["border"], automargin=True, row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0.0, 1.05], gridcolor=PALETTE["border"], automargin=True, row=1, col=2)
    return fig
