"""Global CSS styling for SentinelGuard's restrained fintech interface."""

import streamlit as st

PALETTE = {
    "navy": "#0F172A",
    "charcoal": "#1E293B",
    "slate": "#475569",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "surface": "#FFFFFF",
    "canvas": "#F8FAFC",
    "low_fg": "#15803D",
    "low_bg": "#DCFCE7",
    "low_bar": "#16A34A",
    "med_fg": "#B45309",
    "med_bg": "#FEF3C7",
    "med_bar": "#D97706",
    "high_fg": "#B91C1C",
    "high_bg": "#FEE2E2",
    "high_bar": "#DC2626",
}


def inject_global_styles() -> None:
    """Apply clean fintech typography, spacing, card surfaces, and risk pill styles."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.65rem;
                padding-bottom: 2.5rem;
                max-width: 1280px;
            }
            .sg-page-header {
                border-bottom: 1px solid #E2E8F0;
                padding-bottom: 0.85rem;
                margin-bottom: 1.4rem;
            }
            .sg-page-kicker {
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: #475569;
                margin-bottom: 0.25rem;
            }
            .sg-page-title {
                font-size: 1.75rem;
                font-weight: 700;
                color: #0F172A;
                line-height: 1.22;
                margin: 0;
            }
            .sg-page-subtitle {
                font-size: 0.94rem;
                color: #64748B;
                margin-top: 0.35rem;
                margin-bottom: 0;
            }
            .sg-page-subtitle code {
                background-color: #F1F5F9;
                color: #0F172A;
                padding: 0.1rem 0.35rem;
                border-radius: 4px;
                font-size: 0.85rem;
            }
            .sg-kpi-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 0.95rem 1.15rem;
                height: 100%;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
                transition: border-color 0.15s ease, box-shadow 0.15s ease;
            }
            .sg-kpi-card:hover {
                border-color: #CBD5E1;
                box-shadow: 0 4px 10px rgba(15, 23, 42, 0.05);
            }
            .sg-kpi-label {
                font-size: 0.74rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #64748B;
                margin-bottom: 0.35rem;
            }
            .sg-kpi-value {
                font-size: 1.6rem;
                font-weight: 700;
                color: #0F172A;
                font-variant-numeric: tabular-nums;
                line-height: 1.2;
            }
            .sg-kpi-note {
                font-size: 0.79rem;
                color: #475569;
                margin-top: 0.35rem;
            }
            .sg-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1.1rem 1.25rem;
                margin-bottom: 1rem;
            }
            .sg-section-title {
                font-size: 1.05rem;
                font-weight: 600;
                color: #0F172A;
                margin-bottom: 0.5rem;
            }
            .sg-badge {
                display: inline-block;
                padding: 0.3rem 0.8rem;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.05em;
                text-transform: uppercase;
            }
            .sg-badge-low {
                background-color: #DCFCE7;
                color: #15803D;
                border: 1px solid #BBF7D0;
            }
            .sg-badge-med {
                background-color: #FEF3C7;
                color: #B45309;
                border: 1px solid #FDE68A;
            }
            .sg-badge-high {
                background-color: #FEE2E2;
                color: #B91C1C;
                border: 1px solid #FECACA;
            }
            .sg-sidebar-brand {
                padding-bottom: 0.75rem;
                margin-bottom: 0.6rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .sg-sidebar-title {
                font-size: 1.2rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0;
                letter-spacing: -0.01em;
            }
            .sg-sidebar-sub {
                font-size: 0.79rem;
                color: #64748B;
                margin-top: 0.15rem;
            }
            .sg-sidebar-card {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.65rem 0.75rem;
                margin-bottom: 0.55rem;
                font-size: 0.78rem;
                color: #334155;
                line-height: 1.45;
            }
            .sg-sidebar-card strong {
                color: #0F172A;
            }
            div[data-testid="stSidebarNav"] {
                padding-top: 0.25rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
