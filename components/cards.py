"""Reusable HTML/Streamlit card, badge, and status components."""

import html
import re
from typing import Iterable, Optional
import streamlit as st

from services.inference_service import ArtifactBundle, RiskAssessment

_BACKTICK_RE = re.compile(r"`([^`]+)`")


def _escape_with_inline_code(text: str) -> str:
    """HTML-escape text while formatting backtick spans as clean inline <code> elements."""
    escaped = html.escape(text)
    return _BACKTICK_RE.sub(r"<code>\1</code>", escaped)


def render_page_header(section: str, title: str, subtitle: str) -> None:
    """Render a consistent top-of-page header with section kicker and subtitle."""
    st.markdown(
        f"""
        <div class="sg-page-header">
            <div class="sg-page-kicker">{html.escape(section)}</div>
            <h1 class="sg-page-title">{html.escape(title)}</h1>
            <p class="sg-page-subtitle">{_escape_with_inline_code(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "", accent_color: Optional[str] = None) -> None:
    """Render a uniform fintech KPI metric tile."""
    border_style = f"border-top: 3px solid {accent_color};" if accent_color else ""
    note_html = f'<div class="sg-kpi-note">{_escape_with_inline_code(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="sg-kpi-card" style="{border_style}">
            <div class="sg-kpi-label">{html.escape(label)}</div>
            <div class="sg-kpi-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(risk_level: str, variant: str) -> None:
    """Render a semantic risk status pill (low, med, high)."""
    safe_variant = variant if variant in {"low", "med", "high"} else "low"
    st.markdown(
        f'<span class="sg-badge sg-badge-{safe_variant}">{html.escape(risk_level)}</span>',
        unsafe_allow_html=True,
    )


def render_decision_callout(assessment: RiskAssessment) -> None:
    """Display the recommended operational decision playbook for a risk assessment."""
    action_lines = "\n".join(f"- {item}" for item in assessment.actions)
    body = f"**Operational Decision: {assessment.decision}** — {assessment.headline}\n\n{action_lines}"

    if assessment.badge_variant == "high":
        st.error(body)
    elif assessment.badge_variant == "med":
        st.warning(body)
    else:
        st.success(body)


def render_artifact_diagnostics(bundle: ArtifactBundle) -> None:
    """Surface transparent artifact load status without swallowing load exceptions."""
    if bundle.is_ml_ready and bundle.active_scaler is not None:
        return

    issues: Iterable[str] = [
        err for err in (bundle.pipeline_error, bundle.model_error, bundle.scaler_error) if err
    ]
    details = "\n".join(f"- {msg}" for msg in issues)
    st.warning(
        "ML artifact loading encountered an environment or file error; "
        "heuristic fallback mode is active for unavailable artifacts.\n\n"
        f"{details}"
    )
