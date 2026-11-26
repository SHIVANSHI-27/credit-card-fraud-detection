"""Streamlit page entrypoint for Overview -> Dashboard."""

from services.inference_service import load_artifacts
from views.dashboard import render_dashboard

render_dashboard(load_artifacts())
