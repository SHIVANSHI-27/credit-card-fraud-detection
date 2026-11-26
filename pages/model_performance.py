"""Streamlit page entrypoint for Analytics -> Model Performance."""

from services.inference_service import load_artifacts
from views.model_performance import render_model_performance

render_model_performance(load_artifacts())
