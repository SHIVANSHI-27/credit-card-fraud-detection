"""Streamlit page entrypoint for Fraud Detection -> Single Transaction Analysis."""

from services.inference_service import load_artifacts
from views.single_prediction import render_single_prediction

render_single_prediction(load_artifacts())
