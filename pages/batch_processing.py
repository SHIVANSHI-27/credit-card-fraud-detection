"""Streamlit page entrypoint for Fraud Detection -> Batch Transaction Processing."""

from services.inference_service import load_artifacts
from views.batch_processing import render_batch_processing

render_batch_processing(load_artifacts())
