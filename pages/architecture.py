"""Streamlit page entrypoint for System -> Architecture & Documentation."""

from services.inference_service import load_artifacts
from views.architecture_docs import render_architecture_docs

render_architecture_docs(load_artifacts())
