"""Shared pytest fixtures for SentinelGuard unit and integration tests."""

from pathlib import Path
import pandas as pd
import pytest

from database import initialize_database
from services.inference_service import ArtifactBundle, load_artifacts_from_paths
from utils.sample_data import generate_sample_csv


@pytest.fixture(scope="session")
def artifact_bundle() -> ArtifactBundle:
    """Load the persisted production Pipeline, model, and scaler once per test session."""
    return load_artifacts_from_paths()


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a clean 5-row sample transaction DataFrame."""
    return generate_sample_csv()


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Create an isolated initialized SQLite database path for a single test."""
    db_path = tmp_path / "test_sentinelguard.db"
    initialize_database(db_path)
    return db_path
