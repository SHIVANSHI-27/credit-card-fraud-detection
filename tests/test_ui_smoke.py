"""Streamlit AppTest smoke integration tests across all navigation views."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from database import initialize_database
from pipeline.config import BASE_DIR

APP_FILE = str(BASE_DIR / "app.py")


def test_all_streamlit_pages_render_without_exceptions(monkeypatch, tmp_path: Path) -> None:
    """All 6 grouped navigation pages render cleanly without runtime errors."""
    isolated_db = tmp_path / "ui_nav.db"
    initialize_database(isolated_db)
    monkeypatch.setattr("database.connection.DB_PATH", isolated_db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    assert not at.exception

    for page_path in (
        "pages/single_analysis.py",
        "pages/batch_processing.py",
        "pages/model_performance.py",
        "pages/audit_reports.py",
        "pages/architecture.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception on {page_path}: {at.exception}"


def test_single_analysis_prediction_and_model_performance_controls(monkeypatch, tmp_path: Path) -> None:
    """Single prediction form and Model Performance threshold slider execute cleanly using an isolated DB."""
    isolated_db = tmp_path / "ui_smoke.db"
    initialize_database(isolated_db)
    monkeypatch.setattr("database.connection.DB_PATH", isolated_db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    at.switch_page("pages/single_analysis.py").run()
    at.selectbox[0].select("Borderline Anomaly ($420.00)").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.warning) >= 1  # Medium-Risk 2FA CHALLENGE callout

    at.selectbox[0].select("High-Risk Pattern ($1,850.50)").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1  # High-Risk BLOCK operational callout

    at.switch_page("pages/model_performance.py").run()
    at.selectbox[0].select("XGBoost Classifier").run()
    at.select_slider[0].set_value(0.20).run()
    assert not at.exception


def test_dashboard_demo_seed_and_batch_demo_execution(monkeypatch, tmp_path: Path) -> None:
    """Dashboard demo seeding and Batch Processing built-in demo batch execute cleanly."""
    isolated_db = tmp_path / "ui_demo.db"
    initialize_database(isolated_db)
    monkeypatch.setattr("database.connection.DB_PATH", isolated_db)

    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    assert not at.exception
    # Populate Demo Audit History on empty dashboard
    at.button[0].click().run()
    assert not at.exception

    # Run built-in demo batch on Batch Processing page
    at.switch_page("pages/batch_processing.py").run()
    at.button[0].click().run()
    assert not at.exception

    # Audit Reports renders populated rows cleanly
    at.switch_page("pages/audit_reports.py").run()
    assert not at.exception


def test_plotly_charts_avoid_top_title_legend_overlap() -> None:
    """Charts with legends place them below the plot area so titles never collide."""
    import pandas as pd

    from components.charts import (
        plot_amount_distribution_by_risk,
        plot_batch_processing_summary,
        plot_model_benchmark,
        plot_source_risk_breakdown,
        plot_threshold_tradeoff,
    )

    sample_amounts = pd.DataFrame(
        {"Risk_Level": ["LOW RISK", "MEDIUM RISK", "HIGH RISK"], "Amount": [25.0, 350.0, 1800.0]}
    )
    sample_sources = pd.DataFrame(
        {
            "Source": ["Single", "Batch"],
            "Risk_Level": ["LOW RISK", "HIGH RISK"],
            "Transaction_Count": [2, 3],
        }
    )
    sample_batches = pd.DataFrame(
        {
            "Batch_ID": ["BATCH-001"],
            "Filename": ["demo.csv"],
            "Valid_Records": [10],
            "Flagged_Fraud": [2],
            "Rejected_Records": [1],
        }
    )
    sample_bench = pd.DataFrame(
        {"Model": ["RF", "XGB"], "Precision": [0.95, 0.93], "Recall": [0.74, 0.72], "F1-Score": [0.83, 0.81]}
    )
    sample_curve = pd.DataFrame(
        {"threshold": [0.2, 0.5], "precision": [0.87, 0.97], "recall": [0.77, 0.74], "f1_score": [0.82, 0.84]}
    )

    figs = [
        plot_amount_distribution_by_risk(sample_amounts),
        plot_source_risk_breakdown(sample_sources),
        plot_batch_processing_summary(sample_batches),
        plot_model_benchmark(sample_bench),
        plot_threshold_tradeoff(sample_curve, 0.5, "RF"),
    ]
    for fig in figs:
        assert fig.layout.showlegend is True
        assert float(fig.layout.legend.y) < 0.0
        assert fig.layout.legend.yanchor == "top"
