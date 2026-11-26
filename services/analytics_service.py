"""Analytics service aggregating SQLite transaction, amount, source, and batch insights."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from database import initialize_database
from database.repository import (
    fetch_amount_analytics_by_risk,
    fetch_batch_analytics_summary,
    fetch_dashboard_kpis,
    fetch_high_risk_transactions,
    fetch_prediction_timeline,
    fetch_recent_transaction_amounts,
    fetch_risk_breakdown,
    fetch_source_breakdown,
)


@dataclass
class DashboardAnalytics:
    """Consolidated SQL-backed analytics payload for Dashboard and Analytics screens."""

    kpis: Dict[str, Any]
    risk_breakdown_df: pd.DataFrame
    amount_by_risk_df: pd.DataFrame
    batch_summary_df: pd.DataFrame
    high_risk_df: pd.DataFrame
    recent_amounts_df: pd.DataFrame
    source_breakdown_df: pd.DataFrame
    timeline_df: pd.DataFrame


def load_dashboard_analytics(db_path: Optional[Path] = None) -> DashboardAnalytics:
    """Initialize DB if needed and execute all dashboard SQL analytics queries."""
    initialize_database(db_path)
    return DashboardAnalytics(
        kpis=fetch_dashboard_kpis(db_path=db_path),
        risk_breakdown_df=fetch_risk_breakdown(db_path=db_path),
        amount_by_risk_df=fetch_amount_analytics_by_risk(db_path=db_path),
        batch_summary_df=fetch_batch_analytics_summary(limit=25, db_path=db_path),
        high_risk_df=fetch_high_risk_transactions(limit=20, db_path=db_path),
        recent_amounts_df=fetch_recent_transaction_amounts(limit=500, db_path=db_path),
        source_breakdown_df=fetch_source_breakdown(db_path=db_path),
        timeline_df=fetch_prediction_timeline(limit=200, db_path=db_path),
    )
