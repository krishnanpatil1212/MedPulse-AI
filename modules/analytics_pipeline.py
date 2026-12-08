"""Shared analytics orchestration pipeline for MedPulse AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd

from modules.data_loader import DataBundle
from modules.decision_engine import build_decision_briefs
from modules.expiry_engine import compute_expiry_analysis, summarize_expiry_windows
from modules.forecasting import compute_stockout_predictions
from modules.impact_engine import compute_impact_metrics
from modules.procurement import compute_procurement_recommendations
from modules.redistribution import compute_redistribution_recommendations


@dataclass
class AnalysisSnapshot:
    stockout_df: pd.DataFrame
    expiry_df: pd.DataFrame
    expiry_summary: Dict[str, float]
    redistribution_df: pd.DataFrame
    procurement_df: pd.DataFrame
    decisions_df: pd.DataFrame
    impact: Dict[str, Any]


def run_full_analysis(bundle: DataBundle) -> AnalysisSnapshot:
    """Execute all five intelligence engines and Impact Center on a DataBundle."""
    stockout_df = compute_stockout_predictions(bundle)
    expiry_df = compute_expiry_analysis(bundle, stockout_df=stockout_df)
    expiry_summary = summarize_expiry_windows(expiry_df)
    redistribution_df = compute_redistribution_recommendations(
        bundle,
        stockout_df=stockout_df,
        expiry_df=expiry_df,
    )
    procurement_df = compute_procurement_recommendations(
        bundle,
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        redistribution_df=redistribution_df,
    )
    decisions_df = build_decision_briefs(
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        redistribution_df=redistribution_df,
        procurement_df=procurement_df,
    )
    impact = compute_impact_metrics(
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        redistribution_df=redistribution_df,
        procurement_df=procurement_df,
    )
    return AnalysisSnapshot(
        stockout_df=stockout_df,
        expiry_df=expiry_df,
        expiry_summary=expiry_summary,
        redistribution_df=redistribution_df,
        procurement_df=procurement_df,
        decisions_df=decisions_df,
        impact=impact,
    )
