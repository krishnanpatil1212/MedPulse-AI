"""Module 1: Predictive Stockout Intelligence Engine.

Calculates average and trend-adjusted daily medicine consumption, days until
stockout, predicted stockout dates, dynamic safety stock, risk classification,
data-quality/forecast-confidence indicators, and human-readable explanations.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from modules.data_loader import DataBundle


RISK_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
RISK_BADGE = {
    "Critical": "CRITICAL",
    "High": "HIGH",
    "Medium": "MEDIUM",
    "Low": "LOW",
}


def _compute_demand_trend(series_values: np.ndarray) -> float:
    """Estimate percentage change from start to end of the observed window via linear regression."""
    n = len(series_values)
    if n < 14:
        return 0.0
    mean_val = float(np.mean(series_values))
    if mean_val <= 1e-6:
        return 0.0
    x = np.arange(n, dtype=float).reshape(-1, 1)
    model = LinearRegression()
    model.fit(x, series_values.astype(float))
    slope = float(model.coef_[0])
    total_change = slope * (n - 1)
    return round((total_change / mean_val) * 100.0, 1)


def _classify_confidence(history_days: int, cv: float) -> tuple[str, str]:
    if history_days < 21:
        return (
            "Low",
            f"Only {history_days} day(s) of history available; forecast uncertainty is high.",
        )
    if history_days < 60 or cv > 0.45:
        reason = (
            f"{history_days} days of history (CV={cv:.2f}); moderate forecast confidence."
        )
        return ("Medium", reason)
    return (
        "High",
        f"{history_days} days of consistent consumption data (CV={cv:.2f}).",
    )


def _classify_stockout_risk(
    usable_stock: int,
    days_until_stockout: float,
    lead_time_days: int,
    safety_stock: int,
    forecast_daily: float,
) -> str:
    if forecast_daily <= 0:
        return "Low"
    if usable_stock <= 0 or days_until_stockout <= float(lead_time_days):
        return "Critical"
    if days_until_stockout <= float(lead_time_days + 5) or usable_stock <= safety_stock:
        return "High"
    if days_until_stockout <= float(lead_time_days + 14):
        return "Medium"
    return "Low"


def compute_stockout_predictions(
    bundle: DataBundle,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Compute facility-medicine stockout forecasts and risk classifications."""
    ref_date = reference_date or bundle.reference_date

    inv = bundle.inventory.copy()
    inv["expiry_dt"] = pd.to_datetime(inv["expiry_date"]).dt.date
    inv["is_usable"] = inv["expiry_dt"] >= ref_date

    usable_inv = (
        inv[inv["is_usable"]]
        .groupby(["facility_id", "medicine_id"], as_index=False)["quantity_on_hand"]
        .sum()
        .rename(columns={"quantity_on_hand": "usable_stock"})
    )
    expired_inv = (
        inv[~inv["is_usable"]]
        .groupby(["facility_id", "medicine_id"], as_index=False)["quantity_on_hand"]
        .sum()
        .rename(columns={"quantity_on_hand": "expired_stock"})
    )
    incoming_inv = (
        inv.groupby(["facility_id", "medicine_id"], as_index=False)["incoming_order_qty"]
        .sum()
    )
    all_pairs = inv[["facility_id", "medicine_id"]].drop_duplicates()

    # Also include any pairs present in consumption history
    hist = bundle.consumption_history.copy()
    hist["date_dt"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values(["facility_id", "medicine_id", "date_dt"])
    hist_pairs = hist[["facility_id", "medicine_id"]].drop_duplicates()

    pairs = pd.concat([all_pairs, hist_pairs], ignore_index=True).drop_duplicates()
    # Exclude cold-chain medicines for non-cold-chain facilities only if they have zero inventory AND zero history
    pairs = pairs.merge(
        bundle.facilities[["facility_id", "facility_name", "facility_type", "region", "cold_chain_capable"]],
        on="facility_id",
        how="left",
    ).merge(
        bundle.medicines[
            ["medicine_id", "medicine_name", "category", "unit", "unit_cost_usd", "requires_cold_chain", "essential_tier", "primary_supplier_id"]
        ],
        on="medicine_id",
        how="left",
    ).merge(
        bundle.suppliers[["supplier_id", "supplier_name", "avg_lead_time_days", "reliability_score", "min_order_qty"]],
        left_on="primary_supplier_id",
        right_on="supplier_id",
        how="left",
    )

    pairs = (
        pairs.merge(usable_inv, on=["facility_id", "medicine_id"], how="left")
        .merge(expired_inv, on=["facility_id", "medicine_id"], how="left")
        .merge(incoming_inv, on=["facility_id", "medicine_id"], how="left")
    )
    pairs["usable_stock"] = pairs["usable_stock"].fillna(0).astype(int)
    pairs["expired_stock"] = pairs["expired_stock"].fillna(0).astype(int)
    pairs["incoming_order_qty"] = pairs["incoming_order_qty"].fillna(0).astype(int)
    pairs["avg_lead_time_days"] = pairs["avg_lead_time_days"].fillna(7).astype(int)
    pairs["reliability_score"] = pairs["reliability_score"].fillna(0.85).astype(float)
    pairs["min_order_qty"] = pairs["min_order_qty"].fillna(100).astype(int)

    # Filter out rows where facility isn't cold-chain capable and has 0 stock
    pairs = pairs[
        ~(
            (pairs["requires_cold_chain"] == True)
            & (pairs["cold_chain_capable"] == False)
            & (pairs["usable_stock"] == 0)
            & (pairs["expired_stock"] == 0)
        )
    ].copy()

    # Pre-group consumption series for fast lookup
    grouped_hist = {
        key: grp["units_consumed"].to_numpy(dtype=float)
        for key, grp in hist.groupby(["facility_id", "medicine_id"])
    }

    records = []
    for row in pairs.itertuples(index=False):
        values = grouped_hist.get((row.facility_id, row.medicine_id), np.array([], dtype=float))
        history_days = int(len(values))

        if history_days > 0:
            avg_daily = float(np.mean(values))
            recent_window = values[-14:] if history_days >= 14 else values
            recent_14d_avg = float(np.mean(recent_window))
            std_daily = float(np.std(values, ddof=1)) if history_days > 1 else avg_daily * 0.25
            cv = (std_daily / avg_daily) if avg_daily > 0 else 0.0
            trend_pct = _compute_demand_trend(values)
        else:
            avg_daily = 0.0
            recent_14d_avg = 0.0
            std_daily = 0.0
            cv = 0.0
            trend_pct = 0.0

        # Use trend-sensitive blended forecast when sufficient history exists
        if history_days >= 21 and abs(trend_pct) >= 12.0:
            forecast_daily = 0.65 * recent_14d_avg + 0.35 * avg_daily
        elif history_days >= 14:
            forecast_daily = 0.40 * recent_14d_avg + 0.60 * avg_daily
        else:
            forecast_daily = avg_daily

        forecast_daily = round(max(0.0, forecast_daily), 2)
        lead_time = int(row.avg_lead_time_days)

        if forecast_daily > 0:
            base_buffer_days = max(5.0, round(lead_time * 0.5, 1))
            safety_stock = int(
                np.ceil(
                    forecast_daily * base_buffer_days
                    + 1.28 * std_daily * np.sqrt(max(1, lead_time))
                )
            )
            days_until_stockout = round(row.usable_stock / forecast_daily, 1)
            stockout_date = (
                (ref_date + timedelta(days=int(np.floor(days_until_stockout)))).isoformat()
                if days_until_stockout < 365
                else None
            )
        else:
            safety_stock = 0
            days_until_stockout = 999.0
            stockout_date = None

        risk_level = _classify_stockout_risk(
            usable_stock=int(row.usable_stock),
            days_until_stockout=days_until_stockout,
            lead_time_days=lead_time,
            safety_stock=safety_stock,
            forecast_daily=forecast_daily,
        )
        confidence, quality_note = _classify_confidence(history_days, cv)

        # Trend label
        if trend_pct >= 12.0:
            trend_label = f"Rising (+{trend_pct:.0f}%)"
        elif trend_pct <= -12.0:
            trend_label = f"Declining ({trend_pct:.0f}%)"
        else:
            trend_label = "Stable"

        # Understandable reason
        if forecast_daily <= 0:
            reason = "No recorded consumption history; demand assumed negligible."
        elif row.usable_stock <= 0:
            reason = (
                f"Zero usable stock remaining while daily demand averages {forecast_daily:.1f} {row.unit}/day."
            )
        elif risk_level == "Critical":
            reason = (
                f"Usable stock ({row.usable_stock} {row.unit}) covers ~{days_until_stockout:.1f} days at "
                f"{forecast_daily:.1f}/day, which is at or below the {lead_time}-day supplier lead time."
            )
        elif risk_level == "High":
            reason = (
                f"Stock ({row.usable_stock} {row.unit}, ~{days_until_stockout:.1f} days) is near or below "
                f"safety stock ({safety_stock} {row.unit}) for a {lead_time}-day supplier lead time."
            )
        elif risk_level == "Medium":
            reason = (
                f"Stock (~{days_until_stockout:.1f} days) covers immediate demand ({forecast_daily:.1f}/day) "
                f"but requires monitoring within the next {lead_time + 14} days."
            )
        else:
            reason = (
                f"Healthy buffer (~{days_until_stockout:.1f} days) well above safety stock ({safety_stock} {row.unit})."
            )

        if row.incoming_order_qty > 0:
            reason += f" Incoming order of {row.incoming_order_qty} {row.unit} is in transit."

        records.append(
            {
                "facility_id": row.facility_id,
                "facility_name": row.facility_name,
                "facility_type": row.facility_type,
                "region": row.region,
                "cold_chain_capable": bool(row.cold_chain_capable),
                "medicine_id": row.medicine_id,
                "medicine_name": row.medicine_name,
                "category": row.category,
                "unit": row.unit,
                "unit_cost_usd": float(row.unit_cost_usd),
                "requires_cold_chain": bool(row.requires_cold_chain),
                "essential_tier": row.essential_tier,
                "supplier_id": row.primary_supplier_id,
                "supplier_name": row.supplier_name,
                "lead_time_days": lead_time,
                "reliability_score": float(row.reliability_score),
                "min_order_qty": int(row.min_order_qty),
                "usable_stock": int(row.usable_stock),
                "expired_stock": int(row.expired_stock),
                "incoming_order_qty": int(row.incoming_order_qty),
                "history_days": history_days,
                "avg_daily_consumption": round(avg_daily, 2),
                "recent_14d_avg": round(recent_14d_avg, 2),
                "forecast_daily_consumption": forecast_daily,
                "std_daily_consumption": round(std_daily, 2),
                "trend_pct": trend_pct,
                "trend_label": trend_label,
                "safety_stock": safety_stock,
                "days_until_stockout": days_until_stockout,
                "predicted_stockout_date": stockout_date,
                "risk_level": risk_level,
                "risk_rank": RISK_ORDER[risk_level],
                "forecast_confidence": confidence,
                "data_quality_note": quality_note,
                "prediction_reason": reason,
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        return result
    return result.sort_values(["risk_rank", "days_until_stockout", "facility_id", "medicine_id"]).reset_index(drop=True)
