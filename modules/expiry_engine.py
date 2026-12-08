"""Module 2: Medicine Expiry Intelligence Engine (FEFO).

Monitors batch-level medicine expiry across 30/60/90-day windows, calculates
at-risk value and FEFO-adjusted potential wastage, enforces safe eligibility
rules (never recommending expired or unsuitable stock for transfer), and assigns
clear action recommendations.
"""

from __future__ import annotations

from datetime import date
from typing import Dict, Optional, Tuple

import pandas as pd

from modules.data_loader import DataBundle


MIN_TRANSFER_SHELF_LIFE_DAYS = 7

EXPIRY_BUCKET_ORDER = {
    "Expired": 0,
    "0-30 Days": 1,
    "31-60 Days": 2,
    "61-90 Days": 3,
    ">90 Days": 4,
}


def _classify_expiry_window(days_to_expiry: int) -> str:
    if days_to_expiry < 0:
        return "Expired"
    if days_to_expiry <= 30:
        return "0-30 Days"
    if days_to_expiry <= 60:
        return "31-60 Days"
    if days_to_expiry <= 90:
        return "61-90 Days"
    return ">90 Days"


def compute_expiry_analysis(
    bundle: DataBundle,
    stockout_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Analyze batch-level expiry risk, FEFO priority, potential wastage, and actions."""
    ref_date = reference_date or bundle.reference_date

    inv = bundle.inventory.copy()
    inv = inv[inv["quantity_on_hand"] > 0].copy()
    if inv.empty:
        return pd.DataFrame()

    inv["expiry_dt"] = pd.to_datetime(inv["expiry_date"]).dt.date
    inv["days_to_expiry"] = inv["expiry_dt"].apply(lambda d: (d - ref_date).days)
    inv["expiry_window"] = inv["days_to_expiry"].apply(_classify_expiry_window)
    inv["window_rank"] = inv["expiry_window"].map(EXPIRY_BUCKET_ORDER)

    inv = inv.merge(
        bundle.facilities[["facility_id", "facility_name", "region"]],
        on="facility_id",
        how="left",
    ).merge(
        bundle.medicines[["medicine_id", "medicine_name", "category", "unit", "unit_cost_usd", "requires_cold_chain"]],
        on="medicine_id",
        how="left",
    )

    # Map forecast daily consumption per (facility_id, medicine_id)
    daily_map: Dict[Tuple[str, str], float] = {}
    if stockout_df is not None and not stockout_df.empty:
        for row in stockout_df.itertuples(index=False):
            daily_map[(row.facility_id, row.medicine_id)] = float(row.forecast_daily_consumption)
    else:
        hist_avg = (
            bundle.consumption_history.groupby(["facility_id", "medicine_id"])["units_consumed"]
            .mean()
            .to_dict()
        )
        daily_map = {k: float(v) for k, v in hist_avg.items()}

    # Sort by facility, medicine, and ascending expiry date for FEFO
    inv = inv.sort_values(["facility_id", "medicine_id", "days_to_expiry", "inventory_id"]).reset_index(drop=True)

    records = []
    for (fac_id, med_id), group in inv.groupby(["facility_id", "medicine_id"], sort=False):
        daily_rate = max(0.0, daily_map.get((fac_id, med_id), 0.0))
        cumulative_consumed_days = 0.0
        fefo_counter = 1

        for row in group.itertuples(index=False):
            qty = int(row.quantity_on_hand)
            days_left = int(row.days_to_expiry)
            batch_value = round(qty * float(row.unit_cost_usd), 2)

            if days_left < 0:
                fefo_rank = 0  # Quarantine; never dispense or transfer
                potential_wastage_units = qty
                is_transfer_eligible = False
                priority = "Critical"
                recommended_action = "Immediate Quarantine & Disposal Review"
                action_reason = (
                    f"Batch {row.batch_number} expired {abs(days_left)} day(s) ago. "
                    "Must be quarantined immediately and excluded from dispensing or transfers."
                )
            else:
                fefo_rank = fefo_counter
                fefo_counter += 1

                # Under FEFO, earlier usable batches are consumed first
                available_days_for_this_batch = max(0.0, float(days_left) - cumulative_consumed_days)
                consumable_before_expiry = int(round(daily_rate * available_days_for_this_batch))
                potential_wastage_units = max(0, qty - consumable_before_expiry)

                if daily_rate > 0:
                    days_to_consume_batch = qty / daily_rate
                    cumulative_consumed_days += min(available_days_for_this_batch, days_to_consume_batch)

                is_transfer_eligible = days_left >= MIN_TRANSFER_SHELF_LIFE_DAYS

                if days_left < MIN_TRANSFER_SHELF_LIFE_DAYS:
                    priority = "Critical"
                    recommended_action = "Immediate Local Review & Prioritized Consumption"
                    action_reason = (
                        f"Expires in {days_left} day(s) (<{MIN_TRANSFER_SHELF_LIFE_DAYS}-day safe transit threshold). "
                        "Unsuitable for inter-facility transfer; review locally for immediate FEFO use."
                    )
                elif days_left <= 30:
                    if potential_wastage_units > 0:
                        priority = "Critical"
                        recommended_action = "Safe Redistribution & Prioritized FEFO Consumption"
                        action_reason = (
                            f"Expires in {days_left} days; local demand ({daily_rate:.1f}/day) leaves ~{potential_wastage_units} "
                            f"{row.unit} at risk of wastage. Prioritize FEFO use and redistribute safe surplus."
                        )
                    else:
                        priority = "High"
                        recommended_action = "Prioritized FEFO Consumption & Procurement Hold"
                        action_reason = (
                            f"Expires in {days_left} days; expected to be consumed locally under FEFO if prioritized."
                        )
                elif days_left <= 60:
                    if potential_wastage_units > 0:
                        priority = "High"
                        recommended_action = "Safe Redistribution & Procurement Adjustment"
                        action_reason = (
                            f"Expires in {days_left} days with ~{potential_wastage_units} {row.unit} exceeding local "
                            "consumption capacity before expiry. Candidate for Medicine Rescue Network."
                        )
                    else:
                        priority = "Medium"
                        recommended_action = "Prioritized FEFO Consumption"
                        action_reason = (
                            f"Expires in {days_left} days; keep as FEFO priority #{fefo_rank}."
                        )
                elif days_left <= 90:
                    if potential_wastage_units > 0:
                        priority = "Medium"
                        recommended_action = "Procurement Adjustment & Monitor FEFO"
                        action_reason = (
                            f"Expires in {days_left} days; pause routine replenishment until excess is drawn down."
                        )
                    else:
                        priority = "Low"
                        recommended_action = "Standard FEFO Monitoring"
                        action_reason = (
                            f"Expires in {days_left} days; within normal 90-day consumption horizon."
                        )
                else:
                    priority = "Low"
                    recommended_action = "Standard FEFO Rotation"
                    action_reason = f"Long shelf life ({days_left} days remaining)."

            wastage_value = round(potential_wastage_units * float(row.unit_cost_usd), 2)
            at_risk_value = batch_value if days_left <= 90 else 0.0

            records.append(
                {
                    "inventory_id": row.inventory_id,
                    "facility_id": row.facility_id,
                    "facility_name": row.facility_name,
                    "region": row.region,
                    "medicine_id": row.medicine_id,
                    "medicine_name": row.medicine_name,
                    "category": row.category,
                    "unit": row.unit,
                    "unit_cost_usd": float(row.unit_cost_usd),
                    "requires_cold_chain": bool(row.requires_cold_chain),
                    "batch_number": row.batch_number,
                    "quantity_on_hand": qty,
                    "expiry_date": row.expiry_date,
                    "days_to_expiry": days_left,
                    "expiry_window": row.expiry_window,
                    "window_rank": int(row.window_rank),
                    "fefo_rank": fefo_rank,
                    "avg_daily_consumption": round(daily_rate, 2),
                    "batch_value_usd": batch_value,
                    "at_risk_value_usd": at_risk_value,
                    "potential_wastage_units": int(potential_wastage_units),
                    "potential_wastage_value_usd": wastage_value,
                    "is_transfer_eligible": bool(is_transfer_eligible),
                    "action_priority": priority,
                    "recommended_action": recommended_action,
                    "action_reason": action_reason,
                }
            )

    out = pd.DataFrame(records)
    priority_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    out["priority_rank"] = out["action_priority"].map(priority_order)
    return out.sort_values(["priority_rank", "days_to_expiry", "potential_wastage_value_usd"], ascending=[True, True, False]).reset_index(drop=True)


def summarize_expiry_windows(expiry_df: pd.DataFrame) -> Dict[str, float]:
    """Summarize quantities and values across Expired, 30d, 60d, and 90d windows."""
    if expiry_df.empty:
        return {
            "expired_units": 0,
            "expired_value_usd": 0.0,
            "within_30d_units": 0,
            "within_30d_value_usd": 0.0,
            "within_60d_units": 0,
            "within_60d_value_usd": 0.0,
            "within_90d_units": 0,
            "within_90d_value_usd": 0.0,
            "total_potential_wastage_units": 0,
            "total_potential_wastage_value_usd": 0.0,
        }

    exp = expiry_df[expiry_df["days_to_expiry"] < 0]
    w30 = expiry_df[(expiry_df["days_to_expiry"] >= 0) & (expiry_df["days_to_expiry"] <= 30)]
    w60 = expiry_df[(expiry_df["days_to_expiry"] >= 0) & (expiry_df["days_to_expiry"] <= 60)]
    w90 = expiry_df[(expiry_df["days_to_expiry"] >= 0) & (expiry_df["days_to_expiry"] <= 90)]

    return {
        "expired_units": int(exp["quantity_on_hand"].sum()),
        "expired_value_usd": round(float(exp["batch_value_usd"].sum()), 2),
        "within_30d_units": int(w30["quantity_on_hand"].sum()),
        "within_30d_value_usd": round(float(w30["batch_value_usd"].sum()), 2),
        "within_60d_units": int(w60["quantity_on_hand"].sum()),
        "within_60d_value_usd": round(float(w60["batch_value_usd"].sum()), 2),
        "within_90d_units": int(w90["quantity_on_hand"].sum()),
        "within_90d_value_usd": round(float(w90["batch_value_usd"].sum()), 2),
        "total_potential_wastage_units": int(expiry_df["potential_wastage_units"].sum()),
        "total_potential_wastage_value_usd": round(float(expiry_df["potential_wastage_value_usd"].sum()), 2),
    }
