"""Module 4: Intelligent Procurement Recommendation Engine.

Computes reorder points, lead-time demand, effective stock positions (including
incoming orders and optional inbound rescue transfers), recommended purchase
quantities respecting supplier MOQs, and duplicate/wastage safeguards.
"""

from __future__ import annotations

from datetime import date
from math import ceil
from typing import Dict, Optional, Tuple

import pandas as pd

from modules.data_loader import DataBundle
from modules.expiry_engine import compute_expiry_analysis
from modules.forecasting import compute_stockout_predictions


PRIORITY_ORDER = {
    "Critical": 0,
    "High": 1,
    "Medium": 2,
    "Monitor": 3,
    "No Action": 4,
}


def compute_procurement_recommendations(
    bundle: DataBundle,
    stockout_df: Optional[pd.DataFrame] = None,
    expiry_df: Optional[pd.DataFrame] = None,
    redistribution_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
    review_cycle_days: int = 21,
) -> pd.DataFrame:
    """Calculate procurement reorder points, quantities, priorities, and explanations."""
    ref_date = reference_date or bundle.reference_date
    stock_df = stockout_df if stockout_df is not None else compute_stockout_predictions(bundle, ref_date)
    exp_df = expiry_df if expiry_df is not None else compute_expiry_analysis(bundle, stock_df, ref_date)

    if stock_df.empty:
        return pd.DataFrame()

    # Map potential near-expiry wastage by (facility_id, medicine_id)
    near_expiry_wastage: Dict[Tuple[str, str], int] = {}
    if not exp_df.empty:
        near_df = exp_df[(exp_df["days_to_expiry"] >= 0) & (exp_df["days_to_expiry"] <= 60)]
        for (fid, mid), grp in near_df.groupby(["facility_id", "medicine_id"]):
            near_expiry_wastage[(fid, mid)] = int(grp["potential_wastage_units"].sum())

    # Map suggested inbound rescue transfer quantities per (recipient_facility_id, medicine_id)
    inbound_rescue_map: Dict[Tuple[str, str], int] = {}
    if redistribution_df is not None and not redistribution_df.empty:
        for (fid, mid), grp in redistribution_df.groupby(["recipient_facility_id", "medicine_id"]):
            inbound_rescue_map[(fid, mid)] = int(grp["transfer_qty"].sum())

    records = []
    for row in stock_df.itertuples(index=False):
        daily = float(row.forecast_daily_consumption)
        lead_time = int(row.lead_time_days)
        safety = int(row.safety_stock)
        usable = int(row.usable_stock)
        incoming = int(row.incoming_order_qty)
        moq = int(row.min_order_qty)
        key = (row.facility_id, row.medicine_id)
        wastage_risk = near_expiry_wastage.get(key, 0)
        inbound_rescue = inbound_rescue_map.get(key, 0)

        lead_time_demand = int(ceil(daily * lead_time)) if daily > 0 else 0
        reorder_point = lead_time_demand + safety
        target_level = reorder_point + (int(ceil(daily * review_cycle_days)) if daily > 0 else 0)

        # Effective position includes incoming supplier POs
        effective_with_incoming = usable + incoming
        effective_with_rescue = effective_with_incoming + inbound_rescue

        if daily <= 0:
            priority = "No Action"
            rec_qty = 0
            status = "No Active Demand"
            reason = "No recorded consumption; procurement is not required."
        elif wastage_risk > 0 and usable >= reorder_point:
            priority = "No Action"
            rec_qty = 0
            status = "Suppressed (Near-Expiry Surplus)"
            reason = (
                f"Facility holds {wastage_risk} {row.unit} at risk of expiry within 60 days; "
                "new purchase suppressed to prevent wastage."
            )
        elif effective_with_incoming > reorder_point:
            if incoming > 0 and usable <= reorder_point:
                priority = "Monitor"
                rec_qty = 0
                status = "Covered by Incoming Order"
                reason = (
                    f"Usable stock ({usable} {row.unit}) is below reorder point ({reorder_point}), "
                    f"but an incoming order of {incoming} {row.unit} brings position to {effective_with_incoming}. "
                    "Duplicate PO prevented."
                )
            else:
                priority = "No Action"
                rec_qty = 0
                status = "Sufficient Stock"
                reason = (
                    f"Stock ({usable} {row.unit}) exceeds reorder point ({reorder_point} {row.unit}) "
                    f"with ~{row.days_until_stockout:.1f} days remaining."
                )
        else:
            # Below reorder point even after incoming POs -> calculate net order after optional rescue credit
            raw_needed = max(0, target_level - effective_with_rescue)
            if raw_needed == 0 and inbound_rescue > 0:
                priority = "Monitor"
                rec_qty = 0
                status = "Offset by Medicine Rescue Transfer"
                reason = (
                    f"Stock ({usable} {row.unit}) is below reorder point ({reorder_point}), "
                    f"but {inbound_rescue} {row.unit} recommended via Medicine Rescue Network offsets the immediate PO."
                )
            else:
                rec_qty = max(moq, raw_needed) if raw_needed > 0 else 0
                if usable <= lead_time_demand or row.days_until_stockout <= lead_time:
                    priority = "Critical"
                    status = "Expedited Order Required"
                elif row.days_until_stockout <= lead_time + 5:
                    priority = "High"
                    status = "Order Immediately"
                else:
                    priority = "Medium"
                    status = "Scheduled Reorder"

                rescue_note = (
                    f" (already reduced for {inbound_rescue} {row.unit} rescue transfer)"
                    if inbound_rescue > 0
                    else ""
                )
                incoming_note = f" and {incoming} {row.unit} incoming" if incoming > 0 else ""
                reason = (
                    f"Usable stock ({usable} {row.unit}{incoming_note}) is below reorder point "
                    f"({reorder_point} = {lead_time_demand} lead-time demand + {safety} safety stock). "
                    f"Order {rec_qty} {row.unit} from {row.supplier_name} ({lead_time}-day lead time){rescue_note}."
                )

        est_order_cost = round(rec_qty * float(row.unit_cost_usd), 2)

        records.append(
            {
                "facility_id": row.facility_id,
                "facility_name": row.facility_name,
                "medicine_id": row.medicine_id,
                "medicine_name": row.medicine_name,
                "category": row.category,
                "unit": row.unit,
                "unit_cost_usd": float(row.unit_cost_usd),
                "supplier_id": row.supplier_id,
                "supplier_name": row.supplier_name,
                "lead_time_days": lead_time,
                "reliability_score": float(row.reliability_score),
                "min_order_qty": moq,
                "usable_stock": usable,
                "incoming_order_qty": incoming,
                "inbound_rescue_qty": inbound_rescue,
                "avg_daily_consumption": float(row.forecast_daily_consumption),
                "lead_time_demand": lead_time_demand,
                "safety_stock": safety,
                "reorder_point": reorder_point,
                "target_stock_level": target_level,
                "estimated_days_remaining": float(row.days_until_stockout),
                "recommended_purchase_qty": int(rec_qty),
                "estimated_order_cost_usd": est_order_cost,
                "procurement_priority": priority,
                "priority_rank": PRIORITY_ORDER[priority],
                "order_status": status,
                "procurement_reason": reason,
            }
        )

    out = pd.DataFrame(records)
    return out.sort_values(
        ["priority_rank", "estimated_days_remaining", "recommended_purchase_qty"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
