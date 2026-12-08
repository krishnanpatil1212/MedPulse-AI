"""Module 5: AI Decision Intelligence Engine.

Synthesizes Stockout Forecasts, Expiry Intelligence, Redistribution Matches,
and Procurement Recommendations into prioritized, transparent 7-part decision
briefs using deterministic rules by default.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


def build_decision_briefs(
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_df: pd.DataFrame,
    procurement_df: pd.DataFrame,
    max_items: int = 40,
) -> pd.DataFrame:
    """Create prioritized, structured decision intelligence records."""
    decisions: List[Dict[str, object]] = []
    idx = 1

    # 1. Redistribution & Expiry Rescue Decisions (highest impact signature innovation)
    if redistribution_df is not None and not redistribution_df.empty:
        for row in redistribution_df.itertuples(index=False):
            priority = "Critical" if row.recipient_risk_level == "Critical" or row.is_expiry_rescue else "High"
            rescue_tag = "Medicine Rescue Transfer" if row.is_expiry_rescue else "Surplus Redistribution"

            what = (
                f"{row.recipient_facility_name} has only {row.recipient_current_days:.1f} days of "
                f"{row.medicine_name} remaining ({row.recipient_risk_level} risk), while "
                f"{row.donor_facility_name} holds safe surplus (batch {row.batch_number}, "
                f"expires {row.expiry_date})."
            )
            why = (
                f"Consumption imbalance across nearby facilities ({row.estimated_distance_km:.1f} km apart). "
                + (
                    f"Donor batch expires in {row.days_to_expiry} days and risks wastage if held locally."
                    if row.is_expiry_rescue
                    else "Donor maintains stock well above its safety threshold."
                )
            )
            if_no_action = (
                f"{row.recipient_facility_name} risks a stockout within {row.recipient_current_days:.1f} days"
                + (
                    f", and up to {row.rescued_from_expiry_units} {row.unit} (${row.estimated_value_usd:,.2f}) "
                    "at the donor could expire unused."
                    if row.is_expiry_rescue
                    else ", disrupting essential patient care."
                )
            )
            next_step = (
                f"Approve transfer {row.transfer_id}: dispatch {row.transfer_qty} {row.unit} from "
                f"{row.donor_facility_name} to {row.recipient_facility_name} ({row.transport_constraint_note})."
            )
            benefit = (
                f"Extends recipient supply by +{row.expected_shortage_reduction_days:.1f} days "
                f"(to {row.recipient_post_transfer_days:.1f} days total), rescues {row.rescued_from_expiry_units} "
                f"{row.unit} from expiry, and keeps donor at {row.donor_post_transfer_stock} {row.unit} "
                f"(above {row.donor_safety_stock} safety stock)."
            )

            decisions.append(
                {
                    "decision_id": f"DEC-{idx:03d}",
                    "priority": priority,
                    "decision_type": rescue_tag,
                    "facility_id": row.recipient_facility_id,
                    "facility_name": row.recipient_facility_name,
                    "medicine_id": row.medicine_id,
                    "medicine_name": row.medicine_name,
                    "what_is_happening": what,
                    "why_it_happening": why,
                    "if_no_action": if_no_action,
                    "what_to_do_next": next_step,
                    "expected_benefit": benefit,
                    "estimated_value_usd": float(row.estimated_value_usd),
                }
            )
            idx += 1

    # 2. Expired / Critical Local Expiry Quarantine Decisions
    if expiry_df is not None and not expiry_df.empty:
        urgent_exp = expiry_df[
            (expiry_df["days_to_expiry"] < 7)
            | ((expiry_df["days_to_expiry"] <= 30) & (expiry_df["potential_wastage_units"] > 0))
        ]
        for row in urgent_exp.itertuples(index=False):
            is_expired = row.days_to_expiry < 0
            decisions.append(
                {
                    "decision_id": f"DEC-{idx:03d}",
                    "priority": "Critical",
                    "decision_type": "Expiry Quarantine" if is_expired else "FEFO Expiry Intervention",
                    "facility_id": row.facility_id,
                    "facility_name": row.facility_name,
                    "medicine_id": row.medicine_id,
                    "medicine_name": row.medicine_name,
                    "what_is_happening": (
                        f"Batch {row.batch_number} ({row.quantity_on_hand} {row.unit} of {row.medicine_name}) "
                        f"at {row.facility_name} "
                        + (
                            f"expired {abs(row.days_to_expiry)} day(s) ago."
                            if is_expired
                            else f"expires in {row.days_to_expiry} day(s) ({row.expiry_date})."
                        )
                    ),
                    "why_it_happening": (
                        "Batch exceeded shelf life before local consumption."
                        if is_expired
                        else f"Local consumption ({row.avg_daily_consumption:.1f}/day) cannot absorb all {row.quantity_on_hand} {row.unit} before expiry."
                    ),
                    "if_no_action": (
                        "Expired stock risks accidental dispensing and regulatory non-compliance."
                        if is_expired
                        else f"Up to {row.potential_wastage_units} {row.unit} (~${row.potential_wastage_value_usd:,.2f}) will go to waste."
                    ),
                    "what_to_do_next": row.recommended_action + f" ({row.action_reason})",
                    "expected_benefit": (
                        "Eliminates unsafe dispensing risk and ensures clean FEFO inventory records."
                        if is_expired
                        else f"Prioritized FEFO rotation/redistribution can recover up to ${row.potential_wastage_value_usd:,.2f} in medicine value."
                    ),
                    "estimated_value_usd": float(row.potential_wastage_value_usd),
                }
            )
            idx += 1

    # 3. Critical & High Stockout / Procurement Decisions
    if procurement_df is not None and not procurement_df.empty:
        urgent_po = procurement_df[procurement_df["procurement_priority"].isin(["Critical", "High"])]
        for row in urgent_po.itertuples(index=False):
            decisions.append(
                {
                    "decision_id": f"DEC-{idx:03d}",
                    "priority": row.procurement_priority,
                    "decision_type": "Urgent Procurement",
                    "facility_id": row.facility_id,
                    "facility_name": row.facility_name,
                    "medicine_id": row.medicine_id,
                    "medicine_name": row.medicine_name,
                    "what_is_happening": (
                        f"{row.facility_name} holds {row.usable_stock} {row.unit} of {row.medicine_name} "
                        f"(~{row.estimated_days_remaining:.1f} days remaining), below its {row.reorder_point} {row.unit} reorder point."
                    ),
                    "why_it_happening": (
                        f"Daily demand averages {row.avg_daily_consumption:.1f} {row.unit}/day with a "
                        f"{row.lead_time_days}-day lead time from {row.supplier_name}."
                    ),
                    "if_no_action": (
                        f"Stockout is projected within {row.estimated_days_remaining:.1f} days, leaving patients without "
                        "timely access before replenishment arrives."
                    ),
                    "what_to_do_next": (
                        f"Issue purchase order for {row.recommended_purchase_qty} {row.unit} (~${row.estimated_order_cost_usd:,.2f}) "
                        f"to {row.supplier_name}"
                        + (
                            f" while accelerating inbound rescue transfer ({row.inbound_rescue_qty} {row.unit})."
                            if row.inbound_rescue_qty > 0
                            else "."
                        )
                    ),
                    "expected_benefit": (
                        f"Restores stock to ~21+ days above safety stock ({row.safety_stock} {row.unit}) and prevents prolonged shortage."
                    ),
                    "estimated_value_usd": float(row.estimated_order_cost_usd),
                }
            )
            idx += 1

    if not decisions:
        return pd.DataFrame()

    df = pd.DataFrame(decisions)
    p_map = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    df["priority_rank"] = df["priority"].map(p_map).fillna(3)
    df = df.sort_values(["priority_rank", "estimated_value_usd"], ascending=[True, False]).head(max_items)
    return df.reset_index(drop=True)
