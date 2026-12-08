"""Impact Center Engine (Simulated Estimates).

Quantifies estimated before-and-after operational and financial benefits of
applying MedPulse AI's predictive stockout alerts, FEFO expiry rescues,
Medicine Rescue Network transfers, and duplicate-safe procurement.
All values are clearly labeled as simulated estimates.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def compute_impact_metrics(
    stockout_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    redistribution_df: pd.DataFrame,
    procurement_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Calculate simulated before-and-after impact metrics across all modules."""
    # Baseline ("Before MedPulse AI" reactive posture)
    critical_before = int((stockout_df["risk_level"] == "Critical").sum()) if not stockout_df.empty else 0
    high_before = int((stockout_df["risk_level"] == "High").sum()) if not stockout_df.empty else 0
    at_risk_pairs_before = critical_before + high_before

    baseline_wastage_units = int(expiry_df["potential_wastage_units"].sum()) if not expiry_df.empty else 0
    baseline_wastage_usd = round(float(expiry_df["potential_wastage_value_usd"].sum()), 2) if not expiry_df.empty else 0.0

    # Redistribution impact
    if redistribution_df is not None and not redistribution_df.empty:
        stockout_days_prevented = round(float(redistribution_df["expected_shortage_reduction_days"].sum()), 1)
        units_rescued = int(redistribution_df["rescued_from_expiry_units"].sum())
        rescued_value_usd = round(
            float(
                (
                    redistribution_df["rescued_from_expiry_units"]
                    * (redistribution_df["estimated_value_usd"] / redistribution_df["transfer_qty"].clip(lower=1))
                ).sum()
            ),
            2,
        )
        facilities_helped = int(redistribution_df["recipient_facility_id"].nunique())
        total_transferred_units = int(redistribution_df["transfer_qty"].sum())

        # Count how many Critical/High rows move out of immediate Critical risk after transfer
        transfer_by_pair = (
            redistribution_df.groupby(["recipient_facility_id", "medicine_id"])["expected_shortage_reduction_days"]
            .sum()
            .to_dict()
        )
    else:
        stockout_days_prevented = 0.0
        units_rescued = 0
        rescued_value_usd = 0.0
        facilities_helped = 0
        total_transferred_units = 0
        transfer_by_pair = {}

    # Estimate post-intervention critical/high counts after rescue transfers + urgent POs
    critical_after = 0
    high_after = 0
    if not stockout_df.empty:
        for row in stockout_df.itertuples(index=False):
            added_days = transfer_by_pair.get((row.facility_id, row.medicine_id), 0.0)
            new_days = float(row.days_until_stockout) + added_days
            if row.risk_level == "Critical":
                if new_days <= float(row.lead_time_days):
                    critical_after += 1
                elif new_days <= float(row.lead_time_days + 5):
                    high_after += 1
            elif row.risk_level == "High":
                if new_days <= float(row.lead_time_days + 5):
                    high_after += 1

    at_risk_pairs_after = critical_after + high_after

    # Procurement optimization: units saved by rescue offsets, incoming-order dedup, and near-expiry suppression
    procurement_qty_optimized = 0
    procurement_savings_usd = 0.0
    if procurement_df is not None and not procurement_df.empty:
        # 1) Inbound rescue transfers directly offset new purchase quantities
        rescue_offset_df = procurement_df[procurement_df["inbound_rescue_qty"] > 0]
        rescue_offset_units = int(rescue_offset_df["inbound_rescue_qty"].sum())
        rescue_offset_usd = float((rescue_offset_df["inbound_rescue_qty"] * rescue_offset_df["unit_cost_usd"]).sum())

        # 2) Prevented duplicate orders when incoming_order_qty covers reorder point
        dedup_df = procurement_df[procurement_df["order_status"] == "Covered by Incoming Order"]
        dedup_units = int(dedup_df["incoming_order_qty"].sum())
        dedup_usd = float((dedup_df["incoming_order_qty"] * dedup_df["unit_cost_usd"]).sum())

        # 3) Suppressed orders due to near-expiry stock
        suppressed_df = procurement_df[procurement_df["order_status"] == "Suppressed (Near-Expiry Surplus)"]
        suppressed_units = int(suppressed_df["lead_time_demand"].sum())
        suppressed_usd = float((suppressed_df["lead_time_demand"] * suppressed_df["unit_cost_usd"]).sum())

        procurement_qty_optimized = rescue_offset_units + dedup_units + suppressed_units
        procurement_savings_usd = round(rescue_offset_usd + dedup_usd + suppressed_usd, 2)

    wastage_after_units = max(0, baseline_wastage_units - units_rescued)
    wastage_after_usd = round(max(0.0, baseline_wastage_usd - rescued_value_usd), 2)
    potential_financial_savings_usd = round(rescued_value_usd + procurement_savings_usd, 2)

    comparison_df = pd.DataFrame(
        [
            {
                "Metric": "Critical Shortage Alerts",
                "Before (Baseline)": critical_before,
                "After (MedPulse AI)": critical_after,
                "Change": critical_after - critical_before,
            },
            {
                "Metric": "Total High/Critical Risk Items",
                "Before (Baseline)": at_risk_pairs_before,
                "After (MedPulse AI)": at_risk_pairs_after,
                "Change": at_risk_pairs_after - at_risk_pairs_before,
            },
            {
                "Metric": "Potential Wastage Units",
                "Before (Baseline)": baseline_wastage_units,
                "After (MedPulse AI)": wastage_after_units,
                "Change": wastage_after_units - baseline_wastage_units,
            },
            {
                "Metric": "Estimated Wastage Exposure (USD)",
                "Before (Baseline)": baseline_wastage_usd,
                "After (MedPulse AI)": wastage_after_usd,
                "Change": round(wastage_after_usd - baseline_wastage_usd, 2),
            },
        ]
    )

    return {
        "stockout_days_prevented": stockout_days_prevented,
        "medicine_units_rescued": units_rescued,
        "estimated_wastage_avoided_usd": rescued_value_usd,
        "procurement_quantity_optimized": procurement_qty_optimized,
        "facilities_helped": facilities_helped,
        "total_units_redistributed": total_transferred_units,
        "potential_financial_savings_usd": potential_financial_savings_usd,
        "critical_before": critical_before,
        "critical_after": critical_after,
        "at_risk_before": at_risk_pairs_before,
        "at_risk_after": at_risk_pairs_after,
        "wastage_before_units": baseline_wastage_units,
        "wastage_after_units": wastage_after_units,
        "wastage_before_usd": baseline_wastage_usd,
        "wastage_after_usd": wastage_after_usd,
        "comparison_df": comparison_df,
    }
