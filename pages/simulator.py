"""Page 8: Interactive Hackathon Scenario Simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot, run_full_analysis
from modules.data_loader import DataBundle
from modules.scenario_simulator import (
    apply_demand_surge_scenario,
    apply_expiry_rescue_scenario,
    apply_supplier_delay_scenario,
)
from modules.ui_helpers import render_kpi_card, render_page_header


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "Interactive Scenario Simulator",
        "Stress-test the healthcare supply network under sudden demand surges, near-expiry rescue events, and supplier delivery delays.",
    )

    baseline_bundle: DataBundle = st.session_state["baseline_bundle"]
    baseline_analysis: AnalysisSnapshot = st.session_state["baseline_analysis"]

    col_reset_1, col_reset_2 = st.columns([3, 1])
    with col_reset_1:
        active_label = st.session_state.get("scenario_label", "Baseline Demo Dataset")
        st.info(f"**Active Simulation State:** {active_label}")
    with col_reset_2:
        if st.button("Reset to Original Demo Dataset", type="secondary", use_container_width=True, key="sim_reset_top"):
            st.session_state["active_bundle"] = baseline_bundle.copy()
            st.session_state["scenario_label"] = "Baseline Demo Dataset"
            st.session_state["transfer_log"] = []
            st.rerun()

    # Live comparison strip against baseline
    base_crit = int((baseline_analysis.stockout_df["risk_level"] == "Critical").sum())
    curr_crit = int((analysis.stockout_df["risk_level"] == "Critical").sum())
    base_po = int(baseline_analysis.procurement_df["recommended_purchase_qty"].sum())
    curr_po = int(analysis.procurement_df["recommended_purchase_qty"].sum())
    base_trf = len(baseline_analysis.redistribution_df)
    curr_trf = len(analysis.redistribution_df)
    base_resc = int(baseline_analysis.impact["medicine_units_rescued"])
    curr_resc = int(analysis.impact["medicine_units_rescued"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Critical Alerts", f"{curr_crit}", f"Baseline: {base_crit} (Delta: {curr_crit - base_crit:+d})", "#B91C1C")
    with k2:
        render_kpi_card("Recommended PO Units", f"{curr_po:,}", f"Baseline: {base_po:,} (Delta: {curr_po - base_po:+,d})", "#0369A1")
    with k3:
        render_kpi_card("Rescue Transfers", f"{curr_trf}", f"Baseline: {base_trf} (Delta: {curr_trf - base_trf:+d})", "#0F766E")
    with k4:
        render_kpi_card("Units Rescued (Sim.)", f"{curr_resc:,}", f"Baseline: {base_resc:,} (Delta: {curr_resc - base_resc:+,d})", "#C2410C")

    st.markdown("---")
    tab_a, tab_b, tab_c = st.tabs(
        [
            "Scenario A: Sudden Demand Increase",
            "Scenario B: Medicine Expiry Rescue",
            "Scenario C: Supplier Delay",
        ]
    )

    fac_map = dict(zip(bundle.facilities["facility_name"], bundle.facilities["facility_id"]))
    med_map = dict(zip(bundle.medicines["medicine_name"], bundle.medicines["medicine_id"]))
    sup_map = dict(zip(bundle.suppliers["supplier_name"], bundle.suppliers["supplier_id"]))

    with tab_a:
        st.subheader("Scenario A: Sudden Demand Increase")
        st.write(
            "Simulate an acute outbreak or seasonal demand spike and observe how predicted stockout dates, risk tiers, and procurement quantities change."
        )
        c1, c2, c3 = st.columns(3)
        sel_fac = c1.selectbox("Target Facility", ["All Facilities"] + sorted(fac_map.keys()), key="sim_a_fac")
        sel_med = c2.selectbox("Target Medicine", ["All Medicines"] + sorted(med_map.keys()), key="sim_a_med")
        surge_pct = c3.slider("Demand Increase (%)", min_value=20, max_value=200, value=80, step=10, key="sim_a_pct")

        if st.button("Run Scenario A (Apply Demand Surge)", type="primary", key="run_sim_a"):
            fid = "ALL" if sel_fac == "All Facilities" else fac_map[sel_fac]
            mid = "ALL" if sel_med == "All Medicines" else med_map[sel_med]
            sim_bundle = apply_demand_surge_scenario(baseline_bundle, surge_pct=surge_pct, facility_id=fid, medicine_id=mid)
            st.session_state["active_bundle"] = sim_bundle
            st.session_state["scenario_label"] = f"Scenario A: +{surge_pct}% Demand Surge ({sel_fac} / {sel_med})"
            st.rerun()

        # Show exact before/after stockout comparison on affected rows
        merged_a = baseline_analysis.stockout_df[
            ["facility_id", "facility_name", "medicine_id", "medicine_name", "days_until_stockout", "predicted_stockout_date", "risk_level"]
        ].merge(
            analysis.stockout_df[
                ["facility_id", "medicine_id", "days_until_stockout", "predicted_stockout_date", "risk_level", "prediction_reason"]
            ],
            on=["facility_id", "medicine_id"],
            suffixes=("_baseline", "_current"),
        )
        changed_a = merged_a[
            (merged_a["days_until_stockout_baseline"] != merged_a["days_until_stockout_current"])
            | (merged_a["risk_level_baseline"] != merged_a["risk_level_current"])
        ]
        if not changed_a.empty:
            st.markdown("##### Impacted Stockout Predictions (Baseline vs. Current)")
            show_a = changed_a[
                [
                    "facility_name",
                    "medicine_name",
                    "days_until_stockout_baseline",
                    "days_until_stockout_current",
                    "predicted_stockout_date_baseline",
                    "predicted_stockout_date_current",
                    "risk_level_baseline",
                    "risk_level_current",
                ]
            ].head(12)
            show_a.columns = [
                "Facility",
                "Medicine",
                "Baseline Days",
                "Simulated Days",
                "Baseline Stockout Date",
                "Simulated Stockout Date",
                "Baseline Risk",
                "Simulated Risk",
            ]
            st.dataframe(show_a, use_container_width=True, hide_index=True)

    with tab_b:
        st.subheader("Scenario B: Medicine Expiry Rescue")
        st.write(
            "Simulate a donor facility holding a large near-expiry batch while a neighboring clinic faces shortage, triggering the Medicine Rescue Network."
        )
        b1, b2, b3 = st.columns(3)
        donor_name = b1.selectbox("Donor Facility", sorted(fac_map.keys()), index=0, key="sim_b_donor")
        rec_choices = [k for k in sorted(fac_map.keys()) if k != donor_name]
        rec_name = b2.selectbox("Recipient Facility", rec_choices, index=min(3, len(rec_choices) - 1), key="sim_b_rec")
        med_name_b = b3.selectbox("Medicine", sorted(med_map.keys()), index=5, key="sim_b_med")

        b4, b5 = st.columns(2)
        batch_qty_b = b4.slider("Near-Expiry Batch Quantity", min_value=50, max_value=1000, value=360, step=20, key="sim_b_qty")
        days_exp_b = b5.slider("Days Until Expiry", min_value=10, max_value=60, value=20, step=2, key="sim_b_exp")

        if st.button("Run Scenario B (Simulate Expiry Rescue)", type="primary", key="run_sim_b"):
            sim_bundle = apply_expiry_rescue_scenario(
                baseline_bundle,
                donor_facility_id=fac_map[donor_name],
                medicine_id=med_map[med_name_b],
                batch_qty=batch_qty_b,
                days_to_expiry=days_exp_b,
                recipient_facility_id=fac_map[rec_name],
                recipient_stock_qty=20,
            )
            st.session_state["active_bundle"] = sim_bundle
            st.session_state["scenario_label"] = (
                f"Scenario B: Expiry Rescue ({batch_qty_b} units {med_name_b} expiring in {days_exp_b}d)"
            )
            st.rerun()

        if not analysis.redistribution_df.empty:
            st.markdown("##### Active Rescue Transfer Recommendations")
            rescue_view = analysis.redistribution_df[
                [
                    "transfer_id",
                    "donor_facility_name",
                    "recipient_facility_name",
                    "medicine_name",
                    "transfer_qty",
                    "days_to_expiry",
                    "rescued_from_expiry_units",
                    "estimated_value_usd",
                    "expected_shortage_reduction_days",
                    "reason",
                ]
            ].head(8)
            st.dataframe(rescue_view, use_container_width=True, hide_index=True)

    with tab_c:
        st.subheader("Scenario C: Supplier Delivery Delay")
        st.write(
            "Simulate supplier transit disruption (extra lead-time days) and observe recalculated stockout risks, safety stock, and procurement priorities."
        )
        c_s1, c_s2 = st.columns(2)
        sel_sup = c_s1.selectbox("Affected Supplier", ["All Suppliers"] + sorted(sup_map.keys()), key="sim_c_sup")
        delay_days = c_s2.slider("Extra Delay (Days)", min_value=2, max_value=21, value=8, step=1, key="sim_c_days")

        if st.button("Run Scenario C (Apply Supplier Delay)", type="primary", key="run_sim_c"):
            sid = "ALL" if sel_sup == "All Suppliers" else sup_map[sel_sup]
            sim_bundle = apply_supplier_delay_scenario(baseline_bundle, extra_delay_days=delay_days, supplier_id=sid)
            st.session_state["active_bundle"] = sim_bundle
            st.session_state["scenario_label"] = f"Scenario C: +{delay_days}d Supplier Delay ({sel_sup})"
            st.rerun()

        merged_c = baseline_analysis.procurement_df[
            ["facility_id", "facility_name", "medicine_id", "medicine_name", "lead_time_days", "reorder_point", "recommended_purchase_qty", "procurement_priority"]
        ].merge(
            analysis.procurement_df[
                ["facility_id", "medicine_id", "lead_time_days", "reorder_point", "recommended_purchase_qty", "procurement_priority"]
            ],
            on=["facility_id", "medicine_id"],
            suffixes=("_baseline", "_current"),
        )
        changed_c = merged_c[
            (merged_c["lead_time_days_baseline"] != merged_c["lead_time_days_current"])
            | (merged_c["recommended_purchase_qty_baseline"] != merged_c["recommended_purchase_qty_current"])
            | (merged_c["procurement_priority_baseline"] != merged_c["procurement_priority_current"])
        ]
        if not changed_c.empty:
            st.markdown("##### Impacted Procurement & Lead-Time Calculations")
            show_c = changed_c[
                [
                    "facility_name",
                    "medicine_name",
                    "lead_time_days_baseline",
                    "lead_time_days_current",
                    "reorder_point_baseline",
                    "reorder_point_current",
                    "recommended_purchase_qty_baseline",
                    "recommended_purchase_qty_current",
                    "procurement_priority_baseline",
                    "procurement_priority_current",
                ]
            ].head(12)
            st.dataframe(show_c, use_container_width=True, hide_index=True)
