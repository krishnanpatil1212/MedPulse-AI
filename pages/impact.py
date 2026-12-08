"""Page 7: Impact Center (Simulated Estimates)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot
from modules.data_loader import DataBundle
from modules.ui_helpers import csv_download_button, render_kpi_card, render_page_header


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "MedPulse AI — Impact Center",
        "Quantified before-and-after outcomes of predictive stockout prevention, FEFO expiry rescues, and smart procurement.",
    )

    st.warning(
        "**Simulated Estimate Disclaimer:** All impact metrics, wastage reductions, and financial savings below are "
        "**simulated estimates** calculated from the active synthetic dataset and modeled operational interventions — "
        "not verified real-world clinical or financial outcomes."
    )

    imp = analysis.impact

    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        render_kpi_card(
            "Potential Stockout Days Prevented (Sim.)",
            f"{imp['stockout_days_prevented']:.1f} days",
            "Added runway via Medicine Rescue Network",
            "#0F766E",
        )
    with r1c2:
        render_kpi_card(
            "Medicine Units Rescued From Expiry (Sim.)",
            f"{imp['medicine_units_rescued']:,}",
            "Near-expiry units reallocated before expiration",
            "#C2410C",
        )
    with r1c3:
        render_kpi_card(
            "Estimated Wastage Avoided (Sim.)",
            f"${imp['estimated_wastage_avoided_usd']:,.2f}",
            f"Units remaining at risk: {imp['wastage_after_units']:,} (down from {imp['wastage_before_units']:,})",
            "#0F766E",
        )

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        render_kpi_card(
            "Procurement Qty Optimized (Sim.)",
            f"{imp['procurement_quantity_optimized']:,} units",
            "Saved via rescue offsets, PO dedup & expiry holds",
            "#0369A1",
        )
    with r2c2:
        render_kpi_card(
            "Facilities Helped via Redistribution (Sim.)",
            f"{imp['facilities_helped']}",
            f"{imp['total_units_redistributed']:,} total units transferred",
            "#0F766E",
        )
    with r2c3:
        render_kpi_card(
            "Potential Financial Savings (Sim.)",
            f"${imp['potential_financial_savings_usd']:,.2f}",
            "Avoided wastage + optimized procurement value",
            "#0F766E",
        )

    st.markdown("---")
    comp_df = imp["comparison_df"]

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader("Before vs. After Operational Comparison (Simulated)")
        melted = comp_df.melt(
            id_vars=["Metric"],
            value_vars=["Before (Baseline)", "After (MedPulse AI)"],
            var_name="State",
            value_name="Value",
        )
        # Split non-USD count metrics for clean bar scale
        count_melted = melted[melted["Metric"] != "Estimated Wastage Exposure (USD)"]
        fig = px.bar(
            count_melted,
            x="Metric",
            y="Value",
            color="State",
            barmode="group",
            color_discrete_map={"Before (Baseline)": "#94A3B8", "After (MedPulse AI)": "#0F766E"},
            text="Value",
            title="Operational Risk & Wastage Reduction (Simulated)",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=370, xaxis_tickangle=-15, margin=dict(l=10, r=10, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Accessible chart summary: Side-by-side comparison showing reductions in critical alerts, high-risk items, and wastage units.")

    with col_right:
        st.subheader("Before-and-After Summary Table")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        summary_export = pd.DataFrame(
            [
                {"metric": k, "simulated_estimate": v}
                for k, v in imp.items()
                if k != "comparison_df"
            ]
        )
        csv_download_button(
            summary_export,
            "Download Impact Summary (CSV)",
            "medpulse_impact_estimates.csv",
            "imp_dl",
        )
