"""Page 3: Medicine Expiry Intelligence (FEFO)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot
from modules.data_loader import DataBundle
from modules.ui_helpers import (
    apply_common_filters,
    csv_download_button,
    format_risk_text,
    render_kpi_card,
    render_page_header,
)


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "Medicine Expiry Intelligence (FEFO)",
        "First-Expiry, First-Out batch monitoring across 30/60/90-day horizons, wastage risk estimation, and transfer eligibility safeguards.",
    )

    exp_df = analysis.expiry_df
    summary = analysis.expiry_summary

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Expiring <= 30 Days",
            f"{summary['within_30d_units']:,} units",
            f"Est. value: ${summary['within_30d_value_usd']:,.2f}",
            "#B91C1C",
        )
    with c2:
        render_kpi_card(
            "Expiring <= 60 Days",
            f"{summary['within_60d_units']:,} units",
            f"Est. value: ${summary['within_60d_value_usd']:,.2f}",
            "#C2410C",
        )
    with c3:
        render_kpi_card(
            "Expiring <= 90 Days",
            f"{summary['within_90d_units']:,} units",
            f"Est. value: ${summary['within_90d_value_usd']:,.2f}",
            "#A16207",
        )
    with c4:
        render_kpi_card(
            "Est. Potential Wastage",
            f"{summary['total_potential_wastage_units']:,} units",
            f"${summary['total_potential_wastage_value_usd']:,.2f} unabsorbed by local demand",
            "#7F1D1D",
        )

    if summary["expired_units"] > 0:
        st.error(
            f"**Quarantine Alert:** {summary['expired_units']} expired unit(s) "
            f"(${summary['expired_value_usd']:,.2f}) detected in inventory. Expired or <7-day batches are "
            "automatically blocked from inter-facility redistribution."
        )

    st.markdown("---")
    near_df = exp_df[exp_df["days_to_expiry"] <= 90].copy()
    ch1, ch2 = st.columns(2)

    with ch1:
        st.subheader("Near-Expiry Value at Risk by Facility")
        if not near_df.empty:
            fac_exp = (
                near_df.groupby(["facility_name", "expiry_window"], as_index=False)["batch_value_usd"]
                .sum()
            )
            fig = px.bar(
                fac_exp,
                x="facility_name",
                y="batch_value_usd",
                color="expiry_window",
                color_discrete_map={
                    "Expired": "#7F1D1D",
                    "0-30 Days": "#B91C1C",
                    "31-60 Days": "#C2410C",
                    "61-90 Days": "#A16207",
                },
                labels={"facility_name": "Facility", "batch_value_usd": "Value at Risk (USD)", "expiry_window": "Window"},
            )
            fig.update_layout(height=350, xaxis_tickangle=-20, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Accessible chart summary: USD value of batches expiring within 90 days (or already expired) per facility.")

    with ch2:
        st.subheader("Top Batches by Potential Wastage Value")
        top_waste = exp_df[exp_df["potential_wastage_units"] > 0].head(10).copy()
        if not top_waste.empty:
            top_waste["batch_label"] = top_waste["medicine_name"].str.slice(0, 20) + " (" + top_waste["batch_number"] + ")"
            fig_w = px.bar(
                top_waste,
                x="potential_wastage_value_usd",
                y="batch_label",
                orientation="h",
                color="action_priority",
                color_discrete_map={"Critical": "#B91C1C", "High": "#C2410C", "Medium": "#A16207", "Low": "#0F766E"},
                labels={"potential_wastage_value_usd": "Potential Wastage Value (USD)", "batch_label": "Medicine Batch", "action_priority": "Priority"},
            )
            fig_w.update_layout(height=350, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_w, use_container_width=True)
            st.caption("Accessible chart summary: Batches with the highest projected wastage value before expiry under local demand.")
        else:
            st.success("No unabsorbed wastage projected across active batches.")

    st.markdown("---")
    st.subheader("FEFO Batch Schedule & Action Recommendations")
    window_filter = st.radio(
        "Expiry Window Scope",
        ["All Active Batches", "Expired & <= 90 Days", "Expired & <= 30 Days"],
        horizontal=True,
        key="exp_scope",
    )
    scoped_df = exp_df.copy()
    if window_filter == "Expired & <= 90 Days":
        scoped_df = scoped_df[scoped_df["days_to_expiry"] <= 90]
    elif window_filter == "Expired & <= 30 Days":
        scoped_df = scoped_df[scoped_df["days_to_expiry"] <= 30]

    filtered = apply_common_filters(scoped_df, key_prefix="exp", risk_col="action_priority")
    if filtered is not None and not filtered.empty:
        view = filtered[
            [
                "facility_name",
                "medicine_name",
                "batch_number",
                "fefo_rank",
                "quantity_on_hand",
                "unit",
                "expiry_date",
                "days_to_expiry",
                "expiry_window",
                "potential_wastage_units",
                "potential_wastage_value_usd",
                "is_transfer_eligible",
                "action_priority",
                "recommended_action",
            ]
        ].copy()
        view["action_priority"] = view["action_priority"].apply(format_risk_text)
        view["is_transfer_eligible"] = view["is_transfer_eligible"].map({True: "Eligible (>=7d)", False: "Blocked (<7d / Expired)"})
        view.columns = [
            "Facility",
            "Medicine",
            "Batch #",
            "FEFO Rank",
            "Qty",
            "Unit",
            "Expiry Date",
            "Days Left",
            "Window",
            "Est. Wastage Units",
            "Est. Wastage ($)",
            "Transfer Eligibility",
            "Priority",
            "Recommended Action",
        ]
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv_download_button(filtered, "Download FEFO Expiry Report (CSV)", "medpulse_expiry_fefo_report.csv", "exp_dl")
    else:
        st.info("No batches match the selected criteria.")
