"""Page 1: Executive Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot
from modules.data_loader import DataBundle
from modules.ui_helpers import (
    RISK_COLORS,
    apply_common_filters,
    csv_download_button,
    format_risk_text,
    render_kpi_card,
    render_page_header,
)


def _compute_overall_supply_risk(stockout_df: pd.DataFrame) -> tuple[str, str]:
    if stockout_df.empty:
        return "Low", "No active supply records evaluated."
    crit = int((stockout_df["risk_level"] == "Critical").sum())
    high = int((stockout_df["risk_level"] == "High").sum())
    total = len(stockout_df)
    ratio = (crit * 2 + high) / max(1, total)
    if crit >= 4 or ratio >= 0.25:
        return "Critical", f"{crit} critical and {high} high-risk items require immediate action."
    if crit >= 1 or high >= 3:
        return "High", f"{crit} critical and {high} high-risk items detected across the network."
    if high >= 1:
        return "Medium", f"{high} high-risk item(s) require proactive monitoring."
    return "Low", "All monitored facility inventories are within safe thresholds."


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "MedPulse AI — Executive Supply Dashboard",
        "Predict. Prevent. Redistribute. | Real-time regional visibility across facilities, stockout risk, expiry exposure, and rescue transfers.",
    )

    stock_df = analysis.stockout_df
    exp_sum = analysis.expiry_summary
    redist_df = analysis.redistribution_df
    proc_df = analysis.procurement_df

    total_facilities = int(bundle.facilities["facility_id"].nunique())
    total_medicines = int(bundle.medicines["medicine_id"].nunique())
    total_units = int(bundle.inventory["quantity_on_hand"].sum())
    critical_alerts = int((stock_df["risk_level"] == "Critical").sum()) if not stock_df.empty else 0
    near_expiry_units = int(exp_sum.get("within_90d_units", 0))
    pending_transfers = int(len(redist_df)) if redist_df is not None else 0
    procurement_alerts = (
        int(proc_df["procurement_priority"].isin(["Critical", "High", "Medium"]).sum())
        if not proc_df.empty
        else 0
    )
    overall_risk, risk_desc = _compute_overall_supply_risk(stock_df)

    # Row 1 KPIs (4 cards)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Facilities", f"{total_facilities}", "Connected regional health nodes", "#0F766E")
    with c2:
        render_kpi_card("Total Medicines", f"{total_medicines}", "Essential formulary tracked", "#0369A1")
    with c3:
        render_kpi_card("Total Inventory Units", f"{total_units:,}", f"Snapshot date: {bundle.reference_date}", "#0F766E")
    with c4:
        render_kpi_card(
            "Overall Supply Risk",
            format_risk_text(overall_risk),
            risk_desc,
            RISK_COLORS.get(overall_risk, "#0F766E"),
        )

    # Row 2 KPIs (4 cards)
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card("Critical Stock Alerts", f"{critical_alerts}", "Stock <= supplier lead time", "#B91C1C")
    with c6:
        render_kpi_card(
            "Near-Expiry Units (<=90d)",
            f"{near_expiry_units:,}",
            f"${exp_sum.get('within_90d_value_usd', 0.0):,.2f} value at risk",
            "#C2410C",
        )
    with c7:
        render_kpi_card(
            "Pending Rescue Transfers",
            f"{pending_transfers}",
            "Feasible Medicine Rescue matches",
            "#0F766E",
        )
    with c8:
        render_kpi_card(
            "Procurement Alerts",
            f"{procurement_alerts}",
            "Items at or below reorder point",
            "#A16207",
        )

    st.markdown("---")

    # Interactive Charts Row
    ch1, ch2 = st.columns(2)

    with ch1:
        st.subheader("Facility Supply Risk Comparison")
        if not stock_df.empty:
            risk_counts = (
                stock_df.groupby(["facility_name", "risk_level"])
                .size()
                .reset_index(name="medicine_count")
            )
            fig_fac = px.bar(
                risk_counts,
                x="facility_name",
                y="medicine_count",
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                category_orders={"risk_level": ["Critical", "High", "Medium", "Low"]},
                barmode="stack",
                labels={"facility_name": "Facility", "medicine_count": "Medicine Count", "risk_level": "Risk Level"},
                title="Inventory Risk Distribution by Facility",
            )
            fig_fac.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=20), xaxis_tickangle=-20)
            st.plotly_chart(fig_fac, use_container_width=True)
            st.caption("Accessible chart summary: Stacked bars show Critical, High, Medium, and Low stockout risk counts per facility.")

    with ch2:
        st.subheader("Expiry Risk Horizon (FEFO Batches)")
        exp_df = analysis.expiry_df
        if not exp_df.empty:
            win_df = (
                exp_df.groupby(["expiry_window", "window_rank"], as_index=False)
                .agg(units=("quantity_on_hand", "sum"), value_usd=("batch_value_usd", "sum"))
                .sort_values("window_rank")
            )
            fig_exp = px.bar(
                win_df,
                x="expiry_window",
                y="units",
                text="units",
                color="expiry_window",
                color_discrete_map={
                    "Expired": "#7F1D1D",
                    "0-30 Days": "#B91C1C",
                    "31-60 Days": "#C2410C",
                    "61-90 Days": "#A16207",
                    ">90 Days": "#0F766E",
                },
                labels={"expiry_window": "Expiry Window", "units": "Units on Hand"},
                title="Units Across Expiry Horizons",
            )
            fig_exp.update_traces(textposition="outside")
            fig_exp.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_exp, use_container_width=True)
            st.caption("Accessible chart summary: Units grouped into Expired, 0-30, 31-60, 61-90, and >90 day shelf-life buckets.")

    st.markdown("---")
    st.subheader("Network Medicine Inventory & Risk Explorer")

    filtered = apply_common_filters(stock_df, key_prefix="dash", risk_col="risk_level")
    if filtered is not None and not filtered.empty:
        display_df = filtered[
            [
                "facility_name",
                "medicine_name",
                "category",
                "usable_stock",
                "unit",
                "forecast_daily_consumption",
                "safety_stock",
                "days_until_stockout",
                "predicted_stockout_date",
                "risk_level",
                "forecast_confidence",
                "incoming_order_qty",
            ]
        ].copy()
        display_df["risk_level"] = display_df["risk_level"].apply(format_risk_text)
        display_df.columns = [
            "Facility",
            "Medicine",
            "Category",
            "Usable Stock",
            "Unit",
            "Daily Demand",
            "Safety Stock",
            "Days Left",
            "Est. Stockout Date",
            "Risk Status",
            "Forecast Confidence",
            "Incoming PO",
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        csv_download_button(
            filtered,
            label="Download Filtered Supply Report (CSV)",
            filename="medpulse_executive_supply_report.csv",
            key="dash_dl_csv",
        )
    else:
        st.info("No records match the selected filters.")
