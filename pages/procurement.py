"""Page 5: Intelligent Procurement."""

from __future__ import annotations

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


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "Intelligent Procurement Engine",
        "Reorder-point optimization combining lead-time demand, safety stock, incoming orders, rescue-transfer offsets, and near-expiry safeguards.",
    )

    df = analysis.procurement_df
    if df.empty:
        st.warning("No procurement data available.")
        return

    urgent = df[df["procurement_priority"].isin(["Critical", "High"])]
    total_po_units = int(df["recommended_purchase_qty"].sum())
    total_po_cost = float(df["estimated_order_cost_usd"].sum())
    prevented_cnt = int(
        df["order_status"].isin(
            ["Covered by Incoming Order", "Suppressed (Near-Expiry Surplus)", "Offset by Medicine Rescue Transfer"]
        ).sum()
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Urgent PO Alerts", f"{len(urgent)}", "Critical + High priority orders", "#B91C1C")
    with c2:
        render_kpi_card("Recommended Order Qty", f"{total_po_units:,}", "Respecting supplier MOQs", "#0F766E")
    with c3:
        render_kpi_card("Est. Procurement Cost", f"${total_po_cost:,.2f}", "Simulated purchase estimate", "#0369A1")
    with c4:
        render_kpi_card("Duplicate/Waste POs Prevented", f"{prevented_cnt}", "Covered by PO, rescue, or expiry hold", "#0F766E")

    st.markdown("---")
    orders_needed = df[df["recommended_purchase_qty"] > 0].copy()
    ch1, ch2 = st.columns(2)

    with ch1:
        st.subheader("Top Recommended Purchase Orders by Estimated Cost")
        if not orders_needed.empty:
            top_po = orders_needed.sort_values("estimated_order_cost_usd", ascending=False).head(10).copy()
            top_po["item_label"] = top_po["facility_name"].str.slice(0, 16) + " — " + top_po["medicine_name"].str.slice(0, 18)
            fig = px.bar(
                top_po,
                x="estimated_order_cost_usd",
                y="item_label",
                orientation="h",
                color="procurement_priority",
                color_discrete_map=RISK_COLORS,
                hover_data=["recommended_purchase_qty", "supplier_name", "lead_time_days"],
                labels={"estimated_order_cost_usd": "Estimated Order Cost (USD)", "item_label": "Facility — Medicine", "procurement_priority": "Priority"},
            )
            fig.update_layout(height=360, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Accessible chart summary: Horizontal bars show the 10 largest recommended orders by cost and priority.")
        else:
            st.success("No new purchase orders are currently needed.")

    with ch2:
        st.subheader("Procurement Status Breakdown")
        status_counts = df.groupby("order_status", as_index=False).size()
        fig_s = px.bar(
            status_counts,
            x="order_status",
            y="size",
            text="size",
            color="order_status",
            labels={"order_status": "Order Status", "size": "Facility-Medicine Count"},
        )
        fig_s.update_traces(textposition="outside")
        fig_s.update_layout(height=360, showlegend=False, xaxis_tickangle=-20, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_s, use_container_width=True)
        st.caption("Accessible chart summary: Count of items by procurement action status, including suppressed duplicate orders.")

    st.markdown("---")
    st.subheader("Procurement Decision Table")
    filtered = apply_common_filters(df, key_prefix="proc", risk_col="procurement_priority")
    if filtered is not None and not filtered.empty:
        view = filtered[
            [
                "facility_name",
                "medicine_name",
                "supplier_name",
                "lead_time_days",
                "usable_stock",
                "incoming_order_qty",
                "inbound_rescue_qty",
                "reorder_point",
                "estimated_days_remaining",
                "recommended_purchase_qty",
                "estimated_order_cost_usd",
                "procurement_priority",
                "order_status",
                "procurement_reason",
            ]
        ].copy()
        view["procurement_priority"] = view["procurement_priority"].apply(format_risk_text)
        view.columns = [
            "Facility",
            "Medicine",
            "Supplier",
            "Lead Time (d)",
            "Usable Stock",
            "Incoming PO",
            "Inbound Rescue",
            "Reorder Point",
            "Days Left",
            "Rec. Order Qty",
            "Est. Cost ($)",
            "Priority",
            "Status",
            "Explanation",
        ]
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv_download_button(filtered, "Download Procurement Plan (CSV)", "medpulse_procurement_plan.csv", "proc_dl")
    else:
        st.info("No procurement records match your filters.")
