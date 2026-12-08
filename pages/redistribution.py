"""Page 4: Medicine Rescue Network (Smart Redistribution Engine)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot
from modules.data_loader import DataBundle
from modules.redistribution import apply_transfer_to_bundle
from modules.ui_helpers import (
    csv_download_button,
    format_risk_text,
    render_kpi_card,
    render_page_header,
)


def _build_rescue_network_map(bundle: DataBundle, redist_df, stock_df) -> go.Figure:
    fac_df = bundle.facilities.copy()

    # Classify each facility's dominant role for visual clarity
    donors = set(redist_df["donor_facility_id"].unique()) if not redist_df.empty else set()
    recipients = set(redist_df["recipient_facility_id"].unique()) if not redist_df.empty else set()

    roles = []
    colors = []
    for fid in fac_df["facility_id"]:
        if fid in recipients and fid in donors:
            roles.append("Donor & Recipient")
            colors.append("#0369A1")
        elif fid in recipients:
            roles.append("Shortage Recipient")
            colors.append("#B91C1C")
        elif fid in donors:
            roles.append("Surplus Donor")
            colors.append("#0F766E")
        else:
            roles.append("Balanced Facility")
            colors.append("#64748B")

    fac_df["network_role"] = roles
    fac_df["marker_color"] = colors

    fig = go.Figure()

    # Draw directed redistribution arcs (simulated routes)
    if not redist_df.empty:
        for row in redist_df.itertuples(index=False):
            line_color = "#C2410C" if row.is_expiry_rescue else "#0F766E"
            dash_style = "solid" if row.is_expiry_rescue else "dot"
            mid_lat = (row.donor_lat + row.recipient_lat) / 2.0
            mid_lon = (row.donor_lon + row.recipient_lon) / 2.0

            fig.add_trace(
                go.Scattergeo(
                    lat=[row.donor_lat, row.recipient_lat],
                    lon=[row.donor_lon, row.recipient_lon],
                    mode="lines",
                    line=dict(width=2.6, color=line_color, dash=dash_style),
                    hoverinfo="text",
                    text=(
                        f"{row.transfer_id}: {row.medicine_name}<br>"
                        f"{row.donor_facility_name} -> {row.recipient_facility_name}<br>"
                        f"Qty: {row.transfer_qty} {row.unit} | Simulated: {row.estimated_distance_km} km (~{row.estimated_transport_hours}h)"
                    ),
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scattergeo(
                    lat=[mid_lat],
                    lon=[mid_lon],
                    mode="markers",
                    marker=dict(size=7, color=line_color, symbol="diamond"),
                    hoverinfo="text",
                    text=f"{row.transfer_id}: {row.transfer_qty} {row.unit} {row.medicine_name}",
                    showlegend=False,
                )
            )

    # Plot facility markers by role for legend clarity
    for role_name, color in [
        ("Surplus Donor", "#0F766E"),
        ("Shortage Recipient", "#B91C1C"),
        ("Donor & Recipient", "#0369A1"),
        ("Balanced Facility", "#64748B"),
    ]:
        sub = fac_df[fac_df["network_role"] == role_name]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scattergeo(
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers+text",
                name=role_name,
                text=sub["facility_name"].str.replace(" Hospital", "").str.replace(" Health Center", ""),
                textposition="top center",
                marker=dict(size=14, color=color, line=dict(width=1.5, color="#FFFFFF")),
                hovertext=[
                    f"{r.facility_name} ({r.facility_type})<br>Region: {r.region}<br>Cold Chain: {'Yes' if r.cold_chain_capable else 'No'}"
                    for r in sub.itertuples(index=False)
                ],
                hoverinfo="text",
            )
        )

    min_lat = float(fac_df["latitude"].min()) - 0.65
    max_lat = float(fac_df["latitude"].max()) + 0.65
    min_lon = float(fac_df["longitude"].min()) - 0.85
    max_lon = float(fac_df["longitude"].max()) + 0.85

    fig.update_geos(
        projection_type="mercator",
        lataxis_range=[min_lat, max_lat],
        lonaxis_range=[min_lon, max_lon],
        showland=True,
        landcolor="#F1F5F9",
        showocean=True,
        oceancolor="#E0F2FE",
        showcountries=True,
        countrycolor="#CBD5E1",
        showlakes=True,
        lakecolor="#E0F2FE",
        resolution=50,
    )
    fig.update_layout(
        height=440,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0),
    )
    return fig


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "Medicine Rescue Network — Smart Redistribution",
        "Matches near-expiry & surplus batches with shortage-risk clinics while protecting donor safety stock and cold-chain constraints.",
    )

    redist_df = analysis.redistribution_df
    st.caption(
        "Note: All distances (Haversine coordinate calculation), road transit times, and shortage reductions are **simulated operational estimates**."
    )

    total_matches = int(len(redist_df)) if not redist_df.empty else 0
    total_units = int(redist_df["transfer_qty"].sum()) if not redist_df.empty else 0
    rescued_units = int(redist_df["rescued_from_expiry_units"].sum()) if not redist_df.empty else 0
    total_val = float(redist_df["estimated_value_usd"].sum()) if not redist_df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Feasible Rescue Matches", f"{total_matches}", "Safety-stock verified transfers", "#0F766E")
    with c2:
        render_kpi_card("Transferable Units", f"{total_units:,}", "Protecting donor reserves", "#0369A1")
    with c3:
        render_kpi_card("Rescued From Expiry", f"{rescued_units:,}", "Near-expiry units diverted", "#C2410C")
    with c4:
        render_kpi_card("Est. Transfer Value", f"${total_val:,.2f}", "Simulated medicine value", "#0F766E")

    st.markdown("---")
    st.subheader("Interactive Geographical Redistribution Map (Simulated Routes)")
    fig_map = _build_rescue_network_map(bundle, redist_df, analysis.stockout_df)
    st.plotly_chart(fig_map, use_container_width=True)
    st.caption(
        "Solid orange lines indicate near-expiry rescue transfers (<=90d shelf life); dotted teal lines indicate surplus balancing transfers."
    )

    st.markdown("---")
    st.subheader("Recommended Redistribution Transfers & Live Simulation")

    if redist_df.empty:
        st.success("No feasible pending transfers right now — all immediate shortages are either covered or lack safe donor surplus.")
    else:
        # Filter bar
        f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
        med_opts = ["All Medicines"] + sorted(redist_df["medicine_name"].unique().tolist())
        rec_opts = ["All Recipients"] + sorted(redist_df["recipient_facility_name"].unique().tolist())
        sel_med = f1.selectbox("Filter by Medicine", med_opts, key="red_med")
        sel_rec = f2.selectbox("Filter by Recipient", rec_opts, key="red_rec")
        only_rescue = f3.checkbox("Expiry Rescue Only (<=90d)", value=False, key="red_exp_only")

        filtered = redist_df.copy()
        if sel_med != "All Medicines":
            filtered = filtered[filtered["medicine_name"] == sel_med]
        if sel_rec != "All Recipients":
            filtered = filtered[filtered["recipient_facility_name"] == sel_rec]
        if only_rescue:
            filtered = filtered[filtered["is_expiry_rescue"] == True]

        if filtered.empty:
            st.info("No redistribution recommendations match your filters.")
        else:
            # Summary table
            view = filtered[
                [
                    "transfer_id",
                    "donor_facility_name",
                    "recipient_facility_name",
                    "recipient_risk_level",
                    "medicine_name",
                    "transfer_qty",
                    "unit",
                    "expiry_date",
                    "days_to_expiry",
                    "estimated_distance_km",
                    "estimated_transport_hours",
                    "expected_shortage_reduction_days",
                    "donor_post_transfer_stock",
                    "donor_safety_stock",
                ]
            ].copy()
            view["recipient_risk_level"] = view["recipient_risk_level"].apply(format_risk_text)
            view.columns = [
                "ID",
                "Donor Facility",
                "Recipient Facility",
                "Recipient Risk",
                "Medicine",
                "Transfer Qty",
                "Unit",
                "Expiry Date",
                "Days to Expiry",
                "Sim. Distance (km)",
                "Sim. Transit (hrs)",
                "Shortage Reduction (+d)",
                "Donor Post-Stock",
                "Donor Safety Stock",
            ]
            st.dataframe(view, use_container_width=True, hide_index=True)

            csv_download_button(
                filtered,
                "Download Redistribution Plan (CSV)",
                "medpulse_redistribution_plan.csv",
                "red_dl",
            )

            st.markdown("#### Inspect & Simulate Accepting a Transfer")
            for row in filtered.itertuples(index=False):
                rescue_badge = " | EXPIRY RESCUE" if row.is_expiry_rescue else ""
                with st.expander(
                    f"{row.transfer_id}: {row.transfer_qty} {row.unit} of {row.medicine_name} — "
                    f"{row.donor_facility_name} -> {row.recipient_facility_name} "
                    f"({format_risk_text(row.recipient_risk_level)}{rescue_badge})"
                ):
                    col_a, col_b = st.columns([2.2, 1.0])
                    with col_a:
                        st.markdown(
                            f"- **Batch & Expiry:** `{row.batch_number}` (Expires `{row.expiry_date}`, {row.days_to_expiry} days left)\n"
                            f"- **Simulated Logistics:** {row.estimated_distance_km:.1f} km | ~{row.estimated_transport_hours:.1f} hrs ({row.transport_constraint_note})\n"
                            f"- **Recipient Impact:** +{row.expected_shortage_reduction_days:.1f} days coverage "
                            f"({row.recipient_current_days:.1f}d -> {row.recipient_post_transfer_days:.1f}d)\n"
                            f"- **Donor Safety Protection:** Donor retains {row.donor_post_transfer_stock} {row.unit} "
                            f"(strictly above {row.donor_safety_stock} {row.unit} safety stock)\n"
                            f"- **Reason:** {row.reason}"
                        )
                    with col_b:
                        if st.button(
                            f"Simulate Accept {row.transfer_id}",
                            key=f"accept_{row.transfer_id}_{row.source_inventory_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            row_dict = row._asdict()
                            st.session_state["active_bundle"] = apply_transfer_to_bundle(bundle, row_dict)
                            st.session_state.setdefault("transfer_log", []).append(
                                {
                                    "transfer_id": row.transfer_id,
                                    "medicine_name": row.medicine_name,
                                    "qty": row.transfer_qty,
                                    "unit": row.unit,
                                    "donor": row.donor_facility_name,
                                    "recipient": row.recipient_facility_name,
                                    "shortage_days_added": row.expected_shortage_reduction_days,
                                    "rescued_units": row.rescued_from_expiry_units,
                                }
                            )
                            st.rerun()

    # Show simulated accepted transfer log if any
    transfer_log = st.session_state.get("transfer_log", [])
    if transfer_log:
        st.markdown("---")
        st.subheader("Simulated Accepted Transfers Log (Current Session)")
        st.dataframe(transfer_log, use_container_width=True, hide_index=True)
