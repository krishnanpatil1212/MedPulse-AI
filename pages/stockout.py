"""Page 2: Predictive Stockout Intelligence."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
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
        "Predictive Stockout Intelligence",
        "Historical consumption forecasting, dynamic safety stock, lead-time comparison, and transparent data-quality confidence.",
    )

    df = analysis.stockout_df
    if df.empty:
        st.warning("No stockout forecast records available.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Critical Risk", str(int((df["risk_level"] == "Critical").sum())), "Days left <= lead time", "#B91C1C")
    with c2:
        render_kpi_card("High Risk", str(int((df["risk_level"] == "High").sum())), "Near or below safety stock", "#C2410C")
    with c3:
        render_kpi_card("Medium Risk", str(int((df["risk_level"] == "Medium").sum())), "Monitor within 14d + lead time", "#A16207")
    with c4:
        low_conf = int((df["forecast_confidence"] == "Low").sum())
        render_kpi_card("Low-Confidence Items", str(low_conf), "<21 days historical consumption", "#475569")

    st.markdown("---")
    left, right = st.columns([1.25, 1.0])

    with left:
        st.subheader("Most Urgent Projected Stockouts (Days Left vs Lead Time)")
        urgent = df[df["days_until_stockout"] < 60].head(14).copy()
        if not urgent.empty:
            urgent["label"] = urgent["facility_name"].str.slice(0, 18) + " — " + urgent["medicine_name"].str.slice(0, 20)
            fig = px.bar(
                urgent,
                x="days_until_stockout",
                y="label",
                orientation="h",
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                text="days_until_stockout",
                hover_data=["lead_time_days", "usable_stock", "forecast_daily_consumption", "forecast_confidence"],
                labels={"days_until_stockout": "Estimated Days Until Stockout", "label": "Facility — Medicine", "risk_level": "Risk"},
            )
            fig.update_layout(height=420, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Accessible chart summary: Horizontal bars show the 14 shortest supply runways colored and labeled by risk.")
        else:
            st.success("All monitored items currently have 60+ days of projected supply.")

    with right:
        st.subheader("90-Day Consumption Trend Drill-Down")
        fac_names = sorted(df["facility_name"].unique().tolist())
        sel_fac_name = st.selectbox("Select Facility", fac_names, key="stk_drill_fac")
        med_options = sorted(df[df["facility_name"] == sel_fac_name]["medicine_name"].unique().tolist())
        sel_med_name = st.selectbox("Select Medicine", med_options, key="stk_drill_med")

        row = df[(df["facility_name"] == sel_fac_name) & (df["medicine_name"] == sel_med_name)].iloc[0]
        hist = bundle.consumption_history[
            (bundle.consumption_history["facility_id"] == row["facility_id"])
            & (bundle.consumption_history["medicine_id"] == row["medicine_id"])
        ].copy()

        if not hist.empty:
            hist["date_dt"] = pd.to_datetime(hist["date"])
            hist = hist.sort_values("date_dt")
            hist["rolling_7d"] = hist["units_consumed"].rolling(7, min_periods=1).mean()

            fig_h = go.Figure()
            fig_h.add_trace(
                go.Scatter(
                    x=hist["date_dt"],
                    y=hist["units_consumed"],
                    mode="lines",
                    name="Daily Consumption",
                    line=dict(color="#94A3B8", width=1.4),
                )
            )
            fig_h.add_trace(
                go.Scatter(
                    x=hist["date_dt"],
                    y=hist["rolling_7d"],
                    mode="lines",
                    name="7-Day Moving Avg",
                    line=dict(color="#0F766E", width=2.5),
                )
            )
            fig_h.update_layout(
                height=265,
                margin=dict(l=10, r=10, t=20, b=20),
                xaxis_title="Date",
                yaxis_title=f"Units ({row['unit']})",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_h, use_container_width=True)

        st.info(
            f"**Risk:** {format_risk_text(row['risk_level'])} | "
            f"**Confidence:** {row['forecast_confidence']} ({row['data_quality_note']})\n\n"
            f"**Trend:** {row['trend_label']} | **Safety Stock:** {row['safety_stock']} {row['unit']}\n\n"
            f"**Explanation:** {row['prediction_reason']}"
        )

    st.markdown("---")
    st.subheader("Complete Stockout Forecast & Data-Quality Table")
    filtered = apply_common_filters(df, key_prefix="stk", risk_col="risk_level")
    if filtered is not None and not filtered.empty:
        view = filtered[
            [
                "facility_name",
                "medicine_name",
                "usable_stock",
                "unit",
                "avg_daily_consumption",
                "forecast_daily_consumption",
                "trend_label",
                "safety_stock",
                "lead_time_days",
                "days_until_stockout",
                "predicted_stockout_date",
                "risk_level",
                "forecast_confidence",
                "history_days",
                "prediction_reason",
            ]
        ].copy()
        view["risk_level"] = view["risk_level"].apply(format_risk_text)
        view.columns = [
            "Facility",
            "Medicine",
            "Usable Stock",
            "Unit",
            "Hist. Avg/Day",
            "Forecast/Day",
            "Trend",
            "Safety Stock",
            "Lead Time (d)",
            "Days Left",
            "Est. Stockout Date",
            "Risk Status",
            "Confidence",
            "History Days",
            "Prediction Reason",
        ]
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv_download_button(filtered, "Download Stockout Forecasts (CSV)", "medpulse_stockout_forecasts.csv", "stk_dl")
    else:
        st.info("No forecast rows match your filters.")
