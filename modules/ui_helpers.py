"""Shared UI styling, accessible risk badges, KPI cards, and chart helpers."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st


RISK_COLORS = {
    "Critical": "#B91C1C",  # High-contrast crimson
    "High": "#C2410C",      # High-contrast burnt orange
    "Medium": "#A16207",    # High-contrast amber
    "Low": "#0F766E",       # Healthcare teal
    "Monitor": "#0369A1",   # Slate blue
    "No Action": "#475569", # Neutral slate
}

RISK_LABELS = {
    "Critical": "[CRITICAL]",
    "High": "[HIGH]",
    "Medium": "[MEDIUM]",
    "Low": "[LOW]",
    "Monitor": "[MONITOR]",
    "No Action": "[OK]",
}


def inject_custom_css() -> None:
    """Apply clean, high-contrast healthcare analytics styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .mp-hero {
            background: linear-gradient(135deg, #0F766E 0%, #0E4D64 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 118, 110, 0.16);
        }
        .mp-hero h1 {
            color: #FFFFFF;
            font-size: 1.65rem;
            margin: 0 0 0.25rem 0;
            font-weight: 700;
        }
        .mp-hero p {
            color: #E2E8F0;
            margin: 0;
            font-size: 0.96rem;
        }
        .mp-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .mp-kpi-label {
            color: #475569;
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .mp-kpi-value {
            color: #0F172A;
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .mp-kpi-sub {
            color: #64748B;
            font-size: 0.80rem;
            margin-top: 0.25rem;
        }
        .mp-badge {
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            border: 1px solid transparent;
        }
        .mp-badge-Critical { background: #FEE2E2; color: #991B1B; border-color: #FCA5A5; }
        .mp-badge-High { background: #FFEDD5; color: #9A3412; border-color: #FDBA74; }
        .mp-badge-Medium { background: #FEF3C7; color: #854D0E; border-color: #FCD34D; }
        .mp-badge-Low { background: #CCFBF1; color: #115E59; border-color: #5EEAD4; }
        .mp-badge-Monitor { background: #E0F2FE; color: #075985; border-color: #7DD3FC; }
        .mp-sim-banner {
            background: #FEF3C7;
            border: 1px solid #F59E0B;
            color: #78350F;
            padding: 0.65rem 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            font-size: 0.90rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="mp-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent: Optional[str] = None) -> None:
    border_style = f"border-left: 4px solid {accent};" if accent else ""
    st.markdown(
        f"""
        <div class="mp-card" style="{border_style}">
            <div class="mp-kpi-label">{label}</div>
            <div class="mp-kpi-value">{value}</div>
            <div class="mp-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_risk_text(level: str) -> str:
    return f"{RISK_LABELS.get(level, '')} {level}".strip()


def apply_common_filters(
    df: pd.DataFrame,
    key_prefix: str,
    risk_col: Optional[str] = None,
    facility_col: str = "facility_name",
    medicine_col: str = "medicine_name",
) -> pd.DataFrame:
    """Render accessible Facility, Medicine, Risk, and Search filters."""
    if df is None or df.empty:
        return df

    cols = st.columns([1.2, 1.2, 1.0, 1.3] if risk_col else [1.3, 1.3, 1.5])
    fac_opts = ["All Facilities"] + sorted(df[facility_col].dropna().unique().tolist())
    med_opts = ["All Medicines"] + sorted(df[medicine_col].dropna().unique().tolist())

    sel_fac = cols[0].selectbox("Filter by Facility", fac_opts, key=f"{key_prefix}_fac")
    sel_med = cols[1].selectbox("Filter by Medicine", med_opts, key=f"{key_prefix}_med")

    if risk_col and risk_col in df.columns:
        risk_opts = ["All Levels"] + [
            r for r in ["Critical", "High", "Medium", "Low", "Monitor", "No Action"] if r in df[risk_col].unique()
        ]
        sel_risk = cols[2].selectbox("Filter by Risk / Priority", risk_opts, key=f"{key_prefix}_risk")
        search_q = cols[3].text_input("Search table", placeholder="Type facility, medicine, or reason...", key=f"{key_prefix}_q")
    else:
        sel_risk = "All Levels"
        search_q = cols[2].text_input("Search table", placeholder="Type facility, medicine, or ID...", key=f"{key_prefix}_q")

    filtered = df.copy()
    if sel_fac != "All Facilities":
        filtered = filtered[filtered[facility_col] == sel_fac]
    if sel_med != "All Medicines":
        filtered = filtered[filtered[medicine_col] == sel_med]
    if risk_col and sel_risk != "All Levels":
        filtered = filtered[filtered[risk_col] == sel_risk]
    if search_q.strip():
        q = search_q.strip().lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered = filtered[mask]
    return filtered


def csv_download_button(df: pd.DataFrame, label: str, filename: str, key: str) -> None:
    if df is None or df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )
