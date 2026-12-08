"""MedPulse AI — Predict. Prevent. Redistribute.

Main Streamlit application entrypoint.
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot, run_full_analysis
from modules.data_generator import generate_all_datasets
from modules.data_loader import DataBundle, load_data_bundle
from modules.gemini_service import get_gemini_status
from modules.ui_helpers import inject_custom_css
from pages import (
    dashboard,
    data_management,
    decisions,
    expiry,
    impact,
    procurement,
    redistribution,
    simulator,
    stockout,
)


st.set_page_config(
    page_title="MedPulse AI | Healthcare Supply Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = {
    "Executive Dashboard": dashboard.render,
    "Predictive Stockout Intelligence": stockout.render,
    "Expiry Intelligence": expiry.render,
    "Medicine Rescue Network": redistribution.render,
    "Procurement Intelligence": procurement.render,
    "AI Decision Center": decisions.render,
    "Impact Center": impact.render,
    "Scenario Simulator": simulator.render,
    "Data Management": data_management.render,
}


@st.cache_data(show_spinner=False)
def _load_baseline_bundle() -> tuple[DataBundle, list[str]]:
    data_dir = Path("data")
    required = ["facilities.csv", "suppliers.csv", "medicines.csv", "inventory.csv", "consumption_history.csv"]
    if not all((data_dir / name).exists() for name in required):
        generate_all_datasets(output_dir=data_dir)
    return load_data_bundle(data_dir=data_dir)


def _init_session_state() -> None:
    baseline, warnings = _load_baseline_bundle()
    if "baseline_bundle" not in st.session_state:
        st.session_state["baseline_bundle"] = baseline.copy()
        st.session_state["baseline_warnings"] = warnings
    if "baseline_analysis" not in st.session_state:
        st.session_state["baseline_analysis"] = run_full_analysis(st.session_state["baseline_bundle"])
    if "active_bundle" not in st.session_state:
        st.session_state["active_bundle"] = baseline.copy()
    if "scenario_label" not in st.session_state:
        st.session_state["scenario_label"] = "Baseline Demo Dataset"
    if "transfer_log" not in st.session_state:
        st.session_state["transfer_log"] = []


def main() -> None:
    inject_custom_css()
    _init_session_state()

    active_bundle: DataBundle = st.session_state["active_bundle"]
    analysis: AnalysisSnapshot = run_full_analysis(active_bundle)

    with st.sidebar:
        st.markdown("## MedPulse AI")
        st.caption("**Predict. Prevent. Redistribute.**")
        st.markdown("---")

        selected_page = st.radio(
            "Navigation",
            list(PAGES.keys()),
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        scenario_label = st.session_state.get("scenario_label", "Baseline Demo Dataset")
        st.markdown(f"**Dataset Mode:**\n{scenario_label}")
        st.markdown(f"**Snapshot Date:** `{active_bundle.reference_date.isoformat()}`")

        gemini_ready, _ = get_gemini_status()
        st.markdown(
            f"**AI Engine:** {'Gemini SDK + Rules' if gemini_ready else 'Deterministic Offline'}"
        )

        if scenario_label != "Baseline Demo Dataset" or st.session_state.get("transfer_log"):
            if st.button("Reset Demo Dataset", use_container_width=True, key="sidebar_reset"):
                st.session_state["active_bundle"] = st.session_state["baseline_bundle"].copy()
                st.session_state["scenario_label"] = "Baseline Demo Dataset"
                st.session_state["transfer_log"] = []
                st.rerun()

        st.markdown("---")
        st.caption("Simulated synthetic healthcare data only. Zero patient-identifiable data.")

    if st.session_state.get("scenario_label", "Baseline Demo Dataset") != "Baseline Demo Dataset":
        st.markdown(
            f"<div class='mp-sim-banner'>Active Simulation: {st.session_state['scenario_label']} — "
            "All forecasts, expiry alerts, transfers, and impact figures reflect this scenario.</div>",
            unsafe_allow_html=True,
        )

    render_fn = PAGES[selected_page]
    render_fn(active_bundle, analysis)


if __name__ == "__main__":
    main()
