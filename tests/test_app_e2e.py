"""End-to-end Streamlit UI & full-dataset integration tests for MedPulse AI."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from modules.analytics_pipeline import run_full_analysis
from modules.data_loader import load_data_bundle


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_full_demo_dataset_consistency() -> None:
    bundle, warnings = load_data_bundle("data")
    assert warnings == []
    analysis = run_full_analysis(bundle)

    assert not analysis.stockout_df.empty
    assert not analysis.expiry_df.empty
    assert not analysis.redistribution_df.empty
    assert not analysis.procurement_df.empty
    assert not analysis.decisions_df.empty

    # Rescued units & value must never exceed baseline potential wastage
    assert analysis.impact["medicine_units_rescued"] <= analysis.impact["wastage_before_units"]
    assert analysis.impact["estimated_wastage_avoided_usd"] <= analysis.impact["wastage_before_usd"]

    # Every redistribution transfer must preserve donor safety stock
    assert (analysis.redistribution_df["donor_post_transfer_stock"] >= analysis.redistribution_df["donor_safety_stock"]).all()

    # Duplicate PO prevention must be active
    assert "Covered by Incoming Order" in set(analysis.procurement_df["order_status"])


def test_streamlit_all_nine_pages_render_without_error() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    pages = [
        "Executive Dashboard",
        "Predictive Stockout Intelligence",
        "Expiry Intelligence",
        "Medicine Rescue Network",
        "Procurement Intelligence",
        "AI Decision Center",
        "Impact Center",
        "Scenario Simulator",
        "Data Management",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised an exception: {at.exception}"


def test_streamlit_scenario_simulator_and_transfer_acceptance() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    # 1. Accept a proposed transfer on Medicine Rescue Network
    at.sidebar.radio[0].set_value("Medicine Rescue Network").run()
    assert not at.exception
    accept_btns = [b for b in at.button if b.key and b.key.startswith("accept_")]
    assert len(accept_btns) > 0
    accept_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["transfer_log"]) == 1

    # 2. Switch to Scenario Simulator, trigger Scenario A, and reset
    at.sidebar.radio[0].set_value("Scenario Simulator").run()
    assert not at.exception

    run_a_btn = [b for b in at.button if b.key == "run_sim_a"][0]
    run_a_btn.click().run()
    assert not at.exception
    assert "Scenario A" in at.session_state["scenario_label"]

    reset_btn = [b for b in at.button if b.key == "sim_reset_top"][0]
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["scenario_label"] == "Baseline Demo Dataset"
    assert at.session_state["transfer_log"] == []
