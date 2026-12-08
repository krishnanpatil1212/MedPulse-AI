"""Tests for Module 4 (Procurement), Security Validation, Scenario C, and Gemini Fallback."""

from datetime import timedelta

import pandas as pd
import pytest

from modules.data_generator import DEFAULT_REFERENCE_DATE
from modules.data_loader import DataBundle, DataValidationError, load_validated_csv_bytes
from modules.gemini_service import generate_natural_language_brief
from modules.procurement import compute_procurement_recommendations
from modules.scenario_simulator import apply_supplier_delay_scenario


def _make_proc_bundle(
    usable_qty: int = 80,
    incoming_qty: int = 0,
    expiry_days: int = 200,
    lead_time_days: int = 6,
) -> DataBundle:
    ref = DEFAULT_REFERENCE_DATE
    facilities = pd.DataFrame(
        [
            {
                "facility_id": "FAC-1",
                "facility_name": "Clinic One",
                "facility_type": "Clinic",
                "region": "West",
                "latitude": 18.5,
                "longitude": 73.8,
                "cold_chain_capable": True,
                "storage_capacity_units": 10000,
                "bed_count": 40,
            }
        ]
    )
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-1",
                "supplier_name": "MedSupply Hub",
                "region": "Pune",
                "avg_lead_time_days": lead_time_days,
                "reliability_score": 0.90,
                "min_order_qty": 100,
                "cold_chain_certified": True,
            }
        ]
    )
    medicines = pd.DataFrame(
        [
            {
                "medicine_id": "MED-1",
                "medicine_name": "Metformin 500mg",
                "category": "Antidiabetic",
                "unit": "tablets",
                "unit_cost_usd": 0.10,
                "requires_cold_chain": False,
                "essential_tier": "Essential",
                "primary_supplier_id": "SUP-1",
                "shelf_life_days": 900,
            }
        ]
    )
    inventory = pd.DataFrame(
        [
            {
                "inventory_id": "INV-1",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-1",
                "quantity_on_hand": usable_qty,
                "expiry_date": (ref + timedelta(days=expiry_days)).isoformat(),
                "incoming_order_qty": incoming_qty,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            }
        ]
    )
    consumption = pd.DataFrame(
        [
            {
                "date": (ref - timedelta(days=40 - i)).isoformat(),
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "units_consumed": 20,
            }
            for i in range(40)
        ]
    )
    return DataBundle(
        facilities=facilities,
        suppliers=suppliers,
        medicines=medicines,
        inventory=inventory,
        consumption_history=consumption,
        reference_date=ref,
    )


def test_procurement_reorder_point_and_duplicate_prevention() -> None:
    # 20/day * 6d lead time = 120 lead_time_demand; safety_stock = 100; reorder_point = 220
    need_bundle = _make_proc_bundle(usable_qty=80, incoming_qty=0)
    po_row = compute_procurement_recommendations(need_bundle).iloc[0]
    assert po_row["lead_time_demand"] == 120
    assert po_row["reorder_point"] == 220
    assert po_row["recommended_purchase_qty"] >= po_row["min_order_qty"]
    assert po_row["procurement_priority"] == "Critical"

    # Incoming order of 300 covers reorder point -> must prevent duplicate PO
    covered_bundle = _make_proc_bundle(usable_qty=80, incoming_qty=300)
    cov_row = compute_procurement_recommendations(covered_bundle).iloc[0]
    assert cov_row["recommended_purchase_qty"] == 0
    assert cov_row["order_status"] == "Covered by Incoming Order"


def test_supplier_delay_scenario_increases_reorder_point() -> None:
    base = _make_proc_bundle(usable_qty=240, incoming_qty=0, lead_time_days=5)
    base_po = compute_procurement_recommendations(base).iloc[0]

    delayed = apply_supplier_delay_scenario(base, extra_delay_days=8, supplier_id="SUP-1")
    del_po = compute_procurement_recommendations(delayed).iloc[0]
    assert del_po["lead_time_days"] == 13
    assert del_po["reorder_point"] > base_po["reorder_point"]
    assert del_po["recommended_purchase_qty"] > base_po["recommended_purchase_qty"]


def test_csv_validation_rejects_invalid_and_pii_data() -> None:
    # Missing required columns
    bad_cols = b"facility_id,facility_name\nFAC-1,Clinic\n"
    with pytest.raises(DataValidationError, match="missing required columns"):
        load_validated_csv_bytes(bad_cols, "facilities.csv", "facilities")

    # Negative inventory rejected
    neg_inv = (
        b"inventory_id,facility_id,medicine_id,batch_number,quantity_on_hand,expiry_date,incoming_order_qty,supplier_id,last_updated\n"
        b"INV-1,FAC-1,MED-1,B-1,-10,2027-01-01,0,SUP-1,2026-12-09\n"
    )
    with pytest.raises(DataValidationError, match="cannot be negative"):
        load_validated_csv_bytes(neg_inv, "inventory.csv", "inventory")

    # Invalid date rejected
    bad_date = (
        b"inventory_id,facility_id,medicine_id,batch_number,quantity_on_hand,expiry_date,incoming_order_qty,supplier_id,last_updated\n"
        b"INV-1,FAC-1,MED-1,B-1,10,not-a-date,0,SUP-1,2026-12-09\n"
    )
    with pytest.raises(DataValidationError, match="invalid 'expiry_date'"):
        load_validated_csv_bytes(bad_date, "inventory.csv", "inventory")

    # PII column rejected
    pii_csv = b"date,facility_id,medicine_id,units_consumed,patient_name\n2026-12-01,FAC-1,MED-1,10,Alice\n"
    with pytest.raises(DataValidationError, match="patient-identifiable"):
        load_validated_csv_bytes(pii_csv, "consumption.csv", "consumption_history")

    # Non-CSV rejected
    with pytest.raises(DataValidationError, match="Only .csv"):
        load_validated_csv_bytes(b"abc", "script.exe", "facilities")


def test_gemini_offline_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text, engine = generate_natural_language_brief(
        {
            "facility_name": "Clinic One",
            "medicine_name": "Amoxicillin 500mg",
            "priority": "Critical",
            "decision_type": "Urgent Procurement",
            "what_is_happening": "Low stock",
            "why_it_happening": "High demand",
            "if_no_action": "Stockout in 3 days",
            "what_to_do_next": "Order 200 units",
            "expected_benefit": "Restores 20 days cover",
        }
    )
    assert "Offline" in engine
    assert "Low stock" in text
