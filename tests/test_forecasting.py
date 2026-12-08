"""Tests for Module 1: Predictive Stockout Intelligence & Scenario Simulator."""

from datetime import date, timedelta

import pandas as pd

from modules.data_generator import DEFAULT_REFERENCE_DATE
from modules.data_loader import DataBundle
from modules.forecasting import compute_stockout_predictions
from modules.scenario_simulator import apply_demand_surge_scenario


def _make_minimal_bundle(
    usable_qty: int = 100,
    expired_qty: int = 0,
    daily_units: int = 10,
    history_days: int = 65,
    lead_time_days: int = 5,
    incoming_qty: int = 0,
    ref_date: date = DEFAULT_REFERENCE_DATE,
) -> DataBundle:
    facilities = pd.DataFrame(
        [
            {
                "facility_id": "FAC-1",
                "facility_name": "Test Clinic",
                "facility_type": "Primary Health Clinic",
                "region": "Test",
                "latitude": 18.5,
                "longitude": 73.8,
                "cold_chain_capable": True,
                "storage_capacity_units": 5000,
                "bed_count": 30,
            }
        ]
    )
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-1",
                "supplier_name": "Test Supplier",
                "region": "Test",
                "avg_lead_time_days": lead_time_days,
                "reliability_score": 0.9,
                "min_order_qty": 50,
                "cold_chain_certified": True,
            }
        ]
    )
    medicines = pd.DataFrame(
        [
            {
                "medicine_id": "MED-1",
                "medicine_name": "Amoxicillin 500mg",
                "category": "Antibiotic",
                "unit": "capsules",
                "unit_cost_usd": 0.2,
                "requires_cold_chain": False,
                "essential_tier": "Critical",
                "primary_supplier_id": "SUP-1",
                "shelf_life_days": 730,
            }
        ]
    )
    inv_rows = [
        {
            "inventory_id": "INV-1",
            "facility_id": "FAC-1",
            "medicine_id": "MED-1",
            "batch_number": "B-1",
            "quantity_on_hand": usable_qty,
            "expiry_date": (ref_date + timedelta(days=120)).isoformat(),
            "incoming_order_qty": incoming_qty,
            "supplier_id": "SUP-1",
            "last_updated": ref_date.isoformat(),
        }
    ]
    if expired_qty > 0:
        inv_rows.append(
            {
                "inventory_id": "INV-2",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-EXP",
                "quantity_on_hand": expired_qty,
                "expiry_date": (ref_date - timedelta(days=3)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref_date.isoformat(),
            }
        )
    inventory = pd.DataFrame(inv_rows)

    hist_rows = [
        {
            "date": (ref_date - timedelta(days=history_days - i)).isoformat(),
            "facility_id": "FAC-1",
            "medicine_id": "MED-1",
            "units_consumed": daily_units,
        }
        for i in range(history_days)
    ]
    consumption_history = pd.DataFrame(hist_rows)

    return DataBundle(
        facilities=facilities,
        suppliers=suppliers,
        medicines=medicines,
        inventory=inventory,
        consumption_history=consumption_history,
        reference_date=ref_date,
    )


def test_average_daily_consumption_and_stockout_days() -> None:
    bundle = _make_minimal_bundle(usable_qty=120, expired_qty=50, daily_units=10, lead_time_days=5)
    df = compute_stockout_predictions(bundle)
    assert len(df) == 1
    row = df.iloc[0]

    assert row["usable_stock"] == 120
    assert row["expired_stock"] == 50  # Expired stock must not inflate usable runway
    assert row["avg_daily_consumption"] == 10.0
    assert row["forecast_daily_consumption"] == 10.0
    assert row["days_until_stockout"] == 12.0
    assert row["predicted_stockout_date"] == (DEFAULT_REFERENCE_DATE + timedelta(days=12)).isoformat()
    assert row["forecast_confidence"] == "High"


def test_risk_classification_tiers() -> None:
    # Critical: 4 days left <= 5 day lead time
    crit = compute_stockout_predictions(_make_minimal_bundle(usable_qty=40, daily_units=10, lead_time_days=5)).iloc[0]
    assert crit["risk_level"] == "Critical"

    # High: 8 days left <= lead_time (5) + 5
    high = compute_stockout_predictions(_make_minimal_bundle(usable_qty=80, daily_units=10, lead_time_days=5)).iloc[0]
    assert high["risk_level"] == "High"

    # Medium: 15 days left <= lead_time (5) + 14
    med = compute_stockout_predictions(_make_minimal_bundle(usable_qty=150, daily_units=10, lead_time_days=5)).iloc[0]
    assert med["risk_level"] == "Medium"

    # Low: 40 days left
    low = compute_stockout_predictions(_make_minimal_bundle(usable_qty=400, daily_units=10, lead_time_days=5)).iloc[0]
    assert low["risk_level"] == "Low"


def test_low_confidence_with_insufficient_history() -> None:
    bundle = _make_minimal_bundle(usable_qty=200, daily_units=10, history_days=10)
    row = compute_stockout_predictions(bundle).iloc[0]
    assert row["forecast_confidence"] == "Low"
    assert "10 day(s)" in row["data_quality_note"]


def test_demand_surge_scenario_recalculates_stockout() -> None:
    base = _make_minimal_bundle(usable_qty=200, daily_units=10, lead_time_days=5)
    base_row = compute_stockout_predictions(base).iloc[0]
    assert base_row["days_until_stockout"] == 20.0

    surged = apply_demand_surge_scenario(base, surge_pct=100.0, facility_id="FAC-1", medicine_id="MED-1")
    surged_row = compute_stockout_predictions(surged).iloc[0]
    assert surged_row["forecast_daily_consumption"] == 20.0
    assert surged_row["days_until_stockout"] == 10.0
    assert surged_row["risk_level"] == "High"
