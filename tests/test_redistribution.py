"""Tests for Module 3: Smart Redistribution Engine (Medicine Rescue Network)."""

from datetime import timedelta

import pandas as pd

from modules.data_generator import DEFAULT_REFERENCE_DATE
from modules.data_loader import DataBundle
from modules.forecasting import compute_stockout_predictions
from modules.redistribution import (
    apply_transfer_to_bundle,
    compute_redistribution_recommendations,
)
from modules.scenario_simulator import apply_expiry_rescue_scenario


def _make_network_bundle(cold_chain_med: bool = False, recipient_cold_chain: bool = True) -> DataBundle:
    ref = DEFAULT_REFERENCE_DATE
    facilities = pd.DataFrame(
        [
            {
                "facility_id": "FAC-DONOR",
                "facility_name": "Central Donor Hospital",
                "facility_type": "District Hospital",
                "region": "Central",
                "latitude": 18.5204,
                "longitude": 73.8567,
                "cold_chain_capable": True,
                "storage_capacity_units": 20000,
                "bed_count": 200,
            },
            {
                "facility_id": "FAC-REC",
                "facility_name": "Rural Recipient Post",
                "facility_type": "Rural Health Post",
                "region": "Rural",
                "latitude": 18.7557,
                "longitude": 73.4091,
                "cold_chain_capable": recipient_cold_chain,
                "storage_capacity_units": 5000,
                "bed_count": 20,
            },
        ]
    )
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-1",
                "supplier_name": "Regional Pharma",
                "region": "West",
                "avg_lead_time_days": 5,
                "reliability_score": 0.92,
                "min_order_qty": 100,
                "cold_chain_certified": True,
            }
        ]
    )
    medicines = pd.DataFrame(
        [
            {
                "medicine_id": "MED-1",
                "medicine_name": "Test Essential Med",
                "category": "Antibiotic",
                "unit": "units",
                "unit_cost_usd": 2.0,
                "requires_cold_chain": cold_chain_med,
                "essential_tier": "Critical",
                "primary_supplier_id": "SUP-1",
                "shelf_life_days": 540,
            }
        ]
    )
    # Donor has an expired batch (must never be transferred!) and a near-expiry surplus batch
    inventory = pd.DataFrame(
        [
            {
                "inventory_id": "INV-DON-EXP",
                "facility_id": "FAC-DONOR",
                "medicine_id": "MED-1",
                "batch_number": "B-EXPIRED",
                "quantity_on_hand": 500,
                "expiry_date": (ref - timedelta(days=2)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-DON-NEAR",
                "facility_id": "FAC-DONOR",
                "medicine_id": "MED-1",
                "batch_number": "B-NEAR30",
                "quantity_on_hand": 600,
                "expiry_date": (ref + timedelta(days=30)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-REC-LOW",
                "facility_id": "FAC-REC",
                "medicine_id": "MED-1",
                "batch_number": "B-REC",
                "quantity_on_hand": 20,
                "expiry_date": (ref + timedelta(days=180)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
        ]
    )
    rows = []
    for i in range(60):
        d = (ref - timedelta(days=60 - i)).isoformat()
        rows.append({"date": d, "facility_id": "FAC-DONOR", "medicine_id": "MED-1", "units_consumed": 10})
        rows.append({"date": d, "facility_id": "FAC-REC", "medicine_id": "MED-1", "units_consumed": 15})
    consumption = pd.DataFrame(rows)

    return DataBundle(
        facilities=facilities,
        suppliers=suppliers,
        medicines=medicines,
        inventory=inventory,
        consumption_history=consumption,
        reference_date=ref,
    )


def test_redistribution_matches_and_protects_donor_safety_stock() -> None:
    bundle = _make_network_bundle()
    stock_df = compute_stockout_predictions(bundle)
    recs = compute_redistribution_recommendations(bundle, stockout_df=stock_df)

    assert len(recs) == 1
    trf = recs.iloc[0]

    # Must pick the valid near-expiry batch, never the expired batch
    assert trf["source_inventory_id"] == "INV-DON-NEAR"
    assert trf["donor_facility_id"] == "FAC-DONOR"
    assert trf["recipient_facility_id"] == "FAC-REC"
    assert trf["transfer_qty"] > 0
    assert trf["donor_post_transfer_stock"] >= trf["donor_safety_stock"]
    assert bool(trf["is_expiry_rescue"]) is True
    assert trf["estimated_distance_km"] > 0
    assert trf["estimated_transport_hours"] > 0

    # Simulate accepting the transfer and confirm stock updates consistently
    updated = apply_transfer_to_bundle(bundle, trf)
    post_stock = compute_stockout_predictions(updated).set_index("facility_id")
    assert post_stock.loc["FAC-DONOR", "usable_stock"] >= post_stock.loc["FAC-DONOR", "safety_stock"]
    assert post_stock.loc["FAC-REC", "usable_stock"] == 20 + int(trf["transfer_qty"])


def test_cold_chain_constraint_blocks_non_cold_chain_recipient() -> None:
    bundle = _make_network_bundle(cold_chain_med=True, recipient_cold_chain=False)
    recs = compute_redistribution_recommendations(bundle)
    assert recs.empty


def test_expiry_rescue_scenario_creates_feasible_rescue() -> None:
    bundle = _make_network_bundle()
    # Add an extra critical rescue batch at donor for Scenario B
    sim = apply_expiry_rescue_scenario(
        bundle,
        donor_facility_id="FAC-DONOR",
        medicine_id="MED-1",
        batch_qty=250,
        days_to_expiry=18,
        recipient_facility_id="FAC-REC",
        recipient_stock_qty=10,
    )
    recs = compute_redistribution_recommendations(sim)
    assert not recs.empty
    assert recs["rescued_from_expiry_units"].sum() > 0
