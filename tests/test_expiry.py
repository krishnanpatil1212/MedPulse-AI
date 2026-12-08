"""Tests for Module 2: Medicine Expiry Intelligence (FEFO)."""

from datetime import timedelta

import pandas as pd

from modules.data_generator import DEFAULT_REFERENCE_DATE
from modules.data_loader import DataBundle
from modules.expiry_engine import compute_expiry_analysis, summarize_expiry_windows


def _make_expiry_bundle() -> DataBundle:
    ref = DEFAULT_REFERENCE_DATE
    facilities = pd.DataFrame(
        [
            {
                "facility_id": "FAC-1",
                "facility_name": "Clinic A",
                "facility_type": "Clinic",
                "region": "West",
                "latitude": 18.5,
                "longitude": 73.8,
                "cold_chain_capable": True,
                "storage_capacity_units": 5000,
                "bed_count": 20,
            }
        ]
    )
    suppliers = pd.DataFrame(
        [
            {
                "supplier_id": "SUP-1",
                "supplier_name": "Sup A",
                "region": "West",
                "avg_lead_time_days": 5,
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
                "medicine_name": "Ceftriaxone 1g",
                "category": "Antibiotic",
                "unit": "vials",
                "unit_cost_usd": 3.0,
                "requires_cold_chain": False,
                "essential_tier": "Critical",
                "primary_supplier_id": "SUP-1",
                "shelf_life_days": 730,
            }
        ]
    )
    inventory = pd.DataFrame(
        [
            {
                "inventory_id": "INV-EXP",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-OLD",
                "quantity_on_hand": 20,
                "expiry_date": (ref - timedelta(days=5)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-30",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-30",
                "quantity_on_hand": 200,
                "expiry_date": (ref + timedelta(days=20)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-60",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-60",
                "quantity_on_hand": 100,
                "expiry_date": (ref + timedelta(days=45)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-90",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-90",
                "quantity_on_hand": 50,
                "expiry_date": (ref + timedelta(days=75)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
            {
                "inventory_id": "INV-LONG",
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "batch_number": "B-LONG",
                "quantity_on_hand": 300,
                "expiry_date": (ref + timedelta(days=200)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": "SUP-1",
                "last_updated": ref.isoformat(),
            },
        ]
    )
    # 5 vials/day consumption -> 20-day batch can only consume 100 locally (100 potential wastage!)
    consumption = pd.DataFrame(
        [
            {
                "date": (ref - timedelta(days=30 - i)).isoformat(),
                "facility_id": "FAC-1",
                "medicine_id": "MED-1",
                "units_consumed": 5,
            }
            for i in range(30)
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


def test_expiry_windows_and_fefo_ranking() -> None:
    bundle = _make_expiry_bundle()
    exp_df = compute_expiry_analysis(bundle)

    by_id = exp_df.set_index("inventory_id")
    assert by_id.loc["INV-EXP", "expiry_window"] == "Expired"
    assert by_id.loc["INV-EXP", "fefo_rank"] == 0
    assert bool(by_id.loc["INV-EXP", "is_transfer_eligible"]) is False
    assert by_id.loc["INV-EXP", "potential_wastage_units"] == 20

    assert by_id.loc["INV-30", "expiry_window"] == "0-30 Days"
    assert by_id.loc["INV-30", "fefo_rank"] == 1
    assert bool(by_id.loc["INV-30", "is_transfer_eligible"]) is True
    # 20 days * 5/day = 100 consumed locally -> 100 wastage units
    assert by_id.loc["INV-30", "potential_wastage_units"] == 100

    assert by_id.loc["INV-60", "expiry_window"] == "31-60 Days"
    assert by_id.loc["INV-60", "fefo_rank"] == 2

    assert by_id.loc["INV-90", "expiry_window"] == "61-90 Days"
    assert by_id.loc["INV-90", "fefo_rank"] == 3

    summary = summarize_expiry_windows(exp_df)
    assert summary["expired_units"] == 20
    assert summary["within_30d_units"] == 200
    assert summary["within_60d_units"] == 300
    assert summary["within_90d_units"] == 350
