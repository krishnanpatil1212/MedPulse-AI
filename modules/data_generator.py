"""Deterministic synthetic healthcare supply-chain dataset generator for MedPulse AI.

Generates internally consistent, non-PII operational datasets covering:
- 6 healthcare facilities with realistic coordinates & cold-chain capabilities
- 5 suppliers with varied lead times & reliability scores
- 16 essential medicines across therapeutic categories
- Multi-batch inventory records with FEFO expiry dates & incoming orders
- 90 days of daily consumption history (with realistic scenarios baked in)
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_REFERENCE_DATE = date(2026, 12, 9)


def build_facilities_df() -> pd.DataFrame:
    rows = [
        {
            "facility_id": "FAC-001",
            "facility_name": "Pune Central District Hospital",
            "facility_type": "District Hospital",
            "region": "Pune Metro",
            "latitude": 18.5204,
            "longitude": 73.8567,
            "cold_chain_capable": True,
            "storage_capacity_units": 45000,
            "bed_count": 320,
        },
        {
            "facility_id": "FAC-002",
            "facility_name": "Pimpri Community Health Center",
            "facility_type": "Community Health Center",
            "region": "Pune North",
            "latitude": 18.6298,
            "longitude": 73.7997,
            "cold_chain_capable": True,
            "storage_capacity_units": 22000,
            "bed_count": 110,
        },
        {
            "facility_id": "FAC-003",
            "facility_name": "Nashik Urban Referral Hospital",
            "facility_type": "Urban Referral Hospital",
            "region": "Nashik",
            "latitude": 19.9975,
            "longitude": 73.7898,
            "cold_chain_capable": True,
            "storage_capacity_units": 36000,
            "bed_count": 240,
        },
        {
            "facility_id": "FAC-004",
            "facility_name": "Sahyadri Rural Health Post",
            "facility_type": "Rural Health Post",
            "region": "Pune Rural",
            "latitude": 18.7557,
            "longitude": 73.4091,
            "cold_chain_capable": False,
            "storage_capacity_units": 8500,
            "bed_count": 24,
        },
        {
            "facility_id": "FAC-005",
            "facility_name": "Baramati Sub-District Clinic",
            "facility_type": "Sub-District Clinic",
            "region": "Baramati",
            "latitude": 18.1517,
            "longitude": 74.5775,
            "cold_chain_capable": True,
            "storage_capacity_units": 15000,
            "bed_count": 65,
        },
        {
            "facility_id": "FAC-006",
            "facility_name": "Konkan Coastal Clinic",
            "facility_type": "Primary Health Clinic",
            "region": "Raigad Coast",
            "latitude": 18.2345,
            "longitude": 73.0586,
            "cold_chain_capable": True,
            "storage_capacity_units": 12000,
            "bed_count": 40,
        },
    ]
    return pd.DataFrame(rows)


def build_suppliers_df() -> pd.DataFrame:
    rows = [
        {
            "supplier_id": "SUP-001",
            "supplier_name": "Deccan Pharma Distributors",
            "region": "Pune",
            "avg_lead_time_days": 3,
            "reliability_score": 0.96,
            "min_order_qty": 100,
            "cold_chain_certified": True,
        },
        {
            "supplier_id": "SUP-002",
            "supplier_name": "Western BioSupply Co.",
            "region": "Mumbai",
            "avg_lead_time_days": 5,
            "reliability_score": 0.91,
            "min_order_qty": 150,
            "cold_chain_certified": True,
        },
        {
            "supplier_id": "SUP-003",
            "supplier_name": "Sahyadri Generic Hub",
            "region": "Nashik",
            "avg_lead_time_days": 7,
            "reliability_score": 0.87,
            "min_order_qty": 200,
            "cold_chain_certified": False,
        },
        {
            "supplier_id": "SUP-004",
            "supplier_name": "National Essential Meds Corp",
            "region": "Nagpur",
            "avg_lead_time_days": 10,
            "reliability_score": 0.82,
            "min_order_qty": 250,
            "cold_chain_certified": True,
        },
        {
            "supplier_id": "SUP-005",
            "supplier_name": "Coastal MedLogistics",
            "region": "Konkan",
            "avg_lead_time_days": 14,
            "reliability_score": 0.74,
            "min_order_qty": 120,
            "cold_chain_certified": True,
        },
    ]
    return pd.DataFrame(rows)


def build_medicines_df() -> pd.DataFrame:
    rows = [
        ("MED-001", "Amoxicillin 500mg", "Antibiotic", "capsules", 0.18, False, "Critical", "SUP-001", 730),
        ("MED-002", "Metformin 500mg", "Antidiabetic", "tablets", 0.09, False, "Essential", "SUP-001", 900),
        ("MED-003", "Insulin Glargine 100U/mL", "Antidiabetic", "vials", 14.50, True, "Critical", "SUP-002", 540),
        ("MED-004", "ORS Oral Rehydration Salts", "Pediatric/ORS", "packets", 0.25, False, "Critical", "SUP-003", 1095),
        ("MED-005", "Paracetamol 500mg", "Analgesic", "tablets", 0.04, False, "Standard", "SUP-001", 1095),
        ("MED-006", "Azithromycin 250mg", "Antibiotic", "tablets", 0.42, False, "Essential", "SUP-002", 730),
        ("MED-007", "Ceftriaxone 1g Injection", "Antibiotic", "vials", 2.85, False, "Critical", "SUP-002", 730),
        ("MED-008", "Salbutamol 100mcg Inhaler", "Respiratory", "inhalers", 3.40, False, "Critical", "SUP-004", 730),
        ("MED-009", "Amlodipine 5mg", "Cardiovascular", "tablets", 0.07, False, "Essential", "SUP-003", 900),
        ("MED-010", "Oxytocin 10IU Injection", "Maternal Health", "ampoules", 1.95, True, "Critical", "SUP-005", 540),
        ("MED-011", "Rifampicin 150mg", "Antitubercular", "capsules", 0.31, False, "Essential", "SUP-004", 730),
        ("MED-012", "Artemether-Lumefantrine", "Antimalarial", "tablets", 0.95, False, "Critical", "SUP-005", 730),
        ("MED-013", "Furosemide 40mg", "Cardiovascular", "tablets", 0.08, False, "Essential", "SUP-003", 900),
        ("MED-014", "Epinephrine 1mg/mL", "Emergency", "ampoules", 3.10, False, "Critical", "SUP-002", 540),
        ("MED-015", "Zinc Sulfate 20mg", "Pediatric/ORS", "tablets", 0.06, False, "Essential", "SUP-003", 1095),
        ("MED-016", "Atorvastatin 20mg", "Cardiovascular", "tablets", 0.14, False, "Standard", "SUP-004", 900),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "medicine_id",
            "medicine_name",
            "category",
            "unit",
            "unit_cost_usd",
            "requires_cold_chain",
            "essential_tier",
            "primary_supplier_id",
            "shelf_life_days",
        ],
    )


def _base_demand_for_pair(facility_id: str, medicine_id: str) -> float:
    """Return realistic base daily consumption rate per facility and medicine."""
    facility_scale = {
        "FAC-001": 1.45,
        "FAC-002": 0.95,
        "FAC-003": 1.30,
        "FAC-004": 0.65,
        "FAC-005": 0.80,
        "FAC-006": 0.75,
    }[facility_id]

    med_base = {
        "MED-001": 34.0,
        "MED-002": 42.0,
        "MED-003": 9.0,
        "MED-004": 38.0,
        "MED-005": 65.0,
        "MED-006": 22.0,
        "MED-007": 12.0,
        "MED-008": 11.0,
        "MED-009": 36.0,
        "MED-010": 8.0,
        "MED-011": 18.0,
        "MED-012": 16.0,
        "MED-013": 20.0,
        "MED-014": 6.0,
        "MED-015": 28.0,
        "MED-016": 26.0,
    }[medicine_id]

    overrides = {
        ("FAC-004", "MED-001"): 28.0,
        ("FAC-001", "MED-001"): 32.0,
        ("FAC-002", "MED-003"): 7.0,
        ("FAC-005", "MED-003"): 9.0,
        ("FAC-002", "MED-007"): 8.0,
        ("FAC-005", "MED-007"): 11.0,
        ("FAC-003", "MED-008"): 18.0,
        ("FAC-003", "MED-002"): 60.0,
        ("FAC-006", "MED-012"): 18.0,
        ("FAC-006", "MED-010"): 8.0,
        ("FAC-004", "MED-004"): 32.0,
        ("FAC-001", "MED-004"): 30.0,
    }
    if (facility_id, medicine_id) in overrides:
        return overrides[(facility_id, medicine_id)]
    return max(3.0, round(med_base * facility_scale, 1))


def build_consumption_history_df(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    reference_date: date = DEFAULT_REFERENCE_DATE,
    days: int = 90,
) -> pd.DataFrame:
    """Build 90 days of daily consumption history ending the day before reference_date."""
    rng = np.random.default_rng(42)
    start_date = reference_date - timedelta(days=days)
    dates = [start_date + timedelta(days=i) for i in range(days)]

    # Intentional sparse-history cases to exercise data-quality & confidence checks
    sparse_days_map = {
        ("FAC-005", "MED-016"): 12,  # Low confidence (<15 days)
        ("FAC-006", "MED-015"): 24,  # Medium confidence (15-44 days)
    }

    records = []
    for fac_id in facilities_df["facility_id"]:
        for med_id in medicines_df["medicine_id"]:
            base = _base_demand_for_pair(fac_id, med_id)
            keep_last_n = sparse_days_map.get((fac_id, med_id), days)
            active_dates = dates[-keep_last_n:]

            for idx, d in enumerate(active_dates):
                # Weekly clinic seasonality (lower on Sundays)
                weekday_factor = 0.72 if d.weekday() == 6 else (1.08 if d.weekday() in (0, 1) else 1.0)
                trend_factor = 1.0
                # High-demand rising trend at Nashik Urban Referral Hospital
                if fac_id == "FAC-003" and med_id in ("MED-008", "MED-002"):
                    progress = idx / max(1, len(active_dates) - 1)
                    trend_factor = 0.85 + 0.45 * progress
                # Recent seasonal surge in ORS at Sahyadri Rural Health Post
                if fac_id == "FAC-004" and med_id == "MED-004" and idx >= len(active_dates) - 21:
                    trend_factor = 1.35

                noise = rng.normal(1.0, 0.14)
                units = int(max(0, round(base * weekday_factor * trend_factor * noise)))
                records.append(
                    {
                        "date": d.isoformat(),
                        "facility_id": fac_id,
                        "medicine_id": med_id,
                        "units_consumed": units,
                    }
                )

    return pd.DataFrame(records)


def build_inventory_df(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    reference_date: date = DEFAULT_REFERENCE_DATE,
) -> pd.DataFrame:
    """Build multi-batch inventory with curated shortage, surplus, near-expiry, and delayed-supply cases."""
    med_supplier = dict(zip(medicines_df["medicine_id"], medicines_df["primary_supplier_id"]))
    med_cold = dict(zip(medicines_df["medicine_id"], medicines_df["requires_cold_chain"]))
    fac_cold = dict(zip(facilities_df["facility_id"], facilities_df["cold_chain_capable"]))

    # Compute mean daily consumption from generated history for consistent baselines
    avg_daily = (
        consumption_df.groupby(["facility_id", "medicine_id"])["units_consumed"]
        .mean()
        .to_dict()
    )

    # Curated (facility_id, medicine_id) -> list of (qty, expiry_offset_days, incoming_qty)
    curated = {
        # Scenario 1 & 2: Amoxicillin critical shortage at FAC-004, safe near-expiry surplus at FAC-001
        ("FAC-004", "MED-001"): [(68, 160, 0)],
        ("FAC-001", "MED-001"): [(820, 44, 0), (1450, 260, 0)],
        ("FAC-002", "MED-001"): [(540, 210, 0)],
        ("FAC-003", "MED-001"): [(980, 195, 0)],
        ("FAC-005", "MED-001"): [(460, 220, 0)],
        ("FAC-006", "MED-001"): [(390, 240, 0)],
        # ORS critical shortage at FAC-004, surplus at FAC-001 and FAC-002
        ("FAC-004", "MED-004"): [(95, 180, 0)],
        ("FAC-001", "MED-004"): [(1650, 52, 0), (1200, 310, 0)],
        ("FAC-002", "MED-004"): [(1400, 240, 0)],
        # Insulin Glargine (cold chain): near-expiry at FAC-002, shortage at FAC-005
        ("FAC-002", "MED-003"): [(310, 24, 0), (220, 220, 0)],
        ("FAC-005", "MED-003"): [(28, 140, 0)],
        ("FAC-001", "MED-003"): [(420, 250, 0)],
        ("FAC-003", "MED-003"): [(380, 210, 0)],
        ("FAC-006", "MED-003"): [(260, 190, 0)],
        # Ceftriaxone 1g Inj: critical expiry at FAC-002 (19 days), low stock at FAC-005 & FAC-004
        ("FAC-002", "MED-007"): [(290, 19, 0), (180, 210, 0)],
        ("FAC-005", "MED-007"): [(34, 150, 0)],
        ("FAC-004", "MED-007"): [(25, 175, 0)],
        # Azithromycin: 52-day expiry surplus at FAC-001, tight stock at FAC-006
        ("FAC-001", "MED-006"): [(640, 51, 0), (700, 260, 0)],
        ("FAC-006", "MED-006"): [(75, 180, 0)],
        # High demand at FAC-003: Salbutamol Inhaler & Metformin
        ("FAC-003", "MED-008"): [(115, 210, 100)],
        ("FAC-001", "MED-008"): [(680, 290, 0)],
        ("FAC-003", "MED-002"): [(420, 240, 0)],
        ("FAC-001", "MED-002"): [(3200, 78, 0)],
        # Delayed supply at FAC-006 (SUP-005 has 14-day lead time)
        ("FAC-006", "MED-012"): [(145, 210, 0)],
        ("FAC-006", "MED-010"): [(52, 165, 0)],
        ("FAC-001", "MED-012"): [(950, 82, 0)],
        ("FAC-003", "MED-010"): [(410, 68, 0)],
        # Expired / unsuitable batch example (never recommended for transfer!)
        ("FAC-002", "MED-005"): [(45, -4, 0), (1500, 320, 0)],
        # Epinephrine emergency low stock at FAC-004, surplus at FAC-001
        ("FAC-004", "MED-014"): [(14, 210, 0)],
        ("FAC-001", "MED-014"): [(320, 240, 0)],
        # Incoming PO covering reorder point at FAC-005 (prevents duplicate PO)
        ("FAC-005", "MED-009"): [(210, 220, 350)],
    }

    rows = []
    inv_counter = 1
    batch_counter = 101

    for fac_id in facilities_df["facility_id"]:
        for med_id in medicines_df["medicine_id"]:
            # Rural Health Post FAC-004 lacks cold chain, so it holds 0 cold-chain meds
            if med_cold[med_id] and not fac_cold[fac_id]:
                continue

            daily = avg_daily.get((fac_id, med_id), 15.0)
            if (fac_id, med_id) in curated:
                batches = curated[(fac_id, med_id)]
            else:
                # Healthy 28 to 50 days of stock across 1 or 2 batches
                target_days = 32 if fac_id in ("FAC-004", "FAC-006") else 42
                total_qty = int(max(40, round(daily * target_days)))
                if total_qty > 400:
                    b1 = int(total_qty * 0.4)
                    b2 = total_qty - b1
                    batches = [(b1, 145, 0), (b2, 310, 0)]
                else:
                    batches = [(total_qty, 230, 0)]

            for qty, exp_offset, incoming in batches:
                rows.append(
                    {
                        "inventory_id": f"INV-{inv_counter:04d}",
                        "facility_id": fac_id,
                        "medicine_id": med_id,
                        "batch_number": f"BCH-26-{batch_counter:04d}",
                        "quantity_on_hand": int(qty),
                        "expiry_date": (reference_date + timedelta(days=exp_offset)).isoformat(),
                        "incoming_order_qty": int(incoming),
                        "supplier_id": med_supplier[med_id],
                        "last_updated": reference_date.isoformat(),
                    }
                )
                inv_counter += 1
                batch_counter += 1

    return pd.DataFrame(rows)


def generate_all_datasets(
    output_dir: str | Path = "data",
    reference_date: date = DEFAULT_REFERENCE_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate and save all five synthetic CSV datasets to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    facilities_df = build_facilities_df()
    suppliers_df = build_suppliers_df()
    medicines_df = build_medicines_df()
    consumption_df = build_consumption_history_df(facilities_df, medicines_df, reference_date=reference_date)
    inventory_df = build_inventory_df(facilities_df, medicines_df, consumption_df, reference_date=reference_date)

    facilities_df.to_csv(out_path / "facilities.csv", index=False)
    suppliers_df.to_csv(out_path / "suppliers.csv", index=False)
    medicines_df.to_csv(out_path / "medicines.csv", index=False)
    inventory_df.to_csv(out_path / "inventory.csv", index=False)
    consumption_df.to_csv(out_path / "consumption_history.csv", index=False)

    return facilities_df, suppliers_df, medicines_df, inventory_df, consumption_df


if __name__ == "__main__":
    generate_all_datasets()
