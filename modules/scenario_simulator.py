"""Scenario Simulator Engine for live hackathon demonstrations.

Applies genuine mutations to a copy of the active DataBundle so all five
intelligence modules recalculate real forecasts, expiry risks, rescue matches,
and procurement orders without mutating the baseline CSV files on disk.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd

from modules.data_loader import DataBundle


def apply_demand_surge_scenario(
    bundle: DataBundle,
    surge_pct: float = 75.0,
    facility_id: Optional[str] = None,
    medicine_id: Optional[str] = None,
) -> DataBundle:
    """Scenario A: Simulate a sudden increase in medicine consumption."""
    sim = bundle.copy()
    factor = 1.0 + max(0.0, float(surge_pct)) / 100.0

    hist = sim.consumption_history
    mask = pd.Series(True, index=hist.index)
    if facility_id and facility_id != "ALL":
        mask &= hist["facility_id"] == facility_id
    if medicine_id and medicine_id != "ALL":
        mask &= hist["medicine_id"] == medicine_id

    hist.loc[mask, "units_consumed"] = np.ceil(hist.loc[mask, "units_consumed"] * factor).astype(int)
    return sim


def apply_expiry_rescue_scenario(
    bundle: DataBundle,
    donor_facility_id: str,
    medicine_id: str,
    batch_qty: int = 360,
    days_to_expiry: int = 21,
    recipient_facility_id: Optional[str] = None,
    recipient_stock_qty: int = 25,
) -> DataBundle:
    """Scenario B: Inject near-expiry surplus at a donor and shortage at a recipient."""
    sim = bundle.copy()
    inv = sim.inventory
    exp_date = (sim.reference_date + timedelta(days=int(days_to_expiry))).isoformat()

    # Check supplier for medicine
    med_row = sim.medicines[sim.medicines["medicine_id"] == medicine_id]
    supplier_id = str(med_row["primary_supplier_id"].iloc[0]) if not med_row.empty else "SUP-001"

    new_inv_id = f"INV-SIM-{len(inv) + 1:04d}"
    donor_batch = {
        "inventory_id": new_inv_id,
        "facility_id": donor_facility_id,
        "medicine_id": medicine_id,
        "batch_number": "BCH-SIM-RESCUE",
        "quantity_on_hand": int(max(1, batch_qty)),
        "expiry_date": exp_date,
        "incoming_order_qty": 0,
        "supplier_id": supplier_id,
        "last_updated": sim.reference_date.isoformat(),
    }
    inv = pd.concat([inv, pd.DataFrame([donor_batch])], ignore_index=True)

    # Optionally tighten recipient stock so shortage demand is unmistakable
    if recipient_facility_id and recipient_facility_id != donor_facility_id:
        rec_mask = (inv["facility_id"] == recipient_facility_id) & (inv["medicine_id"] == medicine_id)
        if rec_mask.any():
            first_idx = inv[rec_mask].index[0]
            inv.loc[rec_mask, "quantity_on_hand"] = 0
            inv.loc[rec_mask, "incoming_order_qty"] = 0
            inv.loc[first_idx, "quantity_on_hand"] = int(max(0, recipient_stock_qty))
            inv.loc[first_idx, "expiry_date"] = (sim.reference_date + timedelta(days=180)).isoformat()
        else:
            rec_batch = {
                "inventory_id": f"INV-SIM-{len(inv) + 2:04d}",
                "facility_id": recipient_facility_id,
                "medicine_id": medicine_id,
                "batch_number": "BCH-SIM-NEED",
                "quantity_on_hand": int(max(0, recipient_stock_qty)),
                "expiry_date": (sim.reference_date + timedelta(days=180)).isoformat(),
                "incoming_order_qty": 0,
                "supplier_id": supplier_id,
                "last_updated": sim.reference_date.isoformat(),
            }
            inv = pd.concat([inv, pd.DataFrame([rec_batch])], ignore_index=True)

    sim.inventory = inv
    return sim


def apply_supplier_delay_scenario(
    bundle: DataBundle,
    extra_delay_days: int = 7,
    supplier_id: Optional[str] = None,
) -> DataBundle:
    """Scenario C: Simulate an increase in supplier delivery lead time."""
    sim = bundle.copy()
    sups = sim.suppliers
    mask = pd.Series(True, index=sups.index)
    if supplier_id and supplier_id != "ALL":
        mask &= sups["supplier_id"] == supplier_id
    sups.loc[mask, "avg_lead_time_days"] = (sups.loc[mask, "avg_lead_time_days"] + int(max(0, extra_delay_days))).astype(int)
    sups.loc[mask, "reliability_score"] = (sups.loc[mask, "reliability_score"] * 0.88).round(2).clip(lower=0.40)
    return sim
