"""Module 3: Smart Redistribution Engine (Medicine Rescue Network).

Matches facilities holding safe surplus or near-expiry batches with facilities
facing predicted shortages using a transparent, deterministic multi-factor
algorithm that respects donor safety stock, FEFO shelf life, cold-chain
compatibility, and simulated transport constraints.
"""

from __future__ import annotations

from datetime import date
from math import asin, ceil, cos, floor, radians, sin, sqrt
from typing import Dict, List, Optional, Tuple

import pandas as pd

from modules.data_loader import DataBundle
from modules.expiry_engine import MIN_TRANSFER_SHELF_LIFE_DAYS, compute_expiry_analysis
from modules.forecasting import compute_stockout_predictions


MAX_REDISTRIBUTION_DISTANCE_KM = 280.0
ROAD_CIRCUITY_FACTOR = 1.25
AVG_LOGISTICS_SPEED_KMH = 45.0
DISPATCH_HANDLING_HOURS = 1.5
MAX_COLD_CHAIN_TRANSIT_HOURS = 8.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2.0) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2.0) ** 2
    c = 2.0 * asin(sqrt(min(1.0, a)))
    return round(r * c, 1)


def estimate_simulated_transport(distance_km: float, requires_cold_chain: bool) -> Tuple[float, str]:
    """Return simulated road transport duration (hours) and constraint label."""
    road_km = distance_km * ROAD_CIRCUITY_FACTOR
    hours = round(DISPATCH_HANDLING_HOURS + (road_km / AVG_LOGISTICS_SPEED_KMH), 1)
    if requires_cold_chain:
        note = f"Simulated cold-chain van (~{hours:.1f}h <= {MAX_COLD_CHAIN_TRANSIT_HOURS:.0f}h limit)"
    else:
        note = f"Simulated regional courier (~{hours:.1f}h)"
    return hours, note


def compute_redistribution_recommendations(
    bundle: DataBundle,
    stockout_df: Optional[pd.DataFrame] = None,
    expiry_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
    max_distance_km: float = MAX_REDISTRIBUTION_DISTANCE_KM,
) -> pd.DataFrame:
    """Generate feasible, safety-stock-preserving redistribution recommendations."""
    ref_date = reference_date or bundle.reference_date
    stock_df = stockout_df if stockout_df is not None else compute_stockout_predictions(bundle, ref_date)
    exp_df = expiry_df if expiry_df is not None else compute_expiry_analysis(bundle, stock_df, ref_date)

    if stock_df.empty or exp_df.empty:
        return pd.DataFrame()

    fac_coords: Dict[str, Tuple[float, float]] = {
        r.facility_id: (float(r.latitude), float(r.longitude))
        for r in bundle.facilities.itertuples(index=False)
    }

    # Build recipient demand map (facilities in Critical, High, or Medium shortage risk)
    recipients = stock_df[stock_df["risk_level"].isin(["Critical", "High", "Medium"])].copy()
    if recipients.empty:
        return pd.DataFrame()

    # Track remaining donor safe surplus at facility-medicine level AND remaining batch qty
    donor_surplus_remaining: Dict[Tuple[str, str], int] = {}
    donor_safety_map: Dict[Tuple[str, str], int] = {}
    donor_usable_map: Dict[Tuple[str, str], int] = {}
    donor_daily_map: Dict[Tuple[str, str], float] = {}

    for row in stock_df.itertuples(index=False):
        key = (row.facility_id, row.medicine_id)
        # Keep at least safety_stock AND 7 days of local demand
        reserve = max(int(row.safety_stock), int(ceil(float(row.forecast_daily_consumption) * 7.0)))
        safe_surplus = max(0, int(row.usable_stock) - reserve)
        donor_surplus_remaining[key] = safe_surplus
        donor_safety_map[key] = int(row.safety_stock)
        donor_usable_map[key] = int(row.usable_stock)
        donor_daily_map[key] = float(row.forecast_daily_consumption)

    # Track remaining eligible batch quantities sorted FEFO (earliest eligible expiry first)
    eligible_batches = exp_df[
        (exp_df["is_transfer_eligible"] == True) & (exp_df["quantity_on_hand"] > 0)
    ].sort_values(["medicine_id", "days_to_expiry", "facility_id", "inventory_id"])

    batch_qty_remaining: Dict[str, int] = {
        r.inventory_id: int(r.quantity_on_hand) for r in eligible_batches.itertuples(index=False)
    }
    batch_wastage_remaining: Dict[str, int] = {
        r.inventory_id: int(r.potential_wastage_units) for r in eligible_batches.itertuples(index=False)
    }

    # Sort recipients by urgency (Critical first, then lowest days_until_stockout)
    recipients = recipients.sort_values(["risk_rank", "days_until_stockout", "facility_id"]).reset_index(drop=True)

    recommendations: List[dict] = []
    rec_counter = 1

    for rec in recipients.itertuples(index=False):
        rec_daily = float(rec.forecast_daily_consumption)
        if rec_daily <= 0:
            continue
        if rec.requires_cold_chain and not rec.cold_chain_capable:
            continue

        bridge_days = max(14, int(rec.lead_time_days) + 7)
        target_stock = max(int(rec.safety_stock), int(ceil(rec_daily * bridge_days)))
        # Only credit incoming orders if stockout won't happen before supplier lead time
        effective_incoming = int(rec.incoming_order_qty) if rec.days_until_stockout > rec.lead_time_days else 0
        needed_qty = max(0, target_stock - int(rec.usable_stock) - effective_incoming)

        # Require meaningful transfer size (at least 1 day of demand or 5 units)
        min_useful_qty = max(5, int(ceil(rec_daily * 1.0)))
        if needed_qty < min_useful_qty:
            continue

        med_batches = eligible_batches[eligible_batches["medicine_id"] == rec.medicine_id]
        if med_batches.empty:
            continue

        # Score candidate donor batches deterministically
        candidates = []
        rec_lat, rec_lon = fac_coords[rec.facility_id]
        for b in med_batches.itertuples(index=False):
            if b.facility_id == rec.facility_id:
                continue
            d_key = (b.facility_id, b.medicine_id)
            if donor_surplus_remaining.get(d_key, 0) <= 0:
                continue
            if batch_qty_remaining.get(b.inventory_id, 0) <= 0:
                continue

            don_lat, don_lon = fac_coords[b.facility_id]
            dist_km = haversine_km(don_lat, don_lon, rec_lat, rec_lon)
            if dist_km > max_distance_km:
                continue

            est_hours, transport_note = estimate_simulated_transport(dist_km, bool(rec.requires_cold_chain))
            if rec.requires_cold_chain and est_hours > MAX_COLD_CHAIN_TRANSIT_HOURS:
                continue

            # Ensure recipient can actually consume transferred stock before expiry
            transit_days = ceil(est_hours / 24.0)
            effective_shelf_days = max(0, int(b.days_to_expiry) - transit_days - 2)
            if effective_shelf_days < 5:
                continue

            # Priority score: lower is better (near-expiry rescue first, then closer distance)
            expiry_bonus = 0.0
            if b.days_to_expiry <= 30:
                expiry_bonus = -180.0
            elif b.days_to_expiry <= 60:
                expiry_bonus = -110.0
            elif b.days_to_expiry <= 90:
                expiry_bonus = -45.0

            score = dist_km + expiry_bonus
            candidates.append((score, dist_km, est_hours, transport_note, effective_shelf_days, b))

        candidates.sort(key=lambda item: (item[0], item[1], item[5].days_to_expiry, item[5].inventory_id))

        remaining_need = needed_qty
        for _, dist_km, est_hours, transport_note, effective_shelf_days, b in candidates:
            if remaining_need < min_useful_qty:
                break
            d_key = (b.facility_id, b.medicine_id)
            avail_surplus = donor_surplus_remaining.get(d_key, 0)
            avail_batch = batch_qty_remaining.get(b.inventory_id, 0)
            max_consumable = int(floor(rec_daily * effective_shelf_days))

            transfer_qty = min(remaining_need, avail_surplus, avail_batch, max_consumable)
            if transfer_qty < min_useful_qty:
                continue

            # Apply allocation to remaining pools so we never double-count
            donor_surplus_remaining[d_key] -= transfer_qty
            batch_qty_remaining[b.inventory_id] -= transfer_qty
            remaining_need -= transfer_qty

            shortage_reduction_days = round(transfer_qty / rec_daily, 1)
            new_recipient_days = round((int(rec.usable_stock) + transfer_qty) / rec_daily, 1)
            donor_remaining_stock = donor_usable_map[d_key] - transfer_qty
            donor_safety = donor_safety_map[d_key]

            is_expiry_rescue = int(b.days_to_expiry) <= 90
            avail_wastage = batch_wastage_remaining.get(b.inventory_id, 0)
            rescued_units = min(transfer_qty, avail_wastage)
            batch_wastage_remaining[b.inventory_id] = max(0, avail_wastage - rescued_units)
            value_usd = round(transfer_qty * float(rec.unit_cost_usd), 2)

            if is_expiry_rescue:
                reason = (
                    f"{rec.facility_name} has {rec.risk_level.lower()} stockout risk ({rec.days_until_stockout:.1f} days left). "
                    f"{b.facility_name} holds {avail_surplus + transfer_qty} {rec.unit} safe surplus in batch {b.batch_number} "
                    f"expiring in {b.days_to_expiry} days. Transferring {transfer_qty} {rec.unit} rescues near-expiry stock, "
                    f"extends recipient coverage by +{shortage_reduction_days:.1f} days, and keeps donor at {donor_remaining_stock} "
                    f"{rec.unit} (above {donor_safety} safety stock)."
                )
            else:
                reason = (
                    f"{rec.facility_name} faces {rec.risk_level.lower()} shortage ({rec.days_until_stockout:.1f} days left). "
                    f"{b.facility_name} holds safe transferable surplus while maintaining >{donor_safety} {rec.unit} safety stock. "
                    f"Transfer adds +{shortage_reduction_days:.1f} days of coverage before supplier replenishment arrives."
                )

            recommendations.append(
                {
                    "transfer_id": f"TRF-{rec_counter:03d}",
                    "donor_facility_id": b.facility_id,
                    "donor_facility_name": b.facility_name,
                    "donor_lat": fac_coords[b.facility_id][0],
                    "donor_lon": fac_coords[b.facility_id][1],
                    "recipient_facility_id": rec.facility_id,
                    "recipient_facility_name": rec.facility_name,
                    "recipient_lat": fac_coords[rec.facility_id][0],
                    "recipient_lon": fac_coords[rec.facility_id][1],
                    "recipient_risk_level": rec.risk_level,
                    "medicine_id": rec.medicine_id,
                    "medicine_name": rec.medicine_name,
                    "unit": rec.unit,
                    "requires_cold_chain": bool(rec.requires_cold_chain),
                    "source_inventory_id": b.inventory_id,
                    "batch_number": b.batch_number,
                    "transfer_qty": int(transfer_qty),
                    "expiry_date": b.expiry_date,
                    "days_to_expiry": int(b.days_to_expiry),
                    "is_expiry_rescue": bool(is_expiry_rescue),
                    "rescued_from_expiry_units": int(rescued_units),
                    "estimated_value_usd": value_usd,
                    "estimated_distance_km": dist_km,
                    "estimated_transport_hours": est_hours,
                    "transport_constraint_note": transport_note,
                    "recipient_current_days": float(rec.days_until_stockout),
                    "expected_shortage_reduction_days": shortage_reduction_days,
                    "recipient_post_transfer_days": new_recipient_days,
                    "donor_safety_stock": donor_safety,
                    "donor_post_transfer_stock": donor_remaining_stock,
                    "reason": reason,
                }
            )
            rec_counter += 1
            # Update donor_usable_map for multiple transfers out of same donor
            donor_usable_map[d_key] = donor_remaining_stock

    out = pd.DataFrame(recommendations)
    if out.empty:
        return out
    risk_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    out["risk_rank"] = out["recipient_risk_level"].map(risk_order)
    return out.sort_values(
        ["risk_rank", "is_expiry_rescue", "estimated_distance_km"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def apply_transfer_to_bundle(bundle: DataBundle, transfer_row: dict | pd.Series) -> DataBundle:
    """Simulate accepting a proposed transfer and update inventory consistently.

    Deducts transfer_qty from the donor's source batch and adds an equivalent
    batch entry to the recipient facility preserving the original expiry date.
    """
    updated = bundle.copy()
    inv = updated.inventory

    src_id = transfer_row["source_inventory_id"]
    qty = int(transfer_row["transfer_qty"])
    donor_id = transfer_row["donor_facility_id"]
    recipient_id = transfer_row["recipient_facility_id"]
    med_id = transfer_row["medicine_id"]

    mask = inv["inventory_id"] == src_id
    if not mask.any():
        raise ValueError(f"Source batch '{src_id}' was not found in active inventory.")

    current_qty = int(inv.loc[mask, "quantity_on_hand"].iloc[0])
    if qty <= 0 or qty > current_qty:
        raise ValueError(f"Invalid transfer quantity {qty} for batch '{src_id}' (available: {current_qty}).")

    # Deduct from donor batch
    inv.loc[mask, "quantity_on_hand"] = current_qty - qty
    inv.loc[mask, "last_updated"] = updated.reference_date.isoformat()

    # Add received batch at recipient facility with same expiry date
    src_row = inv.loc[mask].iloc[0]
    next_num = len(inv) + 1
    new_inv_id = f"INV-{next_num:04d}"
    while new_inv_id in set(inv["inventory_id"]):
        next_num += 1
        new_inv_id = f"INV-{next_num:04d}"

    new_row = {
        "inventory_id": new_inv_id,
        "facility_id": recipient_id,
        "medicine_id": med_id,
        "batch_number": f"{src_row['batch_number']}-T",
        "quantity_on_hand": qty,
        "expiry_date": src_row["expiry_date"],
        "incoming_order_qty": 0,
        "supplier_id": src_row["supplier_id"],
        "last_updated": updated.reference_date.isoformat(),
    }
    updated.inventory = pd.concat([inv, pd.DataFrame([new_row])], ignore_index=True)
    return updated
