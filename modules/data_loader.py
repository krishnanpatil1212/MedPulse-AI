"""Secure CSV loading, schema validation, and data hygiene for MedPulse AI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import io

import pandas as pd


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety cap

REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "facilities": [
        "facility_id",
        "facility_name",
        "facility_type",
        "region",
        "latitude",
        "longitude",
        "cold_chain_capable",
        "storage_capacity_units",
        "bed_count",
    ],
    "suppliers": [
        "supplier_id",
        "supplier_name",
        "region",
        "avg_lead_time_days",
        "reliability_score",
        "min_order_qty",
        "cold_chain_certified",
    ],
    "medicines": [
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
    "inventory": [
        "inventory_id",
        "facility_id",
        "medicine_id",
        "batch_number",
        "quantity_on_hand",
        "expiry_date",
        "incoming_order_qty",
        "supplier_id",
        "last_updated",
    ],
    "consumption_history": [
        "date",
        "facility_id",
        "medicine_id",
        "units_consumed",
    ],
}

FORBIDDEN_PII_COLUMNS = {
    "patient_id",
    "patient_name",
    "first_name",
    "last_name",
    "full_name",
    "dob",
    "date_of_birth",
    "ssn",
    "aadhaar",
    "phone",
    "phone_number",
    "email",
    "home_address",
    "mrn",
    "medical_record_number",
    "diagnosis",
}


class DataValidationError(ValueError):
    """Raised when uploaded or loaded CSV data fails schema or safety checks."""


@dataclass
class DataBundle:
    facilities: pd.DataFrame
    suppliers: pd.DataFrame
    medicines: pd.DataFrame
    inventory: pd.DataFrame
    consumption_history: pd.DataFrame
    reference_date: date

    def copy(self) -> "DataBundle":
        return DataBundle(
            facilities=self.facilities.copy(deep=True),
            suppliers=self.suppliers.copy(deep=True),
            medicines=self.medicines.copy(deep=True),
            inventory=self.inventory.copy(deep=True),
            consumption_history=self.consumption_history.copy(deep=True),
            reference_date=self.reference_date,
        )


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        raise DataValidationError("Boolean column contains invalid values (expected true/false).")
    return normalized.astype(bool)


def validate_dataframe(df: pd.DataFrame, table_name: str) -> Tuple[pd.DataFrame, List[str]]:
    """Validate and normalize a DataFrame against MedPulse AI schema & safety rules.

    Returns a cleaned copy of the DataFrame and a list of non-fatal warnings.
    Raises DataValidationError on structural, type, security, or negative-value violations.
    """
    if table_name not in REQUIRED_COLUMNS:
        raise DataValidationError(f"Unknown dataset table: {table_name}.")
    if df is None or df.empty:
        raise DataValidationError(f"Dataset '{table_name}' is empty.")

    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    # Guard against accidental PII columns
    lower_cols = {c.lower() for c in cleaned.columns}
    pii_hits = sorted(lower_cols.intersection(FORBIDDEN_PII_COLUMNS))
    if pii_hits:
        raise DataValidationError(
            f"Upload rejected for '{table_name}': patient-identifiable columns are not permitted ({', '.join(pii_hits)})."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS[table_name] if col not in cleaned.columns]
    if missing_cols:
        raise DataValidationError(
            f"Dataset '{table_name}' is missing required columns: {', '.join(missing_cols)}."
        )

    warnings: List[str] = []

    if table_name == "facilities":
        for col in ["facility_id", "facility_name", "facility_type", "region"]:
            if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
                raise DataValidationError(f"Facilities table contains blank values in '{col}'.")
            cleaned[col] = cleaned[col].astype(str).str.strip()
        for col in ["latitude", "longitude", "storage_capacity_units", "bed_count"]:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[["latitude", "longitude", "storage_capacity_units", "bed_count"]].isna().any().any():
            raise DataValidationError("Facilities table contains non-numeric coordinates or capacity values.")
        if not cleaned["latitude"].between(-90, 90).all() or not cleaned["longitude"].between(-180, 180).all():
            raise DataValidationError("Facilities coordinates must be valid latitude (-90..90) and longitude (-180..180).")
        if (cleaned["storage_capacity_units"] < 0).any() or (cleaned["bed_count"] < 0).any():
            raise DataValidationError("Facilities capacity and bed count must be non-negative.")
        cleaned["cold_chain_capable"] = _coerce_bool_series(cleaned["cold_chain_capable"])
        cleaned["storage_capacity_units"] = cleaned["storage_capacity_units"].astype(int)
        cleaned["bed_count"] = cleaned["bed_count"].astype(int)

    elif table_name == "suppliers":
        for col in ["supplier_id", "supplier_name", "region"]:
            if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
                raise DataValidationError(f"Suppliers table contains blank values in '{col}'.")
            cleaned[col] = cleaned[col].astype(str).str.strip()
        for col in ["avg_lead_time_days", "reliability_score", "min_order_qty"]:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[["avg_lead_time_days", "reliability_score", "min_order_qty"]].isna().any().any():
            raise DataValidationError("Suppliers table contains non-numeric lead time, reliability, or MOQ values.")
        if (cleaned["avg_lead_time_days"] < 0).any() or (cleaned["min_order_qty"] < 0).any():
            raise DataValidationError("Supplier lead time and minimum order quantity must be non-negative.")
        if not cleaned["reliability_score"].between(0.0, 1.0).all():
            raise DataValidationError("Supplier reliability_score must be between 0.0 and 1.0.")
        cleaned["cold_chain_certified"] = _coerce_bool_series(cleaned["cold_chain_certified"])
        cleaned["avg_lead_time_days"] = cleaned["avg_lead_time_days"].astype(int)
        cleaned["min_order_qty"] = cleaned["min_order_qty"].astype(int)

    elif table_name == "medicines":
        for col in ["medicine_id", "medicine_name", "category", "unit", "essential_tier", "primary_supplier_id"]:
            if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
                raise DataValidationError(f"Medicines table contains blank values in '{col}'.")
            cleaned[col] = cleaned[col].astype(str).str.strip()
        for col in ["unit_cost_usd", "shelf_life_days"]:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[["unit_cost_usd", "shelf_life_days"]].isna().any().any():
            raise DataValidationError("Medicines table contains non-numeric cost or shelf-life values.")
        if (cleaned["unit_cost_usd"] < 0).any() or (cleaned["shelf_life_days"] <= 0).any():
            raise DataValidationError("Medicine unit cost must be non-negative and shelf life must be positive.")
        cleaned["requires_cold_chain"] = _coerce_bool_series(cleaned["requires_cold_chain"])
        cleaned["shelf_life_days"] = cleaned["shelf_life_days"].astype(int)

    elif table_name == "inventory":
        for col in ["inventory_id", "facility_id", "medicine_id", "batch_number", "supplier_id"]:
            if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
                raise DataValidationError(f"Inventory table contains blank values in '{col}'.")
            cleaned[col] = cleaned[col].astype(str).str.strip()

        for col in ["quantity_on_hand", "incoming_order_qty"]:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned["quantity_on_hand"].isna().any():
            raise DataValidationError("Inventory 'quantity_on_hand' contains missing or non-numeric values.")
        if (cleaned["quantity_on_hand"] < 0).any():
            raise DataValidationError("Inventory 'quantity_on_hand' cannot be negative.")
        if cleaned["incoming_order_qty"].isna().any():
            warnings.append("Missing values in 'incoming_order_qty' were defaulted to 0.")
            cleaned["incoming_order_qty"] = cleaned["incoming_order_qty"].fillna(0)
        if (cleaned["incoming_order_qty"] < 0).any():
            raise DataValidationError("Inventory 'incoming_order_qty' cannot be negative.")

        cleaned["quantity_on_hand"] = cleaned["quantity_on_hand"].round().astype(int)
        cleaned["incoming_order_qty"] = cleaned["incoming_order_qty"].round().astype(int)

        parsed_exp = pd.to_datetime(cleaned["expiry_date"], errors="coerce")
        if parsed_exp.isna().any():
            bad_count = int(parsed_exp.isna().sum())
            raise DataValidationError(f"Inventory contains {bad_count} invalid 'expiry_date' value(s).")
        cleaned["expiry_date"] = parsed_exp.dt.strftime("%Y-%m-%d")

        parsed_upd = pd.to_datetime(cleaned["last_updated"], errors="coerce")
        if parsed_upd.isna().any():
            warnings.append("Invalid or missing 'last_updated' dates were normalized to today's date.")
            parsed_upd = parsed_upd.fillna(pd.Timestamp(date.today()))
        cleaned["last_updated"] = parsed_upd.dt.strftime("%Y-%m-%d")

    elif table_name == "consumption_history":
        for col in ["facility_id", "medicine_id"]:
            if cleaned[col].isna().any() or (cleaned[col].astype(str).str.strip() == "").any():
                raise DataValidationError(f"Consumption history contains blank values in '{col}'.")
            cleaned[col] = cleaned[col].astype(str).str.strip()

        parsed_dates = pd.to_datetime(cleaned["date"], errors="coerce")
        if parsed_dates.isna().any():
            bad_count = int(parsed_dates.isna().sum())
            raise DataValidationError(f"Consumption history contains {bad_count} invalid 'date' value(s).")
        cleaned["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

        cleaned["units_consumed"] = pd.to_numeric(cleaned["units_consumed"], errors="coerce")
        if cleaned["units_consumed"].isna().any():
            raise DataValidationError("Consumption history 'units_consumed' contains missing or non-numeric values.")
        if (cleaned["units_consumed"] < 0).any():
            raise DataValidationError("Consumption history 'units_consumed' cannot be negative.")
        cleaned["units_consumed"] = cleaned["units_consumed"].round().astype(int)

    return cleaned, warnings


def load_validated_csv_bytes(raw_bytes: bytes, filename: str, table_name: str) -> Tuple[pd.DataFrame, List[str]]:
    """Safely parse and validate an uploaded CSV file from bytes."""
    if not filename.lower().endswith(".csv"):
        raise DataValidationError("Only .csv files are accepted.")
    if len(raw_bytes) == 0:
        raise DataValidationError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise DataValidationError("Uploaded file exceeds the 10 MB safety limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise DataValidationError(f"Could not parse CSV file '{Path(filename).name}'.") from exc

    return validate_dataframe(df, table_name)


def infer_reference_date(consumption_df: pd.DataFrame) -> date:
    """Infer consistent snapshot reference date as max consumption date + 1 day."""
    if consumption_df is None or consumption_df.empty:
        return date.today()
    max_dt = pd.to_datetime(consumption_df["date"], errors="coerce").max()
    if pd.isna(max_dt):
        return date.today()
    return max_dt.date() + timedelta(days=1)


def load_data_bundle(
    data_dir: Union[str, Path] = "data",
    reference_date: Optional[date] = None,
) -> Tuple[DataBundle, List[str]]:
    """Load and validate all 5 CSV datasets from disk."""
    base = Path(data_dir)
    if not base.exists() or not base.is_dir():
        raise DataValidationError("Data directory could not be found.")

    all_warnings: List[str] = []
    tables: Dict[str, pd.DataFrame] = {}

    for table_name in ["facilities", "suppliers", "medicines", "inventory", "consumption_history"]:
        file_path = base / f"{table_name}.csv"
        if not file_path.exists():
            raise DataValidationError(f"Required dataset file '{table_name}.csv' is missing.")
        try:
            raw_df = pd.read_csv(file_path)
        except Exception as exc:
            raise DataValidationError(f"Unable to read '{table_name}.csv'.") from exc
        validated, warns = validate_dataframe(raw_df, table_name)
        tables[table_name] = validated
        all_warnings.extend(warns)

    ref_date = reference_date or infer_reference_date(tables["consumption_history"])
    bundle = DataBundle(
        facilities=tables["facilities"],
        suppliers=tables["suppliers"],
        medicines=tables["medicines"],
        inventory=tables["inventory"],
        consumption_history=tables["consumption_history"],
        reference_date=ref_date,
    )
    return bundle, all_warnings
