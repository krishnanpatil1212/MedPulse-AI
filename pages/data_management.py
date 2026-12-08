"""Page 9: Secure Data Management & CSV Validation."""

from __future__ import annotations

import streamlit as st

from modules.analytics_pipeline import AnalysisSnapshot
from modules.data_loader import (
    REQUIRED_COLUMNS,
    DataBundle,
    DataValidationError,
    infer_reference_date,
    load_validated_csv_bytes,
)
from modules.ui_helpers import csv_download_button, render_page_header


def render(bundle: DataBundle, analysis: AnalysisSnapshot) -> None:
    render_page_header(
        "Data Management & Validation",
        "Inspect active synthetic datasets, export CSV snapshots, or upload validated operational CSVs (zero PII permitted).",
    )

    table_map = {
        "facilities": bundle.facilities,
        "suppliers": bundle.suppliers,
        "medicines": bundle.medicines,
        "inventory": bundle.inventory,
        "consumption_history": bundle.consumption_history,
    }

    col_info, col_reset = st.columns([3, 1])
    with col_info:
        st.caption(
            "Security controls enforced on every upload: `.csv` extension check, 10 MB size limit, required-column verification, "
            "numeric/date type checks, non-negative stock enforcement, and patient-identifiable information (PII) rejection."
        )
    with col_reset:
        if st.button("Restore Demo Dataset", type="secondary", use_container_width=True, key="dm_reset"):
            st.session_state["active_bundle"] = st.session_state["baseline_bundle"].copy()
            st.session_state["scenario_label"] = "Baseline Demo Dataset"
            st.session_state["transfer_log"] = []
            st.rerun()

    st.markdown("---")
    st.subheader("Upload & Validate Custom Dataset CSV")
    up1, up2 = st.columns([1.0, 2.0])
    target_table = up1.selectbox("Select Target Table", list(REQUIRED_COLUMNS.keys()), key="dm_target")
    st.caption(f"Required columns for `{target_table}`: `{', '.join(REQUIRED_COLUMNS[target_table])}`")

    uploaded = up2.file_uploader(
        f"Upload CSV for {target_table}",
        type=["csv"],
        key="dm_uploader",
        help="Maximum size 10 MB. Must match required schema and contain zero patient-identifiable data.",
    )

    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            validated_df, warns = load_validated_csv_bytes(raw_bytes, uploaded.name, target_table)
            for w in warns:
                st.warning(w)
            st.success(f"Validated {len(validated_df)} rows for `{target_table}` successfully.")
            if st.button(f"Apply Uploaded `{target_table}` to Active Session", type="primary", key="dm_apply"):
                updated = bundle.copy()
                setattr(updated, target_table, validated_df)
                if target_table == "consumption_history":
                    updated.reference_date = infer_reference_date(validated_df)
                st.session_state["active_bundle"] = updated
                st.session_state["scenario_label"] = f"Custom Upload ({target_table})"
                st.rerun()
        except DataValidationError as err:
            st.error(f"Validation Failed: {err}")
        except Exception:
            st.error("Validation Failed: Unable to process the uploaded CSV safely.")

    st.markdown("---")
    st.subheader("Active Dataset Inspector")
    inspect_table = st.selectbox("Inspect Table", list(table_map.keys()), key="dm_inspect")
    df_view = table_map[inspect_table]
    st.write(f"**{inspect_table}.csv** — {len(df_view):,} rows x {len(df_view.columns)} columns")
    st.dataframe(df_view.head(200), use_container_width=True, hide_index=True)
    csv_download_button(df_view, f"Download {inspect_table}.csv", f"{inspect_table}.csv", f"dm_dl_{inspect_table}")
