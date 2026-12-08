"""Optional Google Gemini natural-language explanation service.

Uses the official Google Gen AI SDK (`google-genai`) when GEMINI_API_KEY is
configured via environment variables or Streamlit secrets. Always falls back
cleanly to deterministic offline intelligence and never sends PII.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv


load_dotenv()


def get_gemini_status() -> Tuple[bool, str]:
    """Check whether a Gemini API key is configured without exposing its value."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            import streamlit as st

            if "GEMINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass

    if not api_key:
        return False, "Not configured (using deterministic offline engine)"

    try:
        from google import genai  # noqa: F401
    except ImportError:
        return False, "API key detected, but google-genai SDK is not installed (using offline fallback)"

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return True, f"Configured (Google Gen AI SDK, model: {model_name})"


def _get_api_key_and_model() -> Tuple[Optional[str], str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    if not api_key:
        try:
            import streamlit as st

            if "GEMINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if "GEMINI_MODEL" in st.secrets:
                model_name = str(st.secrets["GEMINI_MODEL"]).strip() or model_name
        except Exception:
            pass
    return (api_key or None), model_name


def generate_natural_language_brief(
    decision_item: Dict[str, Any],
) -> Tuple[str, str]:
    """Generate an executive natural-language explanation for a supply decision.

    Returns (explanation_text, engine_label). Never exposes API keys or raw errors,
    and sends only non-PII aggregate facility/medicine supply metrics.
    """
    deterministic_summary = (
        f"**Situation:** {decision_item['what_is_happening']}\n\n"
        f"**Root Cause:** {decision_item['why_it_happening']}\n\n"
        f"**Risk If Unaddressed:** {decision_item['if_no_action']}\n\n"
        f"**Recommended Next Step:** {decision_item['what_to_do_next']}\n\n"
        f"**Expected Benefit (Simulated Estimate):** {decision_item['expected_benefit']}"
    )

    api_key, model_name = _get_api_key_and_model()
    if not api_key:
        return deterministic_summary, "Deterministic Rule Engine (Offline)"

    try:
        from google import genai

        # Sanitized operational payload (zero patient-identifiable data)
        prompt = (
            "You are a healthcare supply-chain decision advisor for MedPulse AI. "
            "Write a concise, clear 4-5 sentence operational brief for a clinic/hospital supply manager "
            "using ONLY the aggregate operational metrics below. Do not invent numbers.\n\n"
            f"- Facility: {decision_item.get('facility_name')}\n"
            f"- Medicine: {decision_item.get('medicine_name')}\n"
            f"- Priority: {decision_item.get('priority')}\n"
            f"- Category: {decision_item.get('decision_type')}\n"
            f"- What is happening: {decision_item.get('what_is_happening')}\n"
            f"- Why: {decision_item.get('why_it_happening')}\n"
            f"- Impact if no action: {decision_item.get('if_no_action')}\n"
            f"- Recommended action: {decision_item.get('what_to_do_next')}\n"
            f"- Expected benefit: {decision_item.get('expected_benefit')}\n"
        )

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if text and text.strip():
            return text.strip(), f"Google Gemini ({model_name})"
        return deterministic_summary, "Deterministic Rule Engine (Offline Fallback)"
    except Exception:
        return deterministic_summary, "Deterministic Rule Engine (Offline Fallback)"
