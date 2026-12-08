# MedPulse AI
### Predict. Prevent. Redistribute.
**AI-Powered Last-Mile Healthcare Supply Intelligence Platform**

MedPulse AI is a lightweight, modular healthcare supply-chain intelligence platform built to prevent medicine stockouts, minimize expiry wastage, and intelligently redistribute surplus medicines across regional clinics and hospitals.

---

## 1. Problem Statement: The Last-Mile Healthcare Crisis

Healthcare facilities, rural clinics, community health centers, and hospitals frequently struggle with:
- **Unexpected medicine stockouts** that interrupt essential treatment.
- **Medicine wastage from expiry** due to static stock rotation and poor shelf-life visibility.
- **Fragmented inventory visibility** across nearby facilities.
- **Inefficient redistribution** of usable surplus medicines.
- **Reactive, delayed procurement** that ignores lead-time variability or duplicates incoming orders.
- **Lack of predictive, explainable supply-chain intelligence**.

---

## 2. Proposed Solution

MedPulse AI transforms static facility spreadsheets into a connected, proactive decision platform using **five integrated intelligence modules** plus an **Impact Center** and **Interactive Scenario Simulator** — running 100% offline with synthetic data and zero paid API dependencies.

### Unique Innovation: Medicine Rescue Network
Unlike ordinary inventory dashboards, MedPulse AI's **Medicine Rescue Network** actively links facilities holding **near-expiry or safe surplus stock** with neighboring facilities facing **predicted shortages**:
1. Identifies facilities with safe transferable surplus (strictly preserving donor safety stock and 7-day local reserves).
2. Identifies facilities facing critical, high, or medium stockout risk.
3. Enforces **FEFO (First Expiry, First Out)** batch selection and blocks expired or `<7`-day batches.
4. Verifies cold-chain capability at the recipient facility.
5. Calculates great-circle distance (Haversine) and **simulated** road transit times.
6. Explains every transfer recommendation clearly and allows live one-click transfer simulation.

---

## 3. Core Features

1. **Module 1 — Predictive Stockout Intelligence**: Computes daily consumption averages, linear-regression demand trends, dynamic safety stock, estimated days until stockout, projected stockout dates, risk tiers (`Critical`, `High`, `Medium`, `Low`), and data-quality/forecast-confidence indicators (`High`, `Medium`, `Low`).
2. **Module 2 — Medicine Expiry Intelligence (FEFO)**: Tracks batches across Expired, `0–30`, `31–60`, and `61–90` day windows; estimates FEFO-adjusted potential wastage; quarantines expired/unsuitable stock; and recommends prioritized dispensing, safe redistribution, or procurement holds.
3. **Module 3 — Smart Redistribution Engine (Medicine Rescue Network)**: Interactive geographical map (simulated routes), safety-stock protection, cold-chain checks, and live "Simulate Accept Transfer" inventory updates.
4. **Module 4 — Intelligent Procurement**: Calculates reorder points (`lead_time_demand + safety_stock`), respects supplier minimum order quantities (MOQs), prevents duplicate POs when incoming orders cover demand, and offsets order quantities for rescue transfers or near-expiry surpluses.
5. **Module 5 — AI Decision Intelligence Center**: Generates prioritized 7-part operational briefs (What, Why, Facility, Medicine, Risk if unaddressed, Next Step, Expected Benefit) using a deterministic rule engine by default, with optional natural-language brief generation via the official **Google Gen AI SDK (`google-genai`)**.
6. **Impact Center**: Displays simulated before-and-after outcomes (stockout days prevented, units rescued from expiry, wastage avoided, procurement optimized, facilities helped, and potential financial savings).
7. **Scenario Simulator**: Live interactive stress-tests for **Scenario A (Sudden Demand Increase)**, **Scenario B (Medicine Expiry Rescue)**, and **Scenario C (Supplier Delay)** with one-click reset to the baseline demo dataset.
8. **Secure Data Management**: CSV upload validator with schema checks, type/date checks, non-negative stock enforcement, file-size limits, and patient-identifiable information (PII) rejection.

---

## 4. System Architecture

```mermaid
flowchart TD
    CSV["Simulated CSV Datasets\n(facilities, suppliers, medicines,\ninventory, consumption_history)"] --> VAL["Data Loader & Security Validator\n(Schema, Types, Dates, Non-Negative, No PII)"]
    VAL --> M1["Module 1: Predictive Stockout\n(Forecasting + Linear Trend + Confidence)"]
    VAL --> M2["Module 2: Expiry Intelligence\n(FEFO Windows + Wastage Estimation)"]
    M1 --> M3["Module 3: Medicine Rescue Network\n(Surplus-Shortage Matching + Haversine)"]
    M2 --> M3
    M1 --> M4["Module 4: Intelligent Procurement\n(Reorder Points + Dedup + Rescue Offsets)"]
    M2 --> M4
    M3 --> M4
    M1 --> M5["Module 5: AI Decision Center\n(Deterministic Rules + Optional Gemini SDK)"]
    M2 --> M5
    M3 --> M5
    M4 --> M5
    M3 --> IMP["Impact Center\n(Simulated Before/After Metrics)"]
    M4 --> IMP
    SIM["Scenario Simulator\n(Demand Surge / Expiry Rescue / Supplier Delay)"] --> VAL
```

### Medicine Rescue Workflow

```mermaid
sequenceDiagram
    participant F as Predictive Stockout Engine
    participant E as FEFO Expiry Engine
    participant R as Medicine Rescue Network
    participant U as Supply Manager (UI)

    F->>R: Shortage facilities & required quantities
    E->>R: Eligible near-expiry & surplus batches (>=7d shelf life)
    R->>R: Verify donor safety stock, cold-chain & simulated transit
    R->>U: Ranked transfer matches with distance, time & rationale
    U->>R: Click "Simulate Accept Transfer"
    R->>F: Update donor & recipient batch inventory consistently
```

---

## 5. Technology Stack

- **Language:** Python 3.11+
- **Web UI:** Streamlit
- **Data & Numerics:** Pandas, NumPy
- **Forecasting Trend Analytics:** Scikit-learn (`LinearRegression`)
- **Visualization:** Plotly (interactive charts & geographical network map)
- **Optional AI Enhancement:** Google Gemini via official `google-genai` SDK
- **Testing:** `pytest`

---

## 6. Dataset Explanation

All data in `data/` is **100% synthetic** and contains zero patient-identifiable information:
- `data/facilities.csv`: 6 regional healthcare facilities with coordinates, facility types, bed counts, and cold-chain capabilities.
- `data/suppliers.csv`: 5 suppliers with lead times (3–14 days), reliability scores, and minimum order quantities.
- `data/medicines.csv`: 16 essential medicines with therapeutic categories, unit costs, cold-chain requirements, and primary suppliers.
- `data/inventory.csv`: Multi-batch stock records with expiry dates, quantities on hand, and incoming orders (curating shortage, surplus, near-expiry, expired quarantine, and delayed-supply scenarios).
- `data/consumption_history.csv`: 90 days of daily facility-medicine consumption history (including rising demand trends and intentionally sparse series to test forecast confidence).

---

## 7. Installation & Running

```bash
# 1. Clone the repository
git clone https://github.com/krishnanpatil1212/MedPulse-AI.git
cd MedPulse-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit application
streamlit run app.py
```

---

## 8. Running Automated Tests

```bash
pytest -v
```

---

## 9. Optional Google Gemini Configuration

MedPulse AI works completely offline without any API key. To optionally enable natural-language executive briefs using the official `google-genai` SDK:

1. Copy `.env.example` to `.env` (never commit `.env` to Git):
   ```bash
   cp .env.example .env
   ```
2. Add your API key from Google AI Studio to `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
   *(Alternatively, configure `GEMINI_API_KEY` in `.streamlit/secrets.toml`, which is also gitignored.)*
3. Only non-PII, aggregate operational metrics are sent to Gemini; if the key is missing or unreachable, MedPulse AI falls back to its deterministic rule-based engine.

---

## 10. Security Measures

- Strict CSV schema, data-type, and ISO date validation before any data enters analytics.
- Non-negative enforcement on inventory quantities and consumption counts.
- Upload guardrails: `.csv`-only extension check, 10 MB size cap, and automated rejection of patient-identifiable columns (`patient_id`, `patient_name`, `dob`, `ssn`, `aadhaar`, etc.).
- API keys loaded solely via environment variables or `st.secrets`; never hardcoded or displayed in the UI.
- Sanitized user-facing error messages with no raw stack traces exposed.

---

## 11. Limitations & Future Improvements

**Current Limitations:**
- Uses synthetic simulated datasets rather than live hospital ERP/LMIS feeds.
- Transport times and distances use Haversine geometry with a simulated road circuity factor rather than live traffic routing.
- Impact Center savings and days-prevented figures are simulated estimates.

**Future Improvements:**
- Integration with national eLMIS / DHIS2 / FHIR supply endpoints.
- Multi-echelon batch-lot optimization using linear programming (`scipy.optimize.milp`).
- Role-based facility approval workflows and persistent audit trails.

---

## 12. Hackathon Live Demonstration Workflow

1. **Executive Dashboard:** Show network-wide visibility across 6 facilities, 16 medicines, critical alerts, and overall supply risk.
2. **Predictive Stockout Intelligence:** Inspect *Sahyadri Rural Health Post* running critically low on *Amoxicillin 500mg* (`<3` days remaining vs 3-day lead time) and *Nashik Urban Referral Hospital*'s rising *Salbutamol* demand.
3. **Expiry Intelligence (FEFO):** Highlight near-expiry *Insulin Glargine* and *Ceftriaxone* batches at *Pimpri Community Health Center* and the quarantined expired batch.
4. **Medicine Rescue Network:** View the interactive map, inspect why *Pune Central District Hospital* and *Pimpri CHC* are matched with shortage facilities while staying above safety stock, and click **Simulate Accept Transfer**.
5. **Procurement Intelligence:** Show how incoming orders and rescue transfers prevent duplicate purchase orders.
6. **AI Decision Center:** Walk through a 7-part explainable decision brief.
7. **Impact Center:** Present simulated before-and-after stockout and wastage reductions.
8. **Scenario Simulator:** Trigger **Scenario A (+80% Demand Surge)** or **Scenario C (Supplier Delay)** to demonstrate real-time recalculation, then click **Reset Demo Dataset**.
