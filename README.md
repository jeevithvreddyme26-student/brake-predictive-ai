# Predictive Modeling for Vehicle Stopping Distance & Brake Pad Wear

**Live Interactive Cockpit:** [https://brake-predictive-ai.streamlit.app/](https://brake-predictive-ai.streamlit.app/) *(replace with your exact Streamlit URL if customized)*

---

## Table of Contents

- [Project Overview](#project-overview)
- [Phase Context (AIFE EL CI114AT)](#phase-context-aife-el-ci114at)
- [System Architecture](#system-architecture)
- [Multi-Source Training Dataset](#multi-source-training-dataset)
- [Feature Engineering (13 Leakage-Free Physics Features)](#feature-engineering)
- [Model Training & Algorithms](#model-training--algorithms)
- [Model Performance & Metrics](#model-performance--metrics)
- [Safety Engine, RUL & Health Monitoring](#safety-engine-rul--health-monitoring)
- [Explainable AI (SHAP)](#explainable-ai-shap)
- [Interactive Streamlit Cockpit](#interactive-streamlit-cockpit)
- [Automated Testing Suite](#automated-testing-suite)
- [Repository Structure](#repository-structure)
- [Installation & Quickstart](#installation--quickstart)
- [Deployment on Streamlit Community Cloud](#deployment-on-streamlit-community-cloud)
- [Team](#team)
- [License & Citation](#license--citation)

---

## Project Overview

**brake-predictive-ai** is an end-to-end, physics-informed machine learning pipeline paired with an interactive Streamlit telemetry cockpit. It predicts:

* **Vehicle stopping distance** (in meters, m)
* **Per-stop brake pad wear** (in micrometers, µm)
* **Brake pad health** (in %, %)
* **Brake disc health** (in %, %)
* **Remaining useful life (RUL)** for pads and discs (in kilometers, km)

Rather than relying purely on black-box curve fitting or idealized textbook kinematics, this pipeline combines:

1. A **time-stepped braking physics engine** that simulates thermal rotor fade, road friction (`road_mu`), road grade, kinetic energy dissipation, and sensor noise.
2. **Real-world telemetry datasets** from EV predictive maintenance, driver behavior profiles (Safe / Aggressive / Distracted), and multi-vehicle synthetic telemetry.
3. **Machine learning models** trained strictly on **13 leakage-free physics features**, evaluated via **5-fold `GroupKFold` cross-validation** grouped by `vehicle_id` to prevent vehicle-level data leakage.
4. A **95th-percentile quantile regressor** that provides dynamic safety margins under high-speed, low-grip, and thermal-fade conditions.
5. A **safety & RUL engine** that outputs tiered alerts (`NORMAL`, `CAUTION`, `CRITICAL`) and estimated kilometers remaining before component replacement.
6. A **live Streamlit cockpit** with scenario presets, component health gauges, a braking risk radar, a 25,000 km predictive wear trajectory, and batch CSV scoring.

This project was developed as the **Phase II deliverable** for the **AI Foundations for Engineers (CI114AT)** Experiential Learning course at RV College of Engineering, Department of Mechanical Engineering, **Team No: 8**.

---

## Phase Context (AIFE EL CI114AT)

This repository fulfills the **Phase II: Concept Development and Presentation** requirements (20 marks) of the AIFE EL course rubric:

| Rubric Criterion | Marks | How This Project Addresses It |
|------------------|-------|-------------------------------|
| **Methodological Detailing** | 10 | Complete AI/ML workflow documented: dataset strategy, preprocessing, feature engineering, algorithm selection, system architecture, and evaluation metrics (see `src/`, `app.py`, `tests/`) |
| **Responsible AI & Ethics** | 5 | SHAP explainability, human-in-the-loop dashboard design, local telemetry processing (no PII), and sustainability through optimized replacement windows (see `src/explain_shap.py`, `app.py`) |
| **Concept Paper & Presentation** | 5 | IEEE-format concept paper, Phase-I pitch deck, and this Phase-II implementation in `Our Data/` |

The Phase-I proposal, rubrics, and presentation outline are archived in the `Our Data/` folder for reference.

---

## System Architecture

The end-to-end pipeline follows this flow:

```text
[Physics Simulator] ──┐
[External Telemetry] ─┼─► [Schema & Outlier Alignment] ─► [13 Physics Features]
[OBD-II CSV Logs] ────┘                                           │
                                                                  ▼
                                               [5-Fold GroupKFold Training]
                                                ├─► XGBoost Dual Regressor (Stopping Distance + Pad Wear)
                                                ├─► Random Forest Benchmark (Dual-Target)
                                                └─► 95th-Pct Quantile Regressor (Conservative Upper Bound)
                                                                   │
                                                                   ▼
                                                  [Safety & RUL Engine (km)]
                                                                   │
                                                                   ▼
                                     [Streamlit Cockpit: Live Simulator & Batch CSV]
```

### Stage 1 — Data Generation & Collection

* **`src/physics_sim.py`**: A time-stepped braking simulator that models one stop from initial speed to 0 km/h in 0.05-second increments. It computes deceleration, kinetic energy dissipation, rotor heat buildup and cooling, thermal brake fade (above ~300 °C), and Archard-style pad wear. The `generate_dataset()` function produces 10,000 simulated stops across 100 vehicles with three surface profiles (dry, wet, slippery), optional sensor noise, and 30% stress-mode vehicles for harsher thermal cycles.
* **`src/prepare_external_datasets.py`**: Maps three external CSV sources into the unified project schema:
  * **EV Predictive Maintenance** — driving speed, brake pressure, wear index, load weight, route roughness, ambient temperature.
  * **Driver Behavior** — Safe / Aggressive / Distracted profiles with distinct pressure and thermal signatures.
  * **Synthetic Telemetry** — Multi-vehicle logs across 50 vehicles with speed, pad wear mm, brake temperature, and pedal position.
* **`src/ingest_real_data.py`**: Extracts discrete braking events from raw OBD-II time-series logs (timestamp, speed, altitude) by detecting deceleration events and computing initial speed, distance, road grade, and estimated brake pressure.

### Stage 2 — Dataset Integration

* **`src/build_training_data.py`**: Merges the physics dataset, ingested real-telemetry events, and any pre-formatted CSVs in `data/raw/events/` into a single combined training table. Missing targets (`stopping_distance_m` or `pad_wear_um`) are filled by running the physics simulator on each row. All rows are labeled by `data_source` and validated against required physical columns.

### Stage 3 — Feature Engineering

* **`src/features.py`**: Constructs 13 leakage-free physics-informed features and splits data using `GroupShuffleSplit` grouped by `vehicle_id` so no vehicle appears in both training and test sets. Pad-wear history is lagged by one stop to prevent target leakage.

### Stage 4 — Model Training

* **`src/train_models.py`**: Runs 5-fold GroupKFold cross-validation, then fits final production models:
  * **XGBoost** (primary) — separate regressors for stopping distance and pad wear.
  * **Random Forest** (benchmark) — `MultiOutputRegressor` dual-target model.
  * **XGBoost 95th-percentile Quantile Regressor** — dynamic conservative upper bound for safety margins.
* Models are serialized to `models/` as `.joblib` artifacts along with `feature_cols.joblib` (the ordered 13-feature schema enforced at inference time).

### Stage 5 — Safety & RUL Engine

* **`src/safety_metrics.py`**: Computes pad and disc health percentages, estimated kilometers left before replacement (2.0 mm pad / 22.0 mm disc limits), dynamic conservative stopping distance, and tiered safety status (`NORMAL`, `CAUTION`, `CRITICAL`) with plain-English alert reasons.

### Stage 6 — Explainable AI

* **`src/explain_shap.py`**: Uses `shap.TreeExplainer` to rank physical drivers of stopping distance and pad wear, isolates critical rotor temperature thresholds, and saves a SHAP summary bar chart.

### Stage 7 — Interactive Dashboard

* **`app.py`**: A two-tab Streamlit application:
  * **Tab 1 — Live Telemetry Cockpit**: Scenario presets, real-time sliders, XGBoost/Random Forest predictions, health gauges, risk radar, and 25,000 km wear trajectory.
  * **Tab 2 — Batch CSV Scoring**: Upload braking telemetry CSVs, per-row predictions, fleet summary KPIs, health gauges, risk radar, and downloadable scored CSV.

---

## Multi-Source Training Dataset

The combined dataset contains **19,814 braking events**:

| Data Source | Rows | Description |
|-------------|------|-------------|
| **`physics_sim`** | 10,000 | Time-stepped braking simulation with thermal rotor fade, surface friction (`road_mu`), road grade, kinetic energy, and sensor noise |
| **`ext_ev_maint`** | 5,000 | Sampled from EV Predictive Maintenance telemetry (`Driving_Speed`, `Brake_Pressure`, `Load_Weight`, `Route_Roughness`, `Ambient_Temperature`) |
| **`ext_driver_behavior`** | 3,000 | Sampled across *Safe*, *Aggressive*, and *Distracted* driving profiles with distinct thermal and braking pressure signatures |
| **`ext_synthetic_telemetry`** | 1,812 | Multi-vehicle sensor logs across 50 vehicles (`vehicle_speed_kph`, `brake_pad_wear_mm`, `brake_temp_c`, `brake_pedal_pos_percent`) |
| **`real_telemetry`** | 2 | Parsed OBD-II speed/altitude braking event logs |
| **Total Combined Dataset** | **19,814** | **Unified schema validated against physical bounds and grouped by `vehicle_id`** |

---

## Feature Engineering (13 Leakage-Free Physics Features)

All models are trained exclusively on these 13 features. `ideal_stopping_dist_m` is computed during preprocessing but excluded from the final model input to prevent leakage via the physics shortcut.

| # | Feature | Description |
|---|---------|-------------|
| 1 | `initial_speed_kmh` | Vehicle speed at brake application |
| 2 | `vehicle_mass_kg` | Total vehicle mass including payload |
| 3 | `road_grade_deg` | Road slope in degrees (negative = downhill) |
| 4 | `road_mu` | Tire-road friction coefficient |
| 5 | `brake_pressure_bar` | Hydraulic brake line pressure |
| 6 | `initial_rotor_temp_c` | Brake rotor temperature at stop start |
| 7 | `ambient_temp_c` | Ambient air temperature |
| 8 | `pad_thickness_mm` | Current brake pad thickness |
| 9 | `cumulative_stops` | Lifetime braking event count |
| 10 | `kinetic_energy_kj` | Derived: `0.5 × mass × velocity²` |
| 11 | `thermal_headroom_c` | Derived: `rotor_temp − ambient_temp` |
| 12 | `brake_power_index` | Derived: `speed × pressure × mass/1000` |
| 13 | `rolling_3stop_wear_um` | Derived: lagged 3-stop average wear (shifted by 1 to prevent target leakage) |

**Leakage prevention:** The current stop's `pad_wear_um` target is never used as its own feature. Wear history is shifted by one stop per vehicle, and train/test splits are grouped by `vehicle_id`.

---

## Model Training & Algorithms

Three model families are trained and compared:

| Model | Role | Architecture |
|-------|------|--------------|
| **XGBoost** | Primary regressor | Separate `XGBRegressor` for stopping distance and pad wear; monotonic physics constraints (e.g., higher speed/mass/heat → longer distance); non-negative clipping |
| **Random Forest** | Benchmark | `MultiOutputRegressor(RandomForestRegressor)` dual-target model |
| **XGBoost Quantile (q95)** | Safety bound | `objective="reg:quantileerror"`, `quantile_alpha=0.95`; predicts conservative upper bound |

**Validation strategy:**
* **5-Fold GroupKFold Cross-Validation** grouped by `vehicle_id` — ensures unseen vehicles in every fold, preventing vehicle-level data leakage.
* **High-risk holdout evaluation** on stops where `initial_speed_kmh > 90` OR `road_mu < 0.45` (severe conditions: high speed, low grip).

Models and the feature schema are saved to `models/`:
* `xgb_stopping_dist.joblib`
* `xgb_pad_wear.joblib`
* `xgb_stopping_dist_q95.joblib`
* `random_forest_dual.joblib`
* `feature_cols.joblib`

---

## Model Performance & Metrics

All models are evaluated using **5-fold `GroupKFold` cross-validation** without using ideal stopping-distance shortcuts.

### 1. 5-Fold GroupKFold Cross-Validation (Unseen Vehicles)

| Model | Stopping Distance MAE | Brake Pad Wear MAE |
|-------|----------------------|-------------------|
| **XGBoost (Primary)** | **2.505 m** | **0.0194 µm** |
| **Random Forest (Benchmark)** | 2.954 m | 0.0236 µm |

### 2. High-Risk Holdout Evaluation (`n = 1,645` Critical Stops)

*Evaluated on unseen vehicles under severe conditions (`initial_speed_kmh > 90` OR `road_mu < 0.45`):*

| Model | Target | MAE | RMSE | R² |
|-------|--------|-----|------|----|
| **XGBoost High-Risk** | Stopping Distance (m) | **4.779 m** | **8.951 m** | **0.9720** |
| **XGBoost High-Risk** | Pad Wear (µm) | **0.036 µm** | **0.063 µm** | **0.9770** |
| **Random Forest High-Risk** | Stopping Distance (m) | 5.719 m | 10.490 m | 0.9615 |
| **Random Forest High-Risk** | Pad Wear (µm) | 0.045 µm | 0.077 µm | 0.9650 |

### 3. Dynamic Safety Margin (95th-Percentile Quantile Regressor)

* **Holdout Coverage:** **98.0%** of actual stopping distances fall below the predicted conservative upper bound (`Safe Upper Bound`), dynamically widening the buffer on wet roads, steep descents, and hot rotors.

---

## Safety Engine, RUL & Health Monitoring

**`src/safety_metrics.py`** converts raw predictions into actionable maintenance intelligence:

* **Brake Pad Health %** = `(current_thickness − 2.0 mm min) / (12.0 mm new − 2.0 mm min) × 100`
* **Brake Disc Health %** = `(current_thickness − 22.0 mm min) / (26.0 mm new − 22.0 mm min) × 100`, with thermal stress acceleration above 220 °C
* **Estimated Kilometers Left** = remaining stops × average km per stop
* **Dynamic Conservative Distance** = predicted distance + quantile-derived safety buffer (or fixed 6.3 m fallback)
* **Safety Tiers:**
  * `NORMAL` — all parameters within bounds
  * `CAUTION` — pad/disc wearing, elevated temperature, or distance > 105 m
  * `CRITICAL` — distance > 140 m, health ≤ 10%, or rotor > 280 °C

---

## Explainable AI (SHAP)

**`src/explain_shap.py`** applies `shap.TreeExplainer` to the trained XGBoost models:

* **Global feature importance** ranks physical drivers (e.g., initial speed and road friction dominate stopping distance).
* **Thermal threshold discovery** pinpoints the exact rotor temperature where brake fade and wear accelerate non-linearly.
* **Per-stop waterfall explanations** show how many meters each condition added to an individual stop (e.g., "+8.5 m from 390 °C rotor heat").
* Output chart saved to `data/processed/shap_stopping_distance_bar.png`.

This ensures the system is **not a black box** — mechanics and fleet managers can verify that every alert aligns with physical brake behavior.

---

## Interactive Streamlit Cockpit

**`app.py`** deploys a two-tab web dashboard:

### Tab 1 — Live Telemetry Cockpit

* **Scenario Presets:** Custom, Dry Highway Cruise, Wet City Stop-and-Go, Steep Downhill Fade, Worn Pad + Slippery Road
* **Real-Time Inputs:** Sliders for speed, mass, road grade, friction, brake pressure, rotor temperature, ambient temperature, pad thickness, disc thickness, km per stop, cumulative stops
* **Predictions:** XGBoost and Random Forest stopping distance, pad wear per stop, kinetic energy
* **Safety:** Conservative upper bound with dynamic buffer, NORMAL / CAUTION / CRITICAL alert banner
* **Component Health:** Plotly radial gauges for pad health (%) and disc health (%) with estimated kilometers left
* **Risk Radar:** 6-axis chart (Speed Load, Low Grip Risk, Downhill Stress, Thermal Fade, Pad Wear Risk, Disc Wear Risk)
* **Wear Trajectory:** 25,000 km predictive pad thickness chart under Current, Gentle Highway (0.65×), and Aggressive/Downhill (1.45×) driving styles, with a 2.0 mm minimum safe limit line

### Tab 2 — Batch CSV Scoring

* Upload any braking telemetry CSV with required columns
* Optional `vehicle_id` filter for single-vehicle or fleet-wide analysis
* Per-row predictions: stopping distance, conservative distance, pad wear
* Aggregate fleet KPIs: mean speed, mass, grade, friction, rotor temperature, pad thickness, wear per stop
* Component health gauges and dataset risk radar matching Tab 1
* Downloadable fully scored CSV (`analyzed_braking_telemetry.csv`)

---

## Automated Testing Suite

**`tests/test_pipeline.py`** (4 tests, all passing):

1. **`test_physics_speed_and_grip_invariants`** — Verifies higher speed, lower `road_mu`, and downhill grade all increase simulated stopping distance.
2. **`test_group_split_has_no_vehicle_leakage`** — Confirms train/test splits share zero `vehicle_id` values.
3. **`test_saved_models_predict_non_negative`** — Ensures saved XGBoost models load cleanly and return finite, non-negative predictions.
4. **`test_safety_metrics_triggers_critical_at_wear_limit`** — Validates that a pad at exactly 2.0 mm returns 0% health, 0 km left, and `CRITICAL` status.

Run with:
```bash
python -m pytest -v
```

---

## Repository Structure

```
brake-predictive-ai/
├── app.py                              # Two-tab Streamlit telemetry cockpit (Live Simulator & Batch CSV Analysis)
├── requirements.txt                    # Linux-compatible cloud deployment dependencies
├── pytest.ini                          # Automated test suite configuration (pythonpath = .)
├── README.md                           # This documentation
├── .gitignore                          # Git ignore rules (venv, caches, raw CSVs, OS files)
├── .gitattributes                      # Line-ending normalization
├── generate_pptx.py                    # Script to auto-generate Phase 2 pitch deck
├── generate_pptx_phase2.py             # Enhanced Phase 2 pitch deck generator
├── verify_pptx.py                      # PPTX integrity checker
├── data/
│   ├── raw/
│   │   ├── dataset.csv
│   │   ├── Driver_Behavior.csv
│   │   ├── EV_Predictive_Maintenance_Dataset_15min.csv
│   │   ├── sample_obd_telemetry.csv
│   │   ├── synthetic_telemetry_data.csv
│   │   └── events/
│   │       ├── ext_driver_behavior.csv
│   │       ├── ext_ev_maint.csv
│   │       └── ext_synthetic_telemetry.csv
│   └── processed/
│       ├── braking_dataset.csv         # Combined training dataset (19,814 rows)
│       ├── ingested_real_events.csv    # OBD-II extracted braking events
│       └── shap_stopping_distance_bar.png  # SHAP feature importance chart
├── models/
│   ├── random_forest_dual.joblib       # Compressed dual-target Random Forest benchmark
│   ├── xgb_stopping_dist.joblib        # Trained XGBoost stopping distance regressor
│   ├── xgb_pad_wear.joblib             # Trained XGBoost pad wear regressor
│   ├── xgb_stopping_dist_q95.joblib    # 95th-percentile quantile regressor
│   └── feature_cols.joblib             # Ordered 13-feature schema for inference
├── src/
│   ├── physics_sim.py                  # Time-stepped braking dynamics & thermal fade simulator
│   ├── prepare_external_datasets.py    # Cleans outliers and maps external CSVs to unified schema
│   ├── ingest_real_data.py             # Extracts braking events from raw OBD-II speed/altitude logs
│   ├── build_training_data.py          # Merges multi-source datasets and fills missing physics targets
│   ├── features.py                     # Leakage-free physics feature engineering & grouped splits
│   ├── train_models.py                 # GroupKFold CV, high-risk holdout, model serialization
│   ├── safety_metrics.py               # Pad/disc health (%), RUL (km), safety buffers, tiered alerts
│   └── explain_shap.py                 # SHAP feature attribution & interpretability utilities
├── tests/
│   └── test_pipeline.py                # Pytest suite: physics invariants, zero leakage, alerts
└── Our Data/                           # Course deliverables (CI114AT EL Phase I & II)
    ├── AI_Predictive_Modeling_Braking_Final_Concept_Paper.pdf
    ├── AIFE EL rubrics and Evaluation form (1).pdf
    └── AIFE EL Phase-I Presentation (1).pptx
```

---

## Installation & Quickstart

### Prerequisites

* Python 3.10+ (tested on 3.14)
* `pip` and `venv`

### Step 1 — Create & Activate Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows Command Prompt)
venv\Scripts\activate.bat

# Activate (Windows PowerShell)
venv\Scripts\Activate.ps1

# Activate (macOS / Linux)
source venv/bin/activate
```

You should see `(venv)` prefixed in your terminal prompt.

### Step 2 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` contains:
```
streamlit
pandas
numpy
scikit-learn
xgboost
joblib
plotly
```

Additional packages used by optional scripts:
* `shap` — for `src/explain_shap.py`
* `pytest` — for `tests/test_pipeline.py`
* `python-pptx` — for `generate_pptx_phase2.py`

### Step 3 — Generate Data, Train Models, & Run Tests

```bash
# 1. Generate the physics-based braking dataset
python src/physics_sim.py

# 2. Map external datasets into the project schema
python src/prepare_external_datasets.py

# 3. Merge all sources into the combined training dataset
python src/build_training_data.py

# 4. Train models (XGBoost, Random Forest, Quantile) and save artifacts
python src/train_models.py

# 5. Run the automated test suite
python -m pytest -v
```

### Step 4 — Launch the Interactive Dashboard

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Deployment on Streamlit Community Cloud

This app is configured for one-click deployment on [Streamlit Community Cloud](https://share.streamlit.io/):

1. **Push to GitHub:** Create a public repository and push this project (ensure `venv/`, `data/raw/*.csv`, and `data/raw/events/*.csv` are in `.gitignore`).
2. **Compress large models:** `random_forest_dual.joblib` may exceed GitHub's 100 MB single-file limit. Compress with:
   ```bash
   python -c "import joblib; m = joblib.load('models/random_forest_dual.joblib'); joblib.dump(m, 'models/random_forest_dual.joblib', compress=3)"
   ```
3. **Connect Repository:** Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and click **Create app**.
4. **Configure:**
   * **Repository:** `<your-username>/brake-predictive-ai`
   * **Branch:** `main`
   * **Main file path:** `app.py`
   * **Python version:** 3.14 (or highest available)
5. **Deploy:** Click **Deploy!** Future `git push` to `main` automatically redeploys.

---

## Team

**Team No: 8 — Department of Mechanical Engineering, RV College of Engineering**

| Member | USN | Roll No |
|--------|-----|---------|
| Dev Poovaiah Mukkatira | RVCE26BME111 | 39 |
| Biddanda Karan Kushalappa | RVCE26BME067 | 36 |
| Kishan S Reddy | RVCE26BME076 | 58 |
| Jeevith V Reddy | RVCE26BME075 | 54 |

---

## License & Citation

This project was developed as part of the **AI Foundations for Engineers (CI114AT)** Experiential Learning course at RV College of Engineering. The concept paper, rubrics, and Phase-I presentation are archived in `Our Data/`.

If you use this work, please cite:

> Team No: 8, RV College of Engineering. "AI-Based Predictive Modeling for Vehicle Stopping Distance and Brake Pad Wear." CI114AT Experiential Learning Phase II, 2026.

---