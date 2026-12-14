# Predictive Modeling for Vehicle Stopping Distance & Brake Pad Wear

**Live Interactive Cockpit:** [https://brake-predictive-ai.streamlit.app/](https://brake-predictive-ai.streamlit.app/) *(replace with your exact Streamlit URL if customized)*

---

## Project Overview

An end-to-end, physics-informed machine learning pipeline and interactive Streamlit telemetry cockpit for predicting **vehicle stopping distance (m)**, **per-stop brake pad wear (µm)**, **component health (%)**, and **remaining useful life (km)**.

Rather than relying purely on black-box curve fitting, the pipeline combines a time-stepped braking physics engine with real-world EV predictive maintenance, driver behavior, and multi-vehicle telemetry datasets. Models are trained strictly on **13 leakage-free physics features**—evaluated via 5-fold `GroupKFold` cross-validation grouped by `vehicle_id`—and paired with a **95th-percentile quantile regressor** to provide dynamic safety margins under high-speed, low-grip, and thermal-fade conditions.

### Multi-Source Training Dataset (19,814 Braking Events)

| Data Source | Rows | Description |
| :--- | :---: | :--- |
| **`physics_sim`** | 10,000 | Time-stepped braking simulation incorporating thermal rotor fade, surface friction (`road_mu`), road grade, kinetic energy, and sensor noise |
| **`ext_ev_maint`** | 5,000 | Sampled from EV Predictive Maintenance telemetry (`Driving_Speed`, `Brake_Pressure`, `Load_Weight`, `Route_Roughness`, `Ambient_Temperature`) |
| **`ext_driver_behavior`** | 3,000 | Sampled across *Safe*, *Aggressive*, and *Distracted* driving profiles with distinct thermal and braking pressure signatures |
| **`ext_synthetic_telemetry`** | 1,812 | Multi-vehicle sensor logs across 50 vehicles (`vehicle_speed_kph`, `brake_pad_wear_mm`, `brake_temp_c`, `brake_pedal_pos_percent`) |
| **`real_telemetry`** | 2 | Parsed OBD-II speed/altitude braking event logs |
| **Total Combined Dataset** | **19,814** | **Unified schema validated against physical bounds and grouped by `vehicle_id`** |

---

## Model Performance & Metrics Summary

All models are evaluated using **5-fold `GroupKFold` cross-validation** (`vehicle_id` groups) to prevent vehicle-level data leakage, without using ideal stopping-distance shortcuts.

### 1. 5-Fold `GroupKFold` Cross-Validation (Unseen Vehicles)

| Model | Stopping Distance MAE | Brake Pad Wear MAE |
| :--- | :---: | :---: |
| **XGBoost (Primary)** | **2.505 m** | **0.0194 µm** |
| **Random Forest (Benchmark)** | 2.954 m | 0.0236 µm |

### 2. High-Risk Holdout Evaluation (`n = 1,645` Critical Stops)
*Evaluated on unseen vehicles under severe conditions (`initial_speed_kmh > 90` OR `road_mu < 0.45`):*

| Model | Target | MAE | RMSE | $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost High-Risk** | Stopping Distance (`m`) | **4.779 m** | **8.951 m** | **0.9720** |
| **XGBoost High-Risk** | Pad Wear (`µm`) | **0.036 µm** | **0.063 µm** | **0.9770** |
| **Random Forest High-Risk** | Stopping Distance (`m`) | 5.719 m | 10.490 m | 0.9615 |
| **Random Forest High-Risk** | Pad Wear (`µm`) | 0.045 µm | 0.077 µm | 0.9650 |

### 3. Dynamic Safety Margin (95th-Percentile Quantile Regressor)
* **Holdout Coverage:** **98.0%** of actual stopping distances fall below the predicted conservative upper bound (`Safe Upper Bound`), dynamically widening the buffer on wet roads, steep descents, and hot rotors.

---

## System Architecture

### End-to-End Pipeline Flow

```text
[Physics Simulator] ──┐
[External Telemetry] ─┼─► [Schema & Outlier Alignment] ─► [13 Physics Features]
[OBD-II CSV Logs] ────┘                                           │
                                                                  ▼
                                               [5-Fold GroupKFold Training]
                                                ├─► XGBoost Dual Regressor
                                                ├─► Random Forest Benchmark
                                                └─► 95th-Pct Quantile Regressor
                                                                  │
                                                                  ▼
                                                 [Safety & RUL Engine (km)]
                                                                  │
                                                                  ▼
                                           [Streamlit Cockpit: Live & Batch CSV]



                                           brake-predictive-ai/
├── app.py                              # Two-tab Streamlit telemetry cockpit (Live Simulator & Batch CSV Analysis)
├── requirements.txt                    # Linux-compatible cloud deployment dependencies
├── pytest.ini                          # Automated test suite configuration
├── src/
│   ├── physics_sim.py                  # Time-stepped braking dynamics & thermal fade simulator
│   ├── prepare_external_datasets.py    # Cleans outliers and maps external CSVs to unified braking schema
│   ├── ingest_real_data.py             # Extracts braking events from raw OBD-II speed/altitude logs
│   ├── build_training_data.py          # Merges multi-source datasets and fills missing physics targets
│   ├── features.py                     # Leakage-free physics feature engineering (kinetic energy, thermal delta, grip)
│   ├── train_models.py                 # GroupKFold CV, high-risk holdout evaluation, and model serialization
│   ├── safety_metrics.py               # Pad/disc health (%), RUL (km), safety buffers, and tiered alerts
│   └── explain_shap.py                 # Feature attribution and model interpretability utilities
├── models/
│   ├── xgboost_dual.joblib             # Trained dual-target XGBoost regressor
│   ├── random_forest_dual.joblib       # Compressed dual-target Random Forest benchmark
│   ├── xgboost_dist_q95.joblib         # 95th-percentile quantile regressor for conservative stopping bounds
│   └── feature_cols.joblib             # Ordered 13-feature schema enforced at inference time
└── tests/
    └── test_pipeline.py                # Pytest suite verifying physics invariants, zero leakage, and alerts



    # 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data, train models, and run verification tests
python src/physics_sim.py
python src/build_training_data.py
python src/train_models.py
python -m pytest -v

# 4. Launch the interactive dashboard
streamlit run app.py