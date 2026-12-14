from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import CORE_FEATURE_COLS, add_physics_features
from src.safety_metrics import (
    compute_conservative_distance,
    compute_risk_profile,
    estimate_disc_health_and_kms,
    estimate_pad_health_and_kms,
    evaluate_safety_status,
)

st.set_page_config(page_title="Brake Predictive AI & Telemetry Cockpit", layout="wide")

st.title("Automotive Brake Predictive AI & Health Cockpit")
st.caption("Real-time stopping distance, component health, replacement mileage, and batch telemetry scoring")

models_dir = Path("models")
rf_path = models_dir / "random_forest_dual.joblib"
xgb_dist_path = models_dir / "xgb_stopping_dist.joblib"
xgb_wear_path = models_dir / "xgb_pad_wear.joblib"
feat_cols_path = models_dir / "feature_cols.joblib"

if not (rf_path.exists() and xgb_dist_path.exists() and xgb_wear_path.exists()):
    st.error("Trained models not found in models/. Run `python src/train_models.py` first.")
    st.stop()

rf_model = joblib.load(rf_path)
xgb_dist = joblib.load(xgb_dist_path)
xgb_wear = joblib.load(xgb_wear_path)
q95_path = models_dir / "xgb_stopping_dist_q95.joblib"
xgb_dist_q95 = joblib.load(q95_path) if q95_path.exists() else None
feature_cols = joblib.load(feat_cols_path) if feat_cols_path.exists() else CORE_FEATURE_COLS

# --- Driving Scenario Presets ---
PRESETS = {
    "Custom": {
        "speed": 90.0,
        "mass": 1680.0,
        "grade": -1.5,
        "mu": 0.60,
        "pressure": 65.0,
        "rotor_temp": 85.0,
        "ambient_temp": 28.0,
        "pad_mm": 7.2,
        "disc_mm": 24.8,
        "km_per_stop": 0.8,
        "cum_stops": 7500,
    },
    "Dry Highway Cruise": {
        "speed": 115.0,
        "mass": 1650.0,
        "grade": 0.0,
        "mu": 0.82,
        "pressure": 60.0,
        "rotor_temp": 55.0,
        "ambient_temp": 28.0,
        "pad_mm": 9.5,
        "disc_mm": 25.4,
        "km_per_stop": 1.8,
        "cum_stops": 3200,
    },
    "Wet City Stop-and-Go": {
        "speed": 55.0,
        "mass": 1750.0,
        "grade": -0.5,
        "mu": 0.48,
        "pressure": 55.0,
        "rotor_temp": 120.0,
        "ambient_temp": 24.0,
        "pad_mm": 5.8,
        "disc_mm": 24.2,
        "km_per_stop": 0.4,
        "cum_stops": 12500,
    },
    "Steep Downhill Fade": {
        "speed": 110.0,
        "mass": 2050.0,
        "grade": -6.0,
        "mu": 0.55,
        "pressure": 85.0,
        "rotor_temp": 295.0,
        "ambient_temp": 32.0,
        "pad_mm": 4.2,
        "disc_mm": 23.4,
        "km_per_stop": 0.6,
        "cum_stops": 16000,
    },
    "Worn Pad + Slippery Road": {
        "speed": 100.0,
        "mass": 1800.0,
        "grade": -2.5,
        "mu": 0.30,
        "pressure": 75.0,
        "rotor_temp": 190.0,
        "ambient_temp": 22.0,
        "pad_mm": 2.4,
        "disc_mm": 22.4,
        "km_per_stop": 0.7,
        "cum_stops": 24000,
    },
}

st.sidebar.header("Scenario Preset")
selected_preset = st.sidebar.selectbox("Load Driving Scenario", list(PRESETS.keys()))
p = PRESETS[selected_preset]

# --- Sidebar Inputs ---
st.sidebar.header("Driving & Road Telemetry")
initial_speed_kmh = st.sidebar.slider("Initial Speed (km/h)", 20.0, 145.0, p["speed"], step=1.0)
vehicle_mass_kg = st.sidebar.slider("Vehicle Mass (kg)", 1100.0, 2300.0, p["mass"], step=10.0)
road_grade_deg = st.sidebar.slider("Road Grade (deg, - = downhill)", -8.0, 8.0, p["grade"], step=0.25)
road_mu = st.sidebar.slider("Road Friction (road_mu)", 0.20, 0.90, p["mu"], step=0.01)
brake_pressure_bar = st.sidebar.slider("Brake Pressure (bar)", 20.0, 100.0, p["pressure"], step=1.0)
initial_rotor_temp_c = st.sidebar.slider("Initial Rotor Temp (°C)", 15.0, 450.0, p["rotor_temp"], step=5.0)
ambient_temp_c = st.sidebar.slider("Ambient Temp (°C)", 10.0, 45.0, p["ambient_temp"], step=1.0)

st.sidebar.header("Brake Component State")
pad_thickness_mm = st.sidebar.slider("Brake Pad Thickness (mm)", 2.0, 12.0, p["pad_mm"], step=0.1)
disc_thickness_mm = st.sidebar.slider("Brake Disc Thickness (mm)", 22.0, 26.0, p["disc_mm"], step=0.1)
avg_km_per_stop = st.sidebar.slider("Avg. km Driven per Stop", 0.3, 2.5, p["km_per_stop"], step=0.1)
cumulative_stops = st.sidebar.number_input(
    "Cumulative Stops", min_value=0, max_value=50000, value=p["cum_stops"], step=100
)


def make_health_gauge(title: str, value: float, kms_left: int) -> go.Figure:
    """Create a speedometer-style Plotly radial health gauge."""
    bar_color = "#2ecc71" if value > 50 else ("#f39c12" if value > 20 else "#e74c3c")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": f"{title}<br><span style='font-size:13px;color:gray'>~{kms_left:,} km left</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 20], "color": "rgba(231, 76, 60, 0.18)"},
                    {"range": [20, 50], "color": "rgba(243, 156, 18, 0.18)"},
                    {"range": [50, 100], "color": "rgba(46, 204, 113, 0.15)"},
                ],
                "threshold": {"line": {"color": "#e74c3c", "width": 3}, "thickness": 0.75, "value": 20},
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=55, b=10))
    return fig


tab1, tab2 = st.tabs(["Live Telemetry Cockpit", "Batch CSV Scoring"])

# ==========================================
# TAB 1: LIVE TELEMETRY COCKPIT
# ==========================================
with tab1:
    input_df = pd.DataFrame(
        [
            {
                "vehicle_id": "DEMO_001",
                "stop_index": 1,
                "initial_speed_kmh": initial_speed_kmh,
                "vehicle_mass_kg": vehicle_mass_kg,
                "road_grade_deg": road_grade_deg,
                "road_mu": road_mu,
                "brake_pressure_bar": brake_pressure_bar,
                "initial_rotor_temp_c": initial_rotor_temp_c,
                "ambient_temp_c": ambient_temp_c,
                "pad_thickness_mm": pad_thickness_mm,
                "cumulative_stops": cumulative_stops,
                "pad_wear_um": 0.50,
            }
        ]
    )

    feat_df = add_physics_features(input_df)[feature_cols]
    rf_dist = max(0.0, float(rf_model.predict(feat_df)[0][0]))
    xgb_d_pred = max(0.0, float(xgb_dist.predict(feat_df)[0]))
    xgb_w_pred = max(0.0, float(xgb_wear.predict(feat_df)[0]))

    if xgb_dist_q95 is not None:
        q95_pred = float(xgb_dist_q95.predict(feat_df)[0])
        conservative_dist = round(max(xgb_d_pred + 1.5, q95_pred), 2)
        buffer_label = f"+{conservative_dist - xgb_d_pred:.1f} m (95% dynamic)"
    else:
        conservative_dist = compute_conservative_distance(xgb_d_pred, error_buffer_m=6.3)
        buffer_label = "+6.3 m fixed buffer"
    pad_info = estimate_pad_health_and_kms(pad_thickness_mm, xgb_w_pred, avg_km_per_stop=avg_km_per_stop)
    disc_info = estimate_disc_health_and_kms(
        disc_thickness_mm, xgb_w_pred, initial_rotor_temp_c, avg_km_per_stop=avg_km_per_stop
    )
    risk_profile = compute_risk_profile(
        initial_speed_kmh=initial_speed_kmh,
        road_mu=road_mu,
        road_grade_deg=road_grade_deg,
        initial_rotor_temp_c=initial_rotor_temp_c,
        pad_health_pct=pad_info["health_pct"],
        disc_health_pct=disc_info["health_pct"],
    )
    safety = evaluate_safety_status(
        pred_distance_m=xgb_d_pred,
        conservative_distance_m=conservative_dist,
        pad_health_pct=pad_info["health_pct"],
        disc_health_pct=disc_info["health_pct"],
        pad_kms_left=pad_info["kms_left"],
        disc_kms_left=disc_info["kms_left"],
        initial_rotor_temp_c=initial_rotor_temp_c,
        road_mu=road_mu,
        initial_speed_kmh=initial_speed_kmh,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stopping Distance (XGB)", f"{xgb_d_pred:.1f} m", delta=f"RF: {rf_dist:.1f} m")
    c2.metric("Safe Upper Bound", f"{conservative_dist:.1f} m", delta=buffer_label)
    c3.metric("Kms Left (Brake Pad)", f"{pad_info['kms_left']:,} km", delta=f"{pad_info['health_pct']:.0f}% health")
    c4.metric("Kms Left (Brake Disc)", f"{disc_info['kms_left']:,} km", delta=f"{disc_info['health_pct']:.0f}% health")

    if safety["level"] == "CRITICAL":
        st.error(f"CRITICAL ALERT: {' | '.join(safety['reasons'])}")
    elif safety["level"] == "CAUTION":
        st.warning(f"CAUTION: {' | '.join(safety['reasons'])}")
    else:
        st.success(f"NORMAL: {' | '.join(safety['reasons'])}")

    st.divider()

    left_col, right_col = st.columns([1.15, 1.0])
    with left_col:
        st.subheader("Component Health Gauges")
        g1, g2 = st.columns(2)
        g1.plotly_chart(
            make_health_gauge("Brake Pad Health", pad_info["health_pct"], pad_info["kms_left"]),
            use_container_width=True,
        )
        g2.plotly_chart(
            make_health_gauge("Brake Disc Health", disc_info["health_pct"], disc_info["kms_left"]),
            use_container_width=True,
        )

    with right_col:
        st.subheader("Live Braking Risk Radar")
        categories = list(risk_profile.keys())
        values = list(risk_profile.values())
        radar_fig = go.Figure()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                fillcolor="rgba(231, 76, 60, 0.25)",
                line=dict(color="#e74c3c", width=2.5),
                name="Current Risk",
            )
        )
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=310,
            margin=dict(l=40, r=40, t=30, b=30),
        )
        st.plotly_chart(radar_fig, use_container_width=True)
        st.divider()
    st.subheader("Predictive Pad Wear Trajectory (Next 25,000 km)")

    kms_axis = np.linspace(0, 25000, 60)
    stops_axis = kms_axis / max(avg_km_per_stop, 0.1)
    base_wear_mm_per_stop = max(xgb_w_pred, 0.05) / 1000.0

    traj_current = np.clip(pad_thickness_mm - stops_axis * base_wear_mm_per_stop, 0.0, 12.0)
    traj_gentle = np.clip(pad_thickness_mm - stops_axis * (base_wear_mm_per_stop * 0.65), 0.0, 12.0)
    traj_aggr = np.clip(pad_thickness_mm - stops_axis * (base_wear_mm_per_stop * 1.45), 0.0, 12.0)

    traj_fig = go.Figure()
    traj_fig.add_trace(
        go.Scatter(x=kms_axis, y=traj_gentle, mode="lines", name="Gentle Highway (0.65x)", line=dict(color="#2ecc71", dash="dot"))
    )
    traj_fig.add_trace(
        go.Scatter(x=kms_axis, y=traj_current, mode="lines", name="Current Driving Style", line=dict(color="#3498db", width=3))
    )
    traj_fig.add_trace(
        go.Scatter(x=kms_axis, y=traj_aggr, mode="lines", name="Aggressive / Downhill (1.45x)", line=dict(color="#e67e22", dash="dash"))
    )
    traj_fig.add_hline(
        y=2.0,
        line_color="#e74c3c",
        line_width=2,
        annotation_text="Min Safe Pad Limit (2.0 mm)",
        annotation_position="top right",
    )
    traj_fig.update_layout(
        xaxis_title="Projected Distance Driven (km)",
        yaxis_title="Brake Pad Thickness (mm)",
        yaxis=dict(range=[0, max(12.5, pad_thickness_mm + 1.0)]),
        height=340,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(traj_fig, use_container_width=True)

# ==========================================
# TAB 2: CSV ANALYSIS & TELEMETRY SUMMARY
# ==========================================
with tab2:
    st.subheader("Upload Braking Telemetry CSV for Full Analysis")
    st.caption(
        "Upload a CSV (such as `data/processed/braking_dataset.csv`) to analyze the data and "
        "generate the same stopping distance, health gauges, replacement mileage, and risk radar as Tab 1."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    required_raw_cols = [
        "initial_speed_kmh",
        "vehicle_mass_kg",
        "road_grade_deg",
        "road_mu",
        "brake_pressure_bar",
        "initial_rotor_temp_c",
        "ambient_temp_c",
        "pad_thickness_mm",
        "cumulative_stops",
    ]

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing_cols = [col for col in required_raw_cols if col not in raw_df.columns]

        if missing_cols:
            st.error(f"Missing required columns in uploaded CSV: {missing_cols}")
        else:
            # Optional vehicle filter if vehicle_id exists
            analysis_df = raw_df.copy()
            if "vehicle_id" in raw_df.columns:
                vehicle_options = ["All Vehicles (Dataset Summary)"] + sorted(
                    raw_df["vehicle_id"].astype(str).unique().tolist()
                )
                selected_veh = st.selectbox("Select Scope to Analyze", vehicle_options)
                if selected_veh != "All Vehicles (Dataset Summary)":
                    analysis_df = raw_df[raw_df["vehicle_id"].astype(str) == selected_veh].copy()

            scored_df = add_physics_features(analysis_df)
            X_batch = scored_df[feature_cols]

            pred_dist_xgb = np.clip(xgb_dist.predict(X_batch), 0.0, None)
            pred_wear_xgb = np.clip(xgb_wear.predict(X_batch), 0.0, None)
            pred_dist_rf = np.clip(rf_model.predict(X_batch)[:, 0], 0.0, None)

            scored_df["pred_stopping_dist_m"] = np.round(pred_dist_xgb, 2)
            scored_df["conservative_dist_m"] = np.round(pred_dist_xgb + 6.3, 2)
            scored_df["pred_pad_wear_um"] = np.round(pred_wear_xgb, 3)

            # Aggregate key telemetry parameters from the uploaded data
            mean_xgb_dist = float(np.mean(pred_dist_xgb))
            mean_rf_dist = float(np.mean(pred_dist_rf))
            mean_xgb_wear = float(np.mean(pred_wear_xgb))
            mean_conservative_dist = compute_conservative_distance(mean_xgb_dist, error_buffer_m=6.3)

            mean_speed = float(analysis_df["initial_speed_kmh"].mean())
            mean_mu = float(analysis_df["road_mu"].mean())
            mean_grade = float(analysis_df["road_grade_deg"].mean())
            mean_rotor_temp = float(analysis_df["initial_rotor_temp_c"].mean())

            # Use latest (minimum) pad/disc thickness for a single vehicle, or mean for the full fleet
            is_single_vehicle = (
                "vehicle_id" in raw_df.columns
                and analysis_df["vehicle_id"].nunique() == 1
            )
            rep_pad_mm = (
                float(analysis_df["pad_thickness_mm"].min())
                if is_single_vehicle
                else float(analysis_df["pad_thickness_mm"].mean())
            )
            if "disc_thickness_mm" in analysis_df.columns:
                rep_disc_mm = (
                    float(analysis_df["disc_thickness_mm"].min())
                    if is_single_vehicle
                    else float(analysis_df["disc_thickness_mm"].mean())
                )
            else:
                rep_disc_mm = disc_thickness_mm

            batch_pad_info = estimate_pad_health_and_kms(
                rep_pad_mm, mean_xgb_wear, avg_km_per_stop=avg_km_per_stop
            )
            batch_disc_info = estimate_disc_health_and_kms(
                rep_disc_mm, mean_xgb_wear, mean_rotor_temp, avg_km_per_stop=avg_km_per_stop
            )
            batch_risk_profile = compute_risk_profile(
                initial_speed_kmh=mean_speed,
                road_mu=mean_mu,
                road_grade_deg=mean_grade,
                initial_rotor_temp_c=mean_rotor_temp,
                pad_health_pct=batch_pad_info["health_pct"],
                disc_health_pct=batch_disc_info["health_pct"],
            )

            # --- Top KPI Row (Matches Tab 1) ---
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Avg Stopping Distance (XGB)", f"{mean_xgb_dist:.1f} m", delta=f"RF: {mean_rf_dist:.1f} m")
            b2.metric("Safe Upper Bound", f"{mean_conservative_dist:.1f} m", delta="+6.3 m buffer")
            b3.metric(
                "Kms Left (Brake Pad)",
                f"{batch_pad_info['kms_left']:,} km",
                delta=f"{batch_pad_info['health_pct']:.0f}% health",
            )
            b4.metric(
                "Kms Left (Brake Disc)",
                f"{batch_disc_info['kms_left']:,} km",
                delta=f"{batch_disc_info['health_pct']:.0f}% health",
            )

            st.divider()

            # --- Component Health Gauges & Risk Radar (Matches Tab 1) ---
            b_left, b_right = st.columns([1.15, 1.0])
            with b_left:
                st.subheader("Component Health Gauges")
                bg1, bg2 = st.columns(2)
                bg1.plotly_chart(
                    make_health_gauge("Brake Pad Health", batch_pad_info["health_pct"], batch_pad_info["kms_left"]),
                    use_container_width=True,
                )
                bg2.plotly_chart(
                    make_health_gauge("Brake Disc Health", batch_disc_info["health_pct"], batch_disc_info["kms_left"]),
                    use_container_width=True,
                )

            with b_right:
                st.subheader("Uploaded Data Braking Risk Radar")
                b_cats = list(batch_risk_profile.keys())
                b_vals = list(batch_risk_profile.values())
                b_radar = go.Figure()
                b_radar.add_trace(
                    go.Scatterpolar(
                        r=b_vals + [b_vals[0]],
                        theta=b_cats + [b_cats[0]],
                        fill="toself",
                        fillcolor="rgba(52, 152, 219, 0.25)",
                        line=dict(color="#2980b9", width=2.5),
                        name="Dataset Risk Profile",
                    )
                )
                b_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False,
                    height=310,
                    margin=dict(l=40, r=40, t=30, b=30),
                )
                st.plotly_chart(b_radar, use_container_width=True)

            # --- Analyzed Parameter Summary & Download ---
            st.subheader("Analyzed Telemetry Summary")
            summary_table = pd.DataFrame(
                [
                    {
                        "Stops Analyzed": len(analysis_df),
                        "Avg Speed (km/h)": round(mean_speed, 1),
                        "Avg Mass (kg)": round(float(analysis_df["vehicle_mass_kg"].mean()), 1),
                        "Avg Road Grade (deg)": round(mean_grade, 2),
                        "Avg Road Friction (mu)": round(mean_mu, 3),
                        "Avg Rotor Temp (°C)": round(mean_rotor_temp, 1),
                        "Pad Thickness (mm)": round(rep_pad_mm, 2),
                        "Avg Pad Wear / Stop (µm)": round(mean_xgb_wear, 3),
                    }
                ]
            )
            st.dataframe(summary_table, use_container_width=True, hide_index=True)

            csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Full Scored CSV",
                data=csv_bytes,
                file_name="analyzed_braking_telemetry.csv",
                mime="text/csv",
            )