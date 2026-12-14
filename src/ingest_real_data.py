from pathlib import Path
import numpy as np
import pandas as pd


def extract_braking_events(
    telemetry_df: pd.DataFrame,
    vehicle_id: str = "REAL_VEH_01",
    vehicle_mass_kg: float = 1650.0,
    default_road_mu: float = 0.75,
    ambient_temp_c: float = 28.0,
    initial_pad_mm: float = 8.0,
    decel_threshold_mps2: float = -1.0,
    min_event_duration_s: float = 1.0,
) -> pd.DataFrame:
    """Detect braking events from time-series telemetry and format them for Tab 2."""
    df = telemetry_df.sort_values("timestamp_s").reset_index(drop=True).copy()
    df["dt"] = df["timestamp_s"].diff().fillna(0.1).clip(lower=0.01)
    df["speed_mps"] = df["speed_kmh"] / 3.6

    if "accel_mps2" not in df.columns:
        df["accel_mps2"] = df["speed_mps"].diff().fillna(0.0) / df["dt"]

    is_braking = (df["accel_mps2"] <= decel_threshold_mps2) & (df["speed_kmh"] > 5.0)
    event_group = (is_braking != is_braking.shift(1, fill_value=False)).cumsum()

    events = []
    stop_idx = 1
    rotor_temp = ambient_temp_c + 15.0

    for _, grp in df[is_braking].groupby(event_group[is_braking]):
        duration_s = float(grp["timestamp_s"].iloc[-1] - grp["timestamp_s"].iloc[0])
        if duration_s < min_event_duration_s:
            continue

        init_speed_kmh = float(grp["speed_kmh"].iloc[0])
        dist_m = float((grp["speed_mps"] * grp["dt"]).sum())
        if dist_m < 2.0:
            continue

        if "altitude_m" in grp.columns:
            dh = float(grp["altitude_m"].iloc[-1] - grp["altitude_m"].iloc[0])
            grade_deg = float(np.degrees(np.arcsin(np.clip(dh / max(dist_m, 1.0), -0.3, 0.3))))
        else:
            grade_deg = 0.0

        mean_decel = abs(float(grp["accel_mps2"].mean()))
        est_pressure_bar = float(np.clip(mean_decel * 12.5, 25.0, 95.0))

        events.append(
            {
                "vehicle_id": vehicle_id,
                "stop_index": stop_idx,
                "initial_speed_kmh": round(init_speed_kmh, 1),
                "vehicle_mass_kg": vehicle_mass_kg,
                "road_grade_deg": round(grade_deg, 2),
                "road_mu": default_road_mu,
                "brake_pressure_bar": round(est_pressure_bar, 1),
                "initial_rotor_temp_c": round(rotor_temp, 1),
                "ambient_temp_c": ambient_temp_c,
                "pad_thickness_mm": round(initial_pad_mm, 3),
                "cumulative_stops": 5000 + stop_idx,
            }
        )

        # Estimate slight heating & cooling between events
        rotor_temp = float(np.clip(rotor_temp + (init_speed_kmh * 0.35) - 18.0, ambient_temp_c, 350.0))
        stop_idx += 1

    return pd.DataFrame(events)


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    sample_raw_path = raw_dir / "sample_obd_telemetry.csv"

    # Generate a quick sample OBD-II time-series log if none exists
    if not sample_raw_path.exists():
        t = np.arange(0, 60, 0.2)
        speed = np.full_like(t, 80.0, dtype=float)
        # Simulate two braking events
        speed[(t >= 10) & (t <= 15)] = np.linspace(80.0, 10.0, len(t[(t >= 10) & (t <= 15)]))
        speed[(t > 15) & (t < 35)] = np.linspace(10.0, 95.0, len(t[(t > 15) & (t < 35)]))
        speed[(t >= 35) & (t <= 41)] = np.linspace(95.0, 15.0, len(t[(t >= 35) & (t <= 41)]))
        speed[t > 41] = 15.0
        alt = 900.0 - 0.05 * t  # slight downhill

        pd.DataFrame({"timestamp_s": t, "speed_kmh": speed, "altitude_m": alt}).to_csv(
            sample_raw_path, index=False
        )
        print(f"Created sample raw telemetry log at {sample_raw_path}")

    raw_df = pd.read_csv(sample_raw_path)
    events_df = extract_braking_events(raw_df)

    out_path = Path("data/processed/ingested_real_events.csv")
    events_df.to_csv(out_path, index=False)
    print(f"Extracted {len(events_df)} braking events -> saved to {out_path}")
    print(events_df.head())