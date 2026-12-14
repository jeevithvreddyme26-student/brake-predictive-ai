from pathlib import Path
import numpy as np
import pandas as pd


def map_synthetic_telemetry(path: Path, seed: int = 42) -> pd.DataFrame:
    """Map synthetic_telemetry_data.csv (50 vehicles) to project schema."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(path)
    df = df[df["vehicle_speed_kph"] >= 15.0].copy()
    df = df.sort_values(["vehicle_id", "timestamp"]).reset_index(drop=True)

    ambient = df["ambient_temp_c"].clip(5.0, 45.0)
    rotor_temp = np.maximum(ambient + 5.0, df["brake_temp_c"].clip(15.0, 400.0))
    brake_pressure = (25.0 + 0.70 * df["brake_pedal_pos_percent"].clip(0.0, 100.0)).clip(25.0, 95.0)

    out = pd.DataFrame(
        {
            "vehicle_id": "EXT_SYN_" + df["vehicle_id"].astype(str),
            "stop_index": df.groupby("vehicle_id").cumcount() + 1,
            "initial_speed_kmh": df["vehicle_speed_kph"].clip(15.0, 145.0).round(1),
            "vehicle_mass_kg": rng.uniform(1350.0, 2050.0, size=len(df)).round(1),
            "road_grade_deg": rng.normal(0.0, 2.2, size=len(df)).clip(-6.0, 6.0).round(2),
            "road_mu": rng.choice([0.80, 0.55, 0.35], size=len(df), p=[0.6, 0.25, 0.15]),
            "brake_pressure_bar": brake_pressure.round(1),
            "initial_rotor_temp_c": rotor_temp.round(1),
            "ambient_temp_c": ambient.round(1),
            "pad_thickness_mm": df["brake_pad_wear_mm"].clip(2.0, 12.0).round(3),
            "cumulative_stops": (df["odometer_reading"].clip(100, 150000) * 0.4).astype(int),
        }
    )
    return out


def map_ev_predictive_maint(path: Path, sample_n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Sample and map EV_Predictive_Maintenance_Dataset_15min.csv to project schema."""
    rng = np.random.default_rng(seed)
    cols = [
        "Driving_Speed",
        "Brake_Pad_Wear",
        "Brake_Pressure",
        "Ambient_Temperature",
        "Load_Weight",
        "Route_Roughness",
    ]
    df = pd.read_csv(path, usecols=cols)
    df = df.sample(n=min(sample_n, len(df)), random_state=seed).reset_index(drop=True)

    # Convert normalized Brake_Pad_Wear (0.1..1.0) into remaining pad thickness (mm)
    pad_mm = (12.0 - 9.5 * df["Brake_Pad_Wear"].clip(0.0, 1.0)).clip(2.0, 12.0)
    # Higher route roughness reduces effective road grip slightly
    road_mu = (0.85 - 0.45 * df["Route_Roughness"].clip(0.0, 1.0)).clip(0.28, 0.88)
    # Add ~1000 kg base curb weight to Load_Weight for realistic total vehicle mass
    mass_kg = (1000.0 + df["Load_Weight"] * 0.55).clip(1200.0, 2200.0)
    ambient = df["Ambient_Temperature"].clip(5.0, 42.0)
    rotor_temp = (ambient + 15.0 + 0.6 * df["Driving_Speed"] + 0.4 * df["Brake_Pressure"]).clip(20.0, 320.0)

    # Assign 50 synthetic vehicle groups so GroupKFold can split cleanly
    veh_ids = [f"EXT_EV_{i % 50:03d}" for i in range(len(df))]
    out = pd.DataFrame(
        {
            "vehicle_id": veh_ids,
            "stop_index": 0,
            "initial_speed_kmh": df["Driving_Speed"].clip(20.0, 140.0).round(1),
            "vehicle_mass_kg": mass_kg.round(1),
            "road_grade_deg": rng.normal(0.0, 2.0, size=len(df)).clip(-6.0, 6.0).round(2),
            "road_mu": road_mu.round(3),
            "brake_pressure_bar": df["Brake_Pressure"].clip(25.0, 95.0).round(1),
            "initial_rotor_temp_c": rotor_temp.round(1),
            "ambient_temp_c": ambient.round(1),
            "pad_thickness_mm": pad_mm.round(3),
            "cumulative_stops": rng.integers(500, 20000, size=len(df)),
        }
    )
    out["stop_index"] = out.groupby("vehicle_id").cumcount() + 1
    return out


def map_driver_behavior(path: Path, sample_n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Sample and map Driver_Behavior.csv (Safe/Aggressive/Distracted) to project schema."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(path)
    # Keep rows with actual braking pressure and speed
    df = df[(df["speed_kmph"] >= 20.0) & (df["brake_pressure"] >= 15.0)].copy()
    df = df.sample(n=min(sample_n, len(df)), random_state=seed).reset_index(drop=True)

    ambient = rng.uniform(18.0, 36.0, size=len(df))
    # Aggressive drivers run hotter rotors on average
    heat_offset = np.where(df["behavior_label"] == "Aggressive", 85.0, 35.0)
    rotor_temp = (ambient + heat_offset + rng.normal(0.0, 15.0, size=len(df))).clip(25.0, 340.0)

    out = pd.DataFrame(
        {
            "vehicle_id": "EXT_DRV_" + df["behavior_label"].astype(str) + "_" + (df.index % 10).astype(str),
            "stop_index": 0,
            "initial_speed_kmh": df["speed_kmph"].clip(20.0, 140.0).round(1),
            "vehicle_mass_kg": rng.uniform(1300.0, 2000.0, size=len(df)).round(1),
            "road_grade_deg": rng.normal(0.0, 2.0, size=len(df)).clip(-6.0, 6.0).round(2),
            "road_mu": rng.choice([0.80, 0.55, 0.38], size=len(df), p=[0.65, 0.25, 0.10]),
            "brake_pressure_bar": df["brake_pressure"].clip(25.0, 95.0).round(1),
            "initial_rotor_temp_c": rotor_temp.round(1),
            "ambient_temp_c": ambient.round(1),
            "pad_thickness_mm": rng.uniform(3.0, 11.5, size=len(df)).round(3),
            "cumulative_stops": rng.integers(500, 18000, size=len(df)),
        }
    )
    out["stop_index"] = out.groupby("vehicle_id").cumcount() + 1
    return out


def main():
    raw_dir = Path("data/raw")
    events_dir = raw_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("synthetic_telemetry_data.csv", map_synthetic_telemetry, "ext_synthetic_telemetry.csv"),
        ("EV_Predictive_Maintenance_Dataset_15min.csv", map_ev_predictive_maint, "ext_ev_maint.csv"),
        ("Driver_Behavior.csv", map_driver_behavior, "ext_driver_behavior.csv"),
    ]

    for src_name, fn, dst_name in jobs:
        src_path = raw_dir / src_name
        if src_path.exists():
            mapped = fn(src_path)
            dst_path = events_dir / dst_name
            mapped.to_csv(dst_path, index=False)
            print(f"Mapped {src_name} -> {dst_path} ({len(mapped):,} rows)")
        else:
            print(f"Skipped {src_name} (not found in data/raw/)")


if __name__ == "__main__":
    main()