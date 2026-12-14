from pathlib import Path
import pandas as pd
from physics_sim import simulate_single_stop

REQUIRED_BASE_COLS = [
    "vehicle_id",
    "stop_index",
    "initial_speed_kmh",
    "vehicle_mass_kg",
    "road_grade_deg",
    "road_mu",
    "brake_pressure_bar",
    "initial_rotor_temp_c",
    "ambient_temp_c",
    "pad_thickness_mm",
    "cumulative_stops",
    "stopping_distance_m",
    "pad_wear_um",
]


def fill_missing_targets_with_physics(df: pd.DataFrame) -> pd.DataFrame:
    """If a real dataset lacks pad_wear_um or stopping_distance_m, fill it via physics_sim."""
    out = df.copy()
    needs_dist = "stopping_distance_m" not in out.columns
    needs_wear = "pad_wear_um" not in out.columns

    if not (needs_dist or needs_wear):
        return out

    sim_dists, sim_wears = [], []
    for _, row in out.iterrows():
        res = simulate_single_stop(
            initial_speed_kmh=float(row["initial_speed_kmh"]),
            vehicle_mass_kg=float(row["vehicle_mass_kg"]),
            road_grade_deg=float(row["road_grade_deg"]),
            road_mu=float(row["road_mu"]),
            brake_pressure_bar=float(row["brake_pressure_bar"]),
            initial_rotor_temp_c=float(row["initial_rotor_temp_c"]),
            ambient_temp_c=float(row["ambient_temp_c"]),
            pad_thickness_mm=float(row["pad_thickness_mm"]),
        )
        sim_dists.append(res["stopping_distance_m"])
        sim_wears.append(res["pad_wear_um"])

    if needs_dist:
        out["stopping_distance_m"] = sim_dists
    if needs_wear:
        out["pad_wear_um"] = sim_wears
    return out


def main():
    processed_dir = Path("data/processed")
    base_csv = processed_dir / "braking_dataset.csv"
    real_events_csv = processed_dir / "ingested_real_events.csv"

    frames = []

    if base_csv.exists():
        base_df = pd.read_csv(base_csv)
        base_df["data_source"] = "physics_sim"
        frames.append(base_df)
        print(f"Loaded physics dataset: {len(base_df)} rows")

    # Include any ingested real-telemetry event CSVs
    if real_events_csv.exists():
        real_df = pd.read_csv(real_events_csv)
        real_df = fill_missing_targets_with_physics(real_df)
        real_df["data_source"] = "real_telemetry"
        frames.append(real_df)
        print(f"Loaded ingested real telemetry: {len(real_df)} rows")

    # Auto-load any pre-formatted event CSVs placed in data/raw/events/
    extra_dir = Path("data/raw/events")
    if extra_dir.exists():
        for csv_file in sorted(extra_dir.glob("*.csv")):
            extra_df = pd.read_csv(csv_file)
            extra_df = fill_missing_targets_with_physics(extra_df)
            extra_df["data_source"] = csv_file.stem
            frames.append(extra_df)
            print(f"Loaded extra dataset {csv_file.name}: {len(extra_df)} rows")

    if not frames:
        raise FileNotFoundError("No datasets found. Run src/physics_sim.py first.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=REQUIRED_BASE_COLS).reset_index(drop=True)

    combined_path = processed_dir / "braking_dataset.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nSaved combined training dataset ({len(combined)} total rows) to {combined_path}")
    print(combined["data_source"].value_counts())


if __name__ == "__main__":
    main()