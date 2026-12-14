from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

GRAVITY = 9.81

CORE_FEATURE_COLS = [
    "initial_speed_kmh",
    "vehicle_mass_kg",
    "road_grade_deg",
    "road_mu",
    "brake_pressure_bar",
    "initial_rotor_temp_c",
    "ambient_temp_c",
    "pad_thickness_mm",
    "cumulative_stops",
    "kinetic_energy_kj",
    "thermal_headroom_c",
    "brake_power_index",
    "rolling_3stop_wear_um",
]

FEATURE_COLS = CORE_FEATURE_COLS + ["ideal_stopping_dist_m"]

TARGET_COLS = [
    "stopping_distance_m",
    "pad_wear_um",
]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create physics-informed features and per-vehicle stop history without leakage."""
    out = df.copy()
    if "vehicle_id" in out.columns and "stop_index" in out.columns:
        out = out.sort_values(["vehicle_id", "stop_index"]).reset_index(drop=True)

    v_mps = out["initial_speed_kmh"] / 3.6
    grade_rad = np.radians(out["road_grade_deg"])
    effective_mu = np.maximum(0.15, out["road_mu"] + np.sin(grade_rad))

    out["kinetic_energy_kj"] = (0.5 * out["vehicle_mass_kg"] * (v_mps**2)) / 1000.0
    out["ideal_stopping_dist_m"] = (v_mps**2) / (2.0 * effective_mu * GRAVITY)
    out["thermal_headroom_c"] = out["initial_rotor_temp_c"] - out["ambient_temp_c"]
    out["brake_power_index"] = (
        out["initial_speed_kmh"]
        * out["brake_pressure_bar"]
        * (out["vehicle_mass_kg"] / 1000.0)
    )

    if "pad_wear_um" in out.columns and "vehicle_id" in out.columns:
        # Shift by 1 so current stop's target wear never leaks into current stop's features
        lagged_wear = out.groupby("vehicle_id")["pad_wear_um"].shift(1)
        out["rolling_3stop_wear_um"] = (
            lagged_wear.groupby(out["vehicle_id"])
            .rolling(window=3, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .fillna(out["pad_wear_um"].median())
        )
    else:
        out["rolling_3stop_wear_um"] = 0.43

    return out


def prepare_splits(
    input_csv: str = "data/processed/braking_dataset.csv",
    test_size: float = 0.2,
    seed: int = 42,
    use_ideal_dist: bool = False,
):
    """Load dataset, add physics features, and split by vehicle_id."""
    df = pd.read_csv(input_csv)
    df_feat = add_physics_features(df)
    active_cols = FEATURE_COLS if use_ideal_dist else CORE_FEATURE_COLS

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df_feat, groups=df_feat["vehicle_id"]))

    train_df = df_feat.iloc[train_idx].reset_index(drop=True)
    test_df = df_feat.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[active_cols]
    y_train = train_df[TARGET_COLS]
    X_test = test_df[active_cols]
    y_test = test_df[TARGET_COLS]

    return X_train, X_test, y_train, y_test, train_df, test_df, active_cols