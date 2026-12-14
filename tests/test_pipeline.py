from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import CORE_FEATURE_COLS, add_physics_features, prepare_splits
from src.physics_sim import simulate_single_stop
from src.safety_metrics import (
    estimate_disc_health_and_kms,
    estimate_pad_health_and_kms,
    evaluate_safety_status,
)


def test_physics_speed_and_grip_invariants():
    """Higher speed, lower road_mu, or downhill grade must increase stopping distance."""
    base = simulate_single_stop(80.0, 1600.0, 0.0, 0.80, 65.0, 60.0, 28.0, 8.0)
    faster = simulate_single_stop(110.0, 1600.0, 0.0, 0.80, 65.0, 60.0, 28.0, 8.0)
    slippery = simulate_single_stop(80.0, 1600.0, 0.0, 0.35, 65.0, 60.0, 28.0, 8.0)
    downhill = simulate_single_stop(80.0, 1600.0, -5.0, 0.80, 65.0, 60.0, 28.0, 8.0)

    assert base["stopping_distance_m"] > 0.0
    assert base["pad_wear_um"] > 0.0
    assert faster["stopping_distance_m"] > base["stopping_distance_m"]
    assert slippery["stopping_distance_m"] > base["stopping_distance_m"]
    assert downhill["stopping_distance_m"] > base["stopping_distance_m"]


def test_group_split_has_no_vehicle_leakage():
    """Train and test splits must not share any vehicle_id."""
    csv_path = Path("data/processed/braking_dataset.csv")
    if not csv_path.exists():
        pytest.skip("braking_dataset.csv not generated yet")

    _, _, _, _, train_df, test_df, _ = prepare_splits(str(csv_path), use_ideal_dist=False)
    overlap = set(train_df["vehicle_id"]).intersection(set(test_df["vehicle_id"]))
    assert len(overlap) == 0


def test_saved_models_predict_non_negative():
    """Saved XGBoost models must load cleanly and return finite non-negative predictions."""
    dist_path = Path("models/xgb_stopping_dist.joblib")
    wear_path = Path("models/xgb_pad_wear.joblib")
    if not (dist_path.exists() and wear_path.exists()):
        pytest.skip("Trained models not found in models/")

    xgb_dist = joblib.load(dist_path)
    xgb_wear = joblib.load(wear_path)

    sample = pd.DataFrame(
        [
            {
                "vehicle_id": "TEST_001",
                "stop_index": 1,
                "initial_speed_kmh": 85.0,
                "vehicle_mass_kg": 1650.0,
                "road_grade_deg": -1.0,
                "road_mu": 0.70,
                "brake_pressure_bar": 65.0,
                "initial_rotor_temp_c": 75.0,
                "ambient_temp_c": 28.0,
                "pad_thickness_mm": 7.5,
                "cumulative_stops": 4000,
                "pad_wear_um": 0.45,
            }
        ]
    )
    X = add_physics_features(sample)[CORE_FEATURE_COLS]
    d_pred = float(xgb_dist.predict(X)[0])
    w_pred = float(xgb_wear.predict(X)[0])

    assert np.isfinite(d_pred) and d_pred > 0.0
    assert np.isfinite(w_pred) and w_pred >= 0.0


def test_safety_metrics_triggers_critical_at_wear_limit():
    """A pad at 2.0 mm must return 0% health, 0 km left, and CRITICAL status."""
    pad_info = estimate_pad_health_and_kms(pad_thickness_mm=2.0, predicted_wear_um=0.5)
    disc_info = estimate_disc_health_and_kms(
        disc_thickness_mm=24.0, predicted_pad_wear_um=0.5, initial_rotor_temp_c=80.0
    )
    status = evaluate_safety_status(
        pred_distance_m=55.0,
        conservative_distance_m=62.0,
        pad_health_pct=pad_info["health_pct"],
        disc_health_pct=disc_info["health_pct"],
        pad_kms_left=pad_info["kms_left"],
        disc_kms_left=disc_info["kms_left"],
        initial_rotor_temp_c=80.0,
        road_mu=0.75,
        initial_speed_kmh=80.0,
    )
    assert pad_info["health_pct"] == 0.0
    assert pad_info["kms_left"] == 0
    assert status["level"] == "CRITICAL"