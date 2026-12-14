from pathlib import Path
import numpy as np
import pandas as pd

GRAVITY = 9.81  # m/s^2


def simulate_single_stop(
    initial_speed_kmh: float,
    vehicle_mass_kg: float,
    road_grade_deg: float,
    road_mu: float,
    brake_pressure_bar: float,
    initial_rotor_temp_c: float,
    ambient_temp_c: float,
    pad_thickness_mm: float,
    dt: float = 0.05,
) -> dict:
    """Simulate one braking event from initial_speed_kmh down to 0 km/h."""
    v = max(0.0, initial_speed_kmh / 3.6)  # convert km/h to m/s
    grade_rad = np.radians(road_grade_deg)

    rotor_thermal_mass = 6500.0
    front_brake_share = 0.70
    base_cooling_rate = 0.08
    fade_start_c = 300.0

    pressure_effort = np.clip((brake_pressure_bar - 15.0) / 75.0, 0.25, 1.0)
    pad_condition_factor = 1.0 + max(0.0, (3.0 - pad_thickness_mm) * 0.12)

    T_rotor = initial_rotor_temp_c
    peak_temp_c = T_rotor
    stopping_distance_m = 0.0
    total_wear_mm = 0.0
    max_steps = 4000

    for _ in range(max_steps):
        if v <= 0.05:
            break

        if T_rotor > fade_start_c:
            excess_heat = min(350.0, T_rotor - fade_start_c)
            fade_retention = max(0.70, 1.0 - 0.0009 * excess_heat)
        else:
            fade_retention = 1.0

        effective_grip = road_mu * (0.55 + 0.45 * pressure_effort) * fade_retention

        decel = (
            effective_grip * GRAVITY * np.cos(grade_rad)
            + GRAVITY * np.sin(grade_rad)
            + 0.012 * GRAVITY
        )
        decel = max(1.0, decel)

        v_next = max(0.0, v - decel * dt)
        ds = 0.5 * (v + v_next) * dt
        stopping_distance_m += ds

        ke_lost = 0.5 * vehicle_mass_kg * (v**2 - v_next**2)
        airflow_boost = 1.0 + (v / 35.0)
        heat_in = front_brake_share * ke_lost * 0.55
        heat_out = (
            base_cooling_rate
            * airflow_boost
            * max(0.0, T_rotor - ambient_temp_c)
            * dt
            * rotor_thermal_mass
            * 0.12
        )

        dT = (heat_in - heat_out) / rotor_thermal_mass
        T_rotor = float(np.clip(T_rotor + dT, ambient_temp_c, 650.0))
        peak_temp_c = max(peak_temp_c, T_rotor)

        thermal_wear_mult = 1.0 + max(0.0, (T_rotor - 260.0) / 180.0) ** 1.4
        wear_step_mm = (
            1.2e-5 * pressure_effort * pad_condition_factor * thermal_wear_mult * ds
        )
        total_wear_mm += wear_step_mm

        v = v_next

    return {
        "stopping_distance_m": round(float(stopping_distance_m), 2),
        "pad_wear_um": round(float(total_wear_mm * 1000.0), 3),
        "peak_rotor_temp_c": round(float(peak_temp_c), 1),
        "final_rotor_temp_c": round(float(T_rotor), 1),
    }


def generate_dataset(
    num_vehicles: int = 100,
    stops_per_vehicle: int = 100,
    seed: int = 42,
    add_sensor_noise: bool = True,
) -> pd.DataFrame:
    """Generate simulated braking events with optional sensor noise and stress cycles."""
    rng = np.random.default_rng(seed)
    rows = []

    surface_profiles = [
        (0.80, 0.04),  # dry road
        (0.55, 0.04),  # wet road
        (0.35, 0.03),  # low-grip / slippery surface
    ]

    for veh_id in range(1, num_vehicles + 1):
        base_mass = float(rng.uniform(1250.0, 2050.0))
        ambient_temp_c = float(rng.uniform(20.0, 36.0))
        pad_thickness_mm = float(rng.uniform(4.5, 12.0))
        rotor_temp_c = ambient_temp_c + float(rng.uniform(0.0, 25.0))
        cumulative_stops = int(rng.integers(100, 15000))
        stress_mode = bool(rng.random() < 0.30)  # 30% of vehicles experience heavier/hotter runs

        for stop_idx in range(1, stops_per_vehicle + 1):
            vehicle_mass_kg = float(
                np.clip(base_mass + rng.normal(0.0, 40.0), 1150.0, 2200.0)
            )
            speed_low = 55.0 if stress_mode else 30.0
            speed_high = 135.0 if stress_mode else 120.0
            true_speed_kmh = float(rng.uniform(speed_low, speed_high))

            grade_mean = -2.0 if stress_mode else 0.0
            true_grade_deg = float(np.clip(rng.normal(grade_mean, 2.8), -7.0, 6.0))

            base_mu, mu_jitter = surface_profiles[
                int(rng.integers(0, len(surface_profiles)))
            ]
            true_mu = float(np.clip(rng.normal(base_mu, mu_jitter), 0.22, 0.90))
            true_pressure_bar = float(rng.uniform(30.0, 95.0))

            # Physics runs on underlying true state
            result = simulate_single_stop(
                initial_speed_kmh=true_speed_kmh,
                vehicle_mass_kg=vehicle_mass_kg,
                road_grade_deg=true_grade_deg,
                road_mu=true_mu,
                brake_pressure_bar=true_pressure_bar,
                initial_rotor_temp_c=rotor_temp_c,
                ambient_temp_c=ambient_temp_c,
                pad_thickness_mm=pad_thickness_mm,
            )

            # Recorded/sensor inputs include realistic measurement noise when enabled
            if add_sensor_noise:
                obs_speed_kmh = float(
                    np.clip(true_speed_kmh + rng.normal(0.0, 1.5), 15.0, 150.0)
                )
                obs_grade_deg = float(
                    np.clip(true_grade_deg + rng.normal(0.0, 0.3), -8.0, 8.0)
                )
                obs_mu = float(np.clip(true_mu + rng.normal(0.0, 0.025), 0.18, 0.95))
                obs_pressure_bar = float(
                    np.clip(true_pressure_bar + rng.normal(0.0, 1.5), 15.0, 105.0)
                )
                obs_rotor_temp_c = float(
                    np.clip(rotor_temp_c + rng.normal(0.0, 3.0), 10.0, 650.0)
                )
            else:
                obs_speed_kmh = true_speed_kmh
                obs_grade_deg = true_grade_deg
                obs_mu = true_mu
                obs_pressure_bar = true_pressure_bar
                obs_rotor_temp_c = rotor_temp_c

            rows.append(
                {
                    "vehicle_id": f"VEH_{veh_id:03d}",
                    "stop_index": stop_idx,
                    "initial_speed_kmh": round(obs_speed_kmh, 1),
                    "vehicle_mass_kg": round(vehicle_mass_kg, 1),
                    "road_grade_deg": round(obs_grade_deg, 2),
                    "road_mu": round(obs_mu, 3),
                    "brake_pressure_bar": round(obs_pressure_bar, 1),
                    "initial_rotor_temp_c": round(obs_rotor_temp_c, 1),
                    "ambient_temp_c": round(ambient_temp_c, 1),
                    "pad_thickness_mm": round(pad_thickness_mm, 3),
                    "cumulative_stops": cumulative_stops,
                    "stopping_distance_m": result["stopping_distance_m"],
                    "pad_wear_um": result["pad_wear_um"],
                    "peak_rotor_temp_c": result["peak_rotor_temp_c"],
                }
            )

            pad_thickness_mm = max(
                1.5, pad_thickness_mm - (result["pad_wear_um"] / 1000.0)
            )
            cool_drop = (
                float(rng.uniform(10.0, 45.0))
                if stress_mode
                else float(rng.uniform(25.0, 90.0))
            )
            rotor_temp_c = max(
                ambient_temp_c, result["final_rotor_temp_c"] - cool_drop
            )
            cumulative_stops += 1

    return pd.DataFrame(rows)


if __name__ == "__main__":
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "braking_dataset.csv"

    df = generate_dataset(
        num_vehicles=100, stops_per_vehicle=100, seed=42, add_sensor_noise=True
    )
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} noisy/stress-scenario rows to {output_path}")
    print(
        df[
            [
                "initial_speed_kmh",
                "road_mu",
                "initial_rotor_temp_c",
                "stopping_distance_m",
                "pad_wear_um",
                "peak_rotor_temp_c",
            ]
        ]
        .describe()
        .T[["mean", "min", "50%", "max"]]
        .round(2)
    )