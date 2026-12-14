import numpy as np


def compute_conservative_distance(pred_distance_m: float, error_buffer_m: float = 6.3) -> float:
    """Return a conservative upper-bound stopping distance accounting for model error/noise."""
    return round(max(0.0, float(pred_distance_m) + float(error_buffer_m)), 2)


def estimate_pad_health_and_kms(
    pad_thickness_mm: float,
    predicted_wear_um: float,
    avg_km_per_stop: float = 0.8,
    new_pad_mm: float = 12.0,
    min_pad_mm: float = 2.0,
) -> dict:
    """Compute brake pad health percentage, remaining stops, and estimated km left."""
    usable_mm = max(0.0, float(pad_thickness_mm) - float(min_pad_mm))
    total_usable_mm = float(new_pad_mm) - float(min_pad_mm)
    health_pct = float(np.clip((usable_mm / total_usable_mm) * 100.0, 0.0, 100.0))

    wear_per_stop_um = max(float(predicted_wear_um), 0.05)
    remaining_stops = 0 if usable_mm <= 0.0 else int(np.floor((usable_mm * 1000.0) / wear_per_stop_um))
    kms_left = int(round(remaining_stops * float(avg_km_per_stop)))

    return {
        "health_pct": round(health_pct, 1),
        "remaining_stops": remaining_stops,
        "kms_left": kms_left,
    }


def estimate_disc_health_and_kms(
    disc_thickness_mm: float,
    predicted_pad_wear_um: float,
    initial_rotor_temp_c: float,
    avg_km_per_stop: float = 0.8,
    new_disc_mm: float = 26.0,
    min_disc_mm: float = 22.0,
) -> dict:
    """Compute brake disc (rotor) health percentage and estimated km left before replacement."""
    usable_mm = max(0.0, float(disc_thickness_mm) - float(min_disc_mm))
    total_usable_mm = float(new_disc_mm) - float(min_disc_mm)
    health_pct = float(np.clip((usable_mm / total_usable_mm) * 100.0, 0.0, 100.0))

    # Rotors wear roughly 4x slower than pads, but high heat accelerates disc wear/warping
    thermal_stress = 1.0 + max(0.0, (float(initial_rotor_temp_c) - 220.0) / 180.0)
    disc_wear_per_stop_um = max(float(predicted_pad_wear_um) * 0.25 * thermal_stress, 0.015)

    remaining_stops = 0 if usable_mm <= 0.0 else int(np.floor((usable_mm * 1000.0) / disc_wear_per_stop_um))
    kms_left = int(round(remaining_stops * float(avg_km_per_stop)))

    return {
        "health_pct": round(health_pct, 1),
        "remaining_stops": remaining_stops,
        "kms_left": kms_left,
    }


def compute_risk_profile(
    initial_speed_kmh: float,
    road_mu: float,
    road_grade_deg: float,
    initial_rotor_temp_c: float,
    pad_health_pct: float,
    disc_health_pct: float,
) -> dict:
    """Return 0-100 risk scores across 6 dimensions for the live radar chart."""
    speed_risk = float(np.clip((initial_speed_kmh - 20.0) / 125.0 * 100.0, 0.0, 100.0))
    grip_risk = float(np.clip((0.90 - road_mu) / 0.70 * 100.0, 0.0, 100.0))
    slope_risk = float(np.clip(max(0.0, -road_grade_deg) / 8.0 * 100.0, 0.0, 100.0))
    thermal_risk = float(np.clip((initial_rotor_temp_c - 30.0) / 350.0 * 100.0, 0.0, 100.0))
    pad_wear_risk = float(np.clip(100.0 - pad_health_pct, 0.0, 100.0))
    disc_wear_risk = float(np.clip(100.0 - disc_health_pct, 0.0, 100.0))

    return {
        "Speed Load": round(speed_risk, 1),
        "Low Grip Risk": round(grip_risk, 1),
        "Downhill Stress": round(slope_risk, 1),
        "Thermal Fade": round(thermal_risk, 1),
        "Pad Wear Risk": round(pad_wear_risk, 1),
        "Disc Wear Risk": round(disc_wear_risk, 1),
    }


def evaluate_safety_status(
    pred_distance_m: float,
    conservative_distance_m: float,
    pad_health_pct: float,
    disc_health_pct: float,
    pad_kms_left: int,
    disc_kms_left: int,
    initial_rotor_temp_c: float,
    road_mu: float,
    initial_speed_kmh: float,
) -> dict:
    """Return a tiered safety status ('NORMAL', 'CAUTION', 'CRITICAL') with reasons."""
    reasons = []

    if pad_health_pct <= 15.0 or pad_kms_left < 1000:
        reasons.append(f"Brake pad change due soon ({pad_health_pct:.0f}% health, ~{pad_kms_left:,} km left)")
    elif pad_health_pct <= 30.0:
        reasons.append(f"Brake pad wearing down ({pad_health_pct:.0f}% health, ~{pad_kms_left:,} km left)")

    if disc_health_pct <= 15.0 or disc_kms_left < 2000:
        reasons.append(f"Brake disc change due soon ({disc_health_pct:.0f}% health, ~{disc_kms_left:,} km left)")
    elif disc_health_pct <= 30.0:
        reasons.append(f"Brake disc thinning ({disc_health_pct:.0f}% health, ~{disc_kms_left:,} km left)")

    if initial_rotor_temp_c > 260.0:
        reasons.append(f"High rotor temperature ({initial_rotor_temp_c:.0f} °C)")
    if road_mu < 0.35 and initial_speed_kmh > 90.0:
        reasons.append(f"High speed ({initial_speed_kmh:.0f} km/h) on low-grip road (mu={road_mu:.2f})")

    if (
        conservative_distance_m > 140.0
        or pad_health_pct <= 10.0
        or disc_health_pct <= 10.0
        or initial_rotor_temp_c > 280.0
    ):
        level = "CRITICAL"
    elif reasons or pred_distance_m > 105.0:
        level = "CAUTION"
    else:
        level = "NORMAL"

    if not reasons:
        reasons.append("Braking distance, rotor temperature, pad health, and disc health are within normal bounds")

    return {"level": level, "reasons": reasons}