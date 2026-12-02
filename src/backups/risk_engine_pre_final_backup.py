def calculate_baseline_risk(people_count: int, frame_area: int, mean_speed_px: float) -> dict:
    """
    Transparent heuristic for prototype testing only.
    It is NOT a calibrated crowd-safety standard or a trained prediction model.
    """
    area = max(int(frame_area), 1)
    occupancy_proxy = min(people_count / max(area / 12000, 1), 1.0)

    # Conservative demo score: crowd count proxy plus low-motion congestion proxy.
    count_component = min(people_count / 30.0, 1.0) * 60.0
    congestion_component = (1.0 - min(mean_speed_px / 12.0, 1.0)) * min(people_count / 10.0, 1.0) * 40.0
    score = int(round(min(count_component + congestion_component, 100)))

    if score >= 70:
        level = "HIGH"
    elif score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "risk_score": score,
        "risk_level": level,
        "occupancy_proxy": round(occupancy_proxy, 3),
        "explanation": (
            f"{people_count} people detected; mean tracked movement "
            f"{mean_speed_px:.1f} px/frame. Heuristic score only."
        ),
    }
