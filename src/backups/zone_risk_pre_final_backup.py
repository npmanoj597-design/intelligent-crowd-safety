"""Simple, configurable occupancy-based zone risk indicator for demonstration."""


def calculate_zone_risk(people_count: int, capacity: int) -> dict:
    """Return a capacity-relative score; not a certified safety assessment."""
    capacity = max(int(capacity), 1)
    ratio = people_count / capacity
    score = min(100, int(round(ratio * 100)))
    if score >= 80:
        level = "HIGH"
    elif score >= 50:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "risk_score": score,
        "risk_level": level,
        "occupancy_percent": round(ratio * 100, 1),
        "explanation": f"{people_count} detected against configured demo capacity {capacity}.",
    }
