"""
Configurable multi-factor zone risk indicator with Explainable AI transparency.

IMPORTANT: This is a rule-based decision support heuristic, not a certified safety standard.
"""

from typing import Dict, Any


def calculate_zone_risk(
    people_count: int,
    capacity: int,
    congestion_alert: bool = False,
    opposite_flow_alert: bool = False,
    gathering_alert: bool = False,
    dispersal_alert: bool = False,
    abnormal_count: int = 0,
) -> Dict[str, Any]:
    """
    Return a multi-factor capacity-relative and event-aware zone safety score.
    """
    capacity = max(int(capacity), 1)
    ratio = people_count / capacity
    base_occupancy_score = min(ratio * 70.0, 70.0)

    penalty = 0.0
    factors = []

    if congestion_alert:
        penalty += 15.0
        factors.append("Sustained pedestrian congestion detected")
    if opposite_flow_alert:
        penalty += 12.0
        factors.append("Cross-flow / opposite-direction conflict")
    if gathering_alert:
        penalty += 12.0
        factors.append("Sudden crowd gathering surge")
    if dispersal_alert:
        penalty += 8.0
        factors.append("Sudden rapid crowd dispersal")
    if abnormal_count > 0:
        added = min(abnormal_count * 4.0, 12.0)
        penalty += added
        factors.append(f"{abnormal_count} abnormal movement indicator(s)")

    score = int(round(min(base_occupancy_score + penalty, 100.0)))

    if score >= 85:
        level = "CRITICAL"
        action = "Dispatch immediate marshal intervention; redirect incoming flow."
    elif score >= 70:
        level = "HIGH"
        action = "High safety concern; monitor closely and prepare crowd dispersion."
    elif score >= 40:
        level = "MEDIUM"
        action = "Moderate occupancy; maintain automated surveillance."
    else:
        level = "LOW"
        action = "Nominal conditions; standard monitoring."

    reason_text = (
        f"{people_count}/{capacity} people ({round(ratio * 100, 1)}% occupancy)"
    )
    if factors:
        reason_text += f"; Contributing events: {', '.join(factors)}."
    else:
        reason_text += "; No active event alerts."

    return {
        "risk_score": score,
        "risk_level": level,
        "occupancy_percent": round(ratio * 100, 1),
        "explanation": reason_text,
        "suggested_action": action,
        "factors": factors,
    }

