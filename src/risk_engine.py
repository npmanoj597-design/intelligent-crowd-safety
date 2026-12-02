"""
Predictive and Explainable Crowd Safety Risk Engine.

IMPORTANT NOTICE FOR ACADEMIC EVALUATION:
This module implements a transparent, rule-based heuristic risk engine.
It is NOT a trained machine learning model or certified life-safety standard.
Scores represent rule-based indicators to assist human operators in CCTV surveillance.
"""

from typing import Dict, List, Optional, Any


def calculate_baseline_risk(people_count: int, frame_area: int, mean_speed_px: float) -> dict:
    """
    Backwards-compatible transparent baseline heuristic.
    Evaluates crowd count proxy and low-motion congestion proxy.
    """
    area = max(int(frame_area), 1)
    occupancy_proxy = min(people_count / max(area / 12000, 1), 1.0)

    count_component = min(people_count / 30.0, 1.0) * 60.0
    congestion_component = (1.0 - min(mean_speed_px / 12.0, 1.0)) * min(people_count / 10.0, 1.0) * 40.0
    score = int(round(min(count_component + congestion_component, 100)))

    if score >= 85:
        level = "CRITICAL"
    elif score >= 70:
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
            f"{mean_speed_px:.1f} px/s. Rule-based heuristic score."
        ),
    }


def calculate_composite_risk(
    people_count: int,
    frame_area: int,
    mean_speed_px: float,
    active_alerts: Optional[List[Dict[str, Any]]] = None,
    zone_occupancies: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Comprehensive Explainable AI (XAI) multi-factor risk estimation.
    
    Combines:
      1. Global density & occupancy (0-35 points)
      2. Congestion & slow movement (0-20 points)
      3. Counter-flow / directional conflicts (0-15 points)
      4. Sudden crowd gathering / dispersal dynamics (0-15 points)
      5. Abnormal individual movement (loitering, erratic paths, falls/running) (0-15 points)
      
    Returns:
      - Normalized risk score (0-100)
      - Categorical risk level (LOW, MEDIUM, HIGH, CRITICAL)
      - Transparent factor attribution breakdown (XAI)
      - Plain-English reasons
      - Recommended human operator action
    """
    active_alerts = active_alerts or []
    zone_occupancies = zone_occupancies or {}

    # 1. Density & Occupancy Component (Max 35 points)
    max_zone_occ = max(zone_occupancies.values()) if zone_occupancies else (people_count / 30.0)
    density_ratio = min(max_zone_occ, 1.5)
    density_score = min(density_ratio * 30.0, 35.0)

    # 2. Congestion Component (Max 20 points)
    congestion_alerts = sum(1 for a in active_alerts if a.get("type") == "congestion")
    if congestion_alerts > 0:
        congestion_score = 15.0 + min(congestion_alerts * 2.5, 5.0)
    elif mean_speed_px < 15.0 and people_count >= 5:
        congestion_score = (1.0 - (mean_speed_px / 15.0)) * 12.0
    else:
        congestion_score = 0.0

    # 3. Flow Conflict Component (Max 15 points)
    opposite_flow_alerts = sum(1 for a in active_alerts if a.get("type") == "opposite_flow")
    if opposite_flow_alerts > 0:
        flow_score = min(10.0 + (opposite_flow_alerts * 2.5), 15.0)
    else:
        flow_score = 0.0

    # 4. Sudden Crowd Gathering / Dispersal Component (Max 15 points)
    gathering_alerts = sum(1 for a in active_alerts if a.get("type") == "sudden_gathering")
    dispersal_alerts = sum(1 for a in active_alerts if a.get("type") == "sudden_dispersal")
    surge_score = min(gathering_alerts * 10.0 + dispersal_alerts * 8.0, 15.0)

    # 5. Abnormal Movement / Individual Anomaly Component (Max 15 points)
    anomaly_types = {
        "loitering": 4.0,
        "sudden_movement_change": 4.0,
        "unusual_trajectory": 3.0,
        "possible_running": 4.0,
        "possible_fall": 7.0,
    }
    anomaly_score = 0.0
    for alert in active_alerts:
        a_type = alert.get("type", "")
        if a_type in anomaly_types:
            anomaly_score += anomaly_types[a_type]
    anomaly_score = min(anomaly_score, 15.0)

    # Composite Total Score (0 - 100)
    total_score = int(round(min(density_score + congestion_score + flow_score + surge_score + anomaly_score, 100.0)))

    # Risk Tier Categorization
    if total_score >= 85:
        risk_level = "CRITICAL"
        action = (
            "CRITICAL ALERT: High probability of dangerous bottleneck or crowd distress. "
            "Immediately dispatch security/safety personnel, halt further ingress, and open auxiliary exit routes."
        )
    elif total_score >= 70:
        risk_level = "HIGH"
        action = (
            "HIGH SAFETY ALERT: Severe congestion, opposing crowd flow, or rapid surge detected. "
            "Station marshals at choke-points and actively regulate pedestrian flow."
        )
    elif total_score >= 40:
        risk_level = "MEDIUM"
        action = (
            "MODERATE ADVISORY: Noticeable crowd accumulation or localized movement anomalies observed. "
            "Maintain active camera monitoring on passage bottlenecks."
        )
    else:
        risk_level = "LOW"
        action = "NORMAL: Crowd movement is within nominal safety bounds. Continue standard automated monitoring."

    # Explainable AI (XAI) transparent factor attribution
    reasons = []
    if density_score >= 18.0:
        reasons.append(f"Elevated crowd concentration ({people_count} tracked individuals, peak zone occupancy {max_zone_occ*100:.0f}%).")
    if congestion_score >= 8.0:
        reasons.append("Sustained slow or stagnant movement indicating pedestrian bottlenecking.")
    if flow_score >= 8.0:
        reasons.append("Simultaneous opposing horizontal flow creating counter-current turbulence.")
    if gathering_alerts > 0:
        reasons.append("Sudden rapid influx/gathering of individuals detected within rolling 5-second window.")
    if dispersal_alerts > 0:
        reasons.append("Sudden rapid dispersal detected, potentially indicating localized disturbance or panic.")
    if anomaly_score >= 5.0:
        reasons.append("Localized individual anomalies observed (e.g. loitering, abrupt velocity change, or erratic trajectory).")
    
    if not reasons:
        reasons.append("All measured crowd metrics are currently within nominal safe baseline ranges.")

    factor_attribution = {
        "density_points": round(density_score, 1),
        "congestion_points": round(congestion_score, 1),
        "flow_conflict_points": round(flow_score, 1),
        "surge_points": round(surge_score, 1),
        "anomaly_points": round(anomaly_score, 1),
    }

    return {
        "risk_score": total_score,
        "risk_level": risk_level,
        "factor_attribution": factor_attribution,
        "reasons": reasons,
        "suggested_action": action,
        "people_count": people_count,
        "mean_speed_px_per_sec": round(mean_speed_px, 2),
    }
