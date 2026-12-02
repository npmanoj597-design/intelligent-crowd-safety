"""Utilities for normalized rectangular CCTV monitoring zones."""


def build_pixel_zones(zone_specs, frame_width, frame_height):
    """Convert zone percentages (0..100) to pixel rectangles, clipping to frame."""
    zones = []
    for spec in zone_specs:
        x1p = max(0.0, min(100.0, float(spec.get("x1", 0))))
        y1p = max(0.0, min(100.0, float(spec.get("y1", 0))))
        x2p = max(0.0, min(100.0, float(spec.get("x2", 100))))
        y2p = max(0.0, min(100.0, float(spec.get("y2", 100))))
        left, right = sorted((round(x1p * frame_width / 100), round(x2p * frame_width / 100)))
        top, bottom = sorted((round(y1p * frame_height / 100), round(y2p * frame_height / 100)))
        if right - left < 2 or bottom - top < 2:
            continue
        zones.append({
            "name": str(spec.get("name", f"Zone {len(zones) + 1}")),
            "x1": left, "y1": top, "x2": right, "y2": bottom,
            "capacity": max(1, int(spec.get("capacity", 15))),
        })
    return zones


def point_in_zone(point, zone):
    x, y = point
    return zone["x1"] <= x <= zone["x2"] and zone["y1"] <= y <= zone["y2"]


def count_people_by_zone(foot_points, zones):
    """Count a tracked person's foot point in the first matching zone only."""
    counts = {zone["name"]: 0 for zone in zones}
    for point in foot_points.values():
        for zone in zones:
            if point_in_zone(point, zone):
                counts[zone["name"]] += 1
                break
    return counts
