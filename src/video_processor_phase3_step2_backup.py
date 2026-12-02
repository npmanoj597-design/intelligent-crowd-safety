
from pathlib import Path
import subprocess
import math
import cv2
from ultralytics import YOLO

from src.risk_engine import calculate_baseline_risk
from src.zone_manager import build_pixel_zones, count_people_by_zone
from src.zone_risk import calculate_zone_risk


# Phase 3 Step 2: congestion demonstration settings
CONGESTION_DURATION_SEC = 5.0
OCCUPANCY_THRESHOLD = 0.80
SLOW_SPEED_THRESHOLD_PX_SEC = 25.0


def _make_browser_friendly_mp4(source_path, output_path):
    """Convert the annotated video to browser-friendly H.264 MP4."""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg, "-y", "-i", str(source_path), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path),
        ]

        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if (
            completed.returncode != 0
            or not Path(output_path).exists()
            or Path(output_path).stat().st_size == 0
        ):
            detail = (
                completed.stderr[-1200:]
                if completed.stderr
                else "Unknown FFmpeg error"
            )
            raise RuntimeError(f"H.264 conversion failed: {detail}")

        return "H.264 browser-compatible MP4"

    except ImportError:
        import shutil
        shutil.copy2(source_path, output_path)
        return (
            "OpenCV MP4 (H.264 conversion unavailable; "
            "browser playback may vary)"
        )


def classify_direction(dx, dy, speed, stationary_threshold=12.0):
    """Classify movement using image-coordinate displacement."""
    if speed < stationary_threshold:
        return "STATIONARY"

    horizontal = ""
    vertical = ""

    if abs(dx) > abs(dy) * 0.5:
        horizontal = "RIGHT" if dx > 0 else "LEFT"

    if abs(dy) > abs(dx) * 0.5:
        vertical = "DOWN" if dy > 0 else "UP"

    if horizontal and vertical:
        return f"{vertical}-{horizontal}"

    if horizontal:
        return horizontal

    if vertical:
        return vertical

    return "STATIONARY"


def process_video(
    input_path,
    output_path,
    model_name="yolo11n.pt",
    confidence=0.25,
    process_every=1,
    max_frames=0,
    zone_specs=None,
    progress_callback=None,
    status_callback=None
):
    model = YOLO(model_name)

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("The uploaded video has invalid frame dimensions.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    intermediate = output.with_name(
        output.stem + "_intermediate.avi"
    )

    writer = cv2.VideoWriter(
        str(intermediate),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create intermediate annotated video.")

    zones = build_pixel_zones(
        zone_specs or [],
        width,
        height
    )

    # Previous position and timestamp for each tracked person.
    previous_track_state = {}

    # Time when each zone first met the congestion condition.
    congestion_start_times = {
        zone["name"]: None for zone in zones
    }

    rows = []
    peak_count = 0
    peak_risk = 0

    peak_zone_counts = {
        zone["name"]: 0 for zone in zones
    }

    frame_index = 0
    analyzed = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frame_index += 1

            if max_frames and analyzed >= max_frames:
                break

            # Write skipped frames without running detection.
            if (frame_index - 1) % max(process_every, 1) != 0:
                for zone in zones:
                    cv2.rectangle(
                        frame,
                        (zone["x1"], zone["y1"]),
                        (zone["x2"], zone["y2"]),
                        (255, 180, 0),
                        2
                    )

                writer.write(frame)
                continue

            result = model.track(
                frame,
                persist=True,
                classes=[0],
                conf=confidence,
                tracker="bytetrack.yaml",
                verbose=False
            )[0]

            timestamp = (frame_index - 1) / fps

            centres = {}
            foot_points = {}
            movement_details = []
            speeds = []
            person_speeds = {}

            if result.boxes is not None and result.boxes.xyxy is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id

                track_ids = (
                    ids.int().cpu().tolist()
                    if ids is not None
                    else list(range(len(boxes)))
                )

                for box, track_id in zip(boxes, track_ids):
                    track_id = int(track_id)

                    x1, y1, x2, y2 = map(int, box)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    foot_y = y2

                    centre = (cx, cy)

                    centres[track_id] = centre
                    foot_points[track_id] = (cx, foot_y)

                    direction = "INITIALIZING"
                    speed = 0.0
                    dx = 0.0
                    dy = 0.0

                    # Calculate speed only when a previous observation exists.
                    if track_id in previous_track_state:
                        old_x, old_y, old_timestamp = (
                            previous_track_state[track_id]
                        )

                        elapsed = timestamp - old_timestamp

                        if elapsed > 0:
                            dx = cx - old_x
                            dy = cy - old_y

                            distance = math.sqrt(dx ** 2 + dy ** 2)
                            speed = distance / elapsed

                            direction = classify_direction(
                                dx,
                                dy,
                                speed
                            )

                            speeds.append(speed)

                            # Only measured speeds are used for congestion.
                            person_speeds[track_id] = speed

                            # Draw movement arrow.
                            if direction != "STATIONARY":
                                magnitude = math.sqrt(
                                    dx ** 2 + dy ** 2
                                )

                                if magnitude > 0:
                                    arrow_length = 40

                                    end_x = int(
                                        cx + (dx / magnitude) * arrow_length
                                    )
                                    end_y = int(
                                        cy + (dy / magnitude) * arrow_length
                                    )

                                    cv2.arrowedLine(
                                        frame,
                                        (cx, cy),
                                        (end_x, end_y),
                                        (0, 0, 255),
                                        3,
                                        tipLength=0.35
                                    )

                    # Save current position for the next observation.
                    previous_track_state[track_id] = (
                        cx,
                        cy,
                        timestamp
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (40, 210, 90),
                        2
                    )

                    cv2.circle(
                        frame,
                        (cx, foot_y),
                        4,
                        (0, 255, 255),
                        -1
                    )

                    label = f"ID {track_id}: {direction}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 24, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1
                    )

                    speed_label = f"{speed:.1f} px/s"

                    cv2.putText(
                        frame,
                        speed_label,
                        (x1, max(y1 - 7, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1
                    )

                    movement_details.append(
                        f"ID={track_id};Direction={direction};"
                        f"Speed={speed:.2f}px/s"
                    )

            count = len(centres)

            mean_speed = (
                sum(speeds) / len(speeds)
                if speeds else 0.0
            )

            risk = calculate_baseline_risk(
                count,
                width * height,
                mean_speed
            )

            # Count people in each zone.
            zone_counts = count_people_by_zone(
                foot_points,
                zones
            )

            # Collect measured speeds separately for each zone.
            zone_speeds = {
                zone["name"]: [] for zone in zones
            }

            for track_id, point in foot_points.items():
                px, py = point

                for zone in zones:
                    if (
                        zone["x1"] <= px <= zone["x2"]
                        and zone["y1"] <= py <= zone["y2"]
                    ):
                        if track_id in person_speeds:
                            zone_speeds[zone["name"]].append(
                                person_speeds[track_id]
                            )

                        break

            # Evaluate sustained congestion in every zone.
            congestion_details = {}

            for zone in zones:
                name = zone["name"]
                count_in_zone = zone_counts[name]
                capacity = max(zone["capacity"], 1)

                occupancy = count_in_zone / capacity
                measured_speeds = zone_speeds[name]

                average_zone_speed = (
                    sum(measured_speeds) / len(measured_speeds)
                    if measured_speeds
                    else None
                )

                congestion_condition = (
                    occupancy >= OCCUPANCY_THRESHOLD
                    and average_zone_speed is not None
                    and average_zone_speed <= SLOW_SPEED_THRESHOLD_PX_SEC
                )

                if congestion_condition:
                    if congestion_start_times[name] is None:
                        congestion_start_times[name] = timestamp

                    congestion_duration = (
                        timestamp - congestion_start_times[name]
                    )
                else:
                    congestion_start_times[name] = None
                    congestion_duration = 0.0

                congestion_alert = (
                    congestion_condition
                    and congestion_duration >= CONGESTION_DURATION_SEC
                )

                congestion_details[name] = {
                    "occupancy_percent": round(occupancy * 100, 1),
                    "average_speed": (
                        round(average_zone_speed, 2)
                        if average_zone_speed is not None
                        else None
                    ),
                    "duration_sec": round(congestion_duration, 2),
                    "alert": congestion_alert
                }

            # Draw zones and congestion information.
            for zone in zones:
                zone_name = zone["name"]
                zone_count = zone_counts[zone_name]

                zone_risk = calculate_zone_risk(
                    zone_count,
                    zone["capacity"]
                )

                peak_zone_counts[zone_name] = max(
                    peak_zone_counts[zone_name],
                    zone_count
                )

                congestion = congestion_details[zone_name]

                if congestion["alert"]:
                    color = (0, 0, 255)
                elif zone_risk["risk_level"] == "HIGH":
                    color = (0, 0, 255)
                elif zone_risk["risk_level"] == "MEDIUM":
                    color = (0, 190, 255)
                else:
                    color = (0, 200, 0)

                cv2.rectangle(
                    frame,
                    (zone["x1"], zone["y1"]),
                    (zone["x2"], zone["y2"]),
                    color,
                    2
                )

                label = (
                    f"{zone_name}: {zone_count}/"
                    f"{zone['capacity']} ({zone_risk['risk_level']})"
                )

                cv2.putText(
                    frame,
                    label,
                    (zone["x1"] + 6, max(zone["y1"] + 22, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2
                )

                if congestion["alert"]:
                    congestion_label = (
                        f"CONGESTION ALERT: "
                        f"{congestion['duration_sec']:.1f}s"
                    )
                elif congestion["duration_sec"] > 0:
                    congestion_label = (
                        f"Slow + crowded: "
                        f"{congestion['duration_sec']:.1f}s"
                    )
                else:
                    congestion_label = ""

                if congestion_label:
                    cv2.putText(
                        frame,
                        congestion_label,
                        (zone["x1"] + 6, min(zone["y1"] + 44, height - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        2
                    )

            peak_count = max(peak_count, count)
            peak_risk = max(peak_risk, risk["risk_score"])

            # Overall information panel.
            cv2.rectangle(
                frame,
                (8, 8),
                (430, 110),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                f"People: {count}",
                (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Mean movement: {mean_speed:.1f} px/s",
                (18, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Baseline risk: {risk['risk_score']}/100 "
                f"({risk['risk_level']})",
                (18, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 220, 255),
                1
            )

            writer.write(frame)

            # Save frame-level results for the CSV.
            row = {
                "timestamp_sec": round(timestamp, 2),
                "people_count": count,
                "mean_speed_px_per_sec": round(mean_speed, 2),
                "risk_score": risk["risk_score"],
                "risk_level": risk["risk_level"],
                "explanation": risk["explanation"],
                "person_movement": " | ".join(movement_details)
            }

            for zone in zones:
                name = zone["name"]

                zone_risk = calculate_zone_risk(
                    zone_counts[name],
                    zone["capacity"]
                )

                congestion = congestion_details[name]

                row[f"{name}_people"] = zone_counts[name]
                row[f"{name}_risk_score"] = zone_risk["risk_score"]
                row[f"{name}_risk_level"] = zone_risk["risk_level"]

                row[f"{name}_occupancy_percent"] = (
                    congestion["occupancy_percent"]
                )
                row[f"{name}_average_speed_px_sec"] = (
                    congestion["average_speed"]
                )
                row[f"{name}_congestion_duration_sec"] = (
                    congestion["duration_sec"]
                )
                row[f"{name}_congestion_alert"] = (
                    congestion["alert"]
                )

            rows.append(row)

            analyzed += 1

            if progress_callback:
                progress_callback(
                    frame_index,
                    min(total, max_frames) if max_frames else total
                )

            if status_callback and analyzed % 10 == 0:
                status_callback(
                    f"Processed {analyzed} analyzed frames..."
                )

    finally:
        cap.release()
        writer.release()

    if not intermediate.exists() or intermediate.stat().st_size == 0:
        raise RuntimeError("The analysis did not produce a video file.")

    playback_format = _make_browser_friendly_mp4(
        intermediate,
        output
    )

    intermediate.unlink(missing_ok=True)

    return {
        "frames_analyzed": analyzed,
        "peak_count": peak_count,
        "peak_risk": peak_risk,
        "rows": rows,
        "zones": [
            {
                "name": zone["name"],
                "capacity": zone["capacity"],
                "peak_people": peak_zone_counts[zone["name"]],
                "peak_risk": calculate_zone_risk(
                    peak_zone_counts[zone["name"]],
                    zone["capacity"]
                )["risk_score"],
                "peak_level": calculate_zone_risk(
                    peak_zone_counts[zone["name"]],
                    zone["capacity"]
                )["risk_level"]
            }
            for zone in zones
        ],
        "playback_format": playback_format
    }
