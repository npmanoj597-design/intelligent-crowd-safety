from pathlib import Path
import math
import subprocess
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from src.risk_engine import calculate_baseline_risk, calculate_composite_risk
from src.zone_manager import build_pixel_zones, count_people_by_zone
from src.zone_risk import calculate_zone_risk


# ---------------------------------------------------------------------
# Project settings. These are prototype thresholds and must be calibrated
# for the camera, scene, frame rate and annotated validation data.
# ---------------------------------------------------------------------
CONGESTION_DURATION_SEC = 5.0
OCCUPANCY_THRESHOLD = 0.80
SLOW_SPEED_THRESHOLD_PX_SEC = 25.0

OPPOSITE_FLOW_MIN_PEOPLE = 2
OPPOSITE_FLOW_RATIO = 0.30

# Image-coordinate speed only. It is not metres/second.
MOVING_PERSON_THRESHOLD_PX_SEC = 12.0
RUNNING_THRESHOLD_PX_SEC = 180.0
POSSIBLE_FALL_ASPECT_RATIO = 0.95
POSSIBLE_FALL_MIN_DOWNWARD_PX_SEC = 45.0

HEATMAP_BLUR_SIZE = 31
HEATMAP_ALPHA = 0.35
CAMERA_MOTION_MIN_MATCHES = 8
TRAJECTORY_LENGTH = 30

# Sudden crowd-change detector (prototype settings; calibrate per camera).
CROWD_CHANGE_WINDOW_SEC = 5.0
CROWD_CHANGE_MIN_PEOPLE = 3
CROWD_CHANGE_MIN_RATIO = 0.40
# Reduce one-frame detector fluctuations before comparing crowd counts.
CROWD_COUNT_SMOOTHING_SAMPLES = 5
# A count change must persist this long before an alert is emitted.
CROWD_CHANGE_SUSTAIN_SEC = 0.8
# Minimum time between separate alerts for the same zone and event type.
CROWD_ALERT_COOLDOWN_SEC = 5.0

# ---------------------------------------------------------------------
# Feature B2 settings: Abnormal movement detection (heuristic review flags)
# ---------------------------------------------------------------------
SUDDEN_ACCEL_THRESHOLD_PX_SEC2 = 140.0   # Rate of velocity change px/s^2
SUDDEN_VELOCITY_CHANGE_PX_SEC = 50.0     # Minimum speed jump to flag
SUDDEN_DIRECTION_REVERSAL_DEG = 135.0    # Sharp heading reversal
LOITERING_DURATION_SEC = 8.0             # Track persistence in seconds
LOITERING_RADIUS_PX = 45.0               # Maximum spatial spread radius
UNUSUAL_TRAJECTORY_TORTUOSITY = 2.6      # Path length / Displacement ratio
TRAJECTORY_MIN_POINTS = 12               # Minimum history points to assess trajectory
ABNORMAL_ALERT_COOLDOWN_SEC = 4.0        # Cooldown per track to prevent duplicate spam


def _make_browser_friendly_mp4(source_path, output_path):
    """Convert the intermediate video to H.264 for browser playback."""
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
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True
        )
        if (completed.returncode != 0 or not Path(output_path).exists()
                or Path(output_path).stat().st_size == 0):
            detail = completed.stderr[-1500:] if completed.stderr else "Unknown FFmpeg error"
            raise RuntimeError(f"H.264 conversion failed: {detail}")
        return "H.264 browser-compatible MP4"
    except ImportError:
        # Do not silently copy an AVI stream to an MP4 filename.
        raise RuntimeError(
            "imageio-ffmpeg is required for browser-compatible MP4 output. "
            "Install it with: python -m pip install imageio-ffmpeg"
        )


def classify_direction(dx, dy, speed, stationary_threshold=MOVING_PERSON_THRESHOLD_PX_SEC):
    """Return an image-coordinate direction label."""
    if speed < stationary_threshold:
        return "STATIONARY"
    angle = math.degrees(math.atan2(dy, dx))
    if -22.5 <= angle < 22.5:
        return "RIGHT"
    if 22.5 <= angle < 67.5:
        return "DOWN-RIGHT"
    if 67.5 <= angle < 112.5:
        return "DOWN"
    if 112.5 <= angle < 157.5:
        return "DOWN-LEFT"
    if angle >= 157.5 or angle < -157.5:
        return "LEFT"
    if -157.5 <= angle < -112.5:
        return "UP-LEFT"
    if -112.5 <= angle < -67.5:
        return "UP"
    return "UP-RIGHT"


def _estimate_camera_transform(previous_gray, current_gray):
    """
    Estimate a partial affine transform from previous frame coordinates
    to current frame coordinates. Returns None when the estimate is weak.
    """
    if previous_gray is None or current_gray is None:
        return None
    orb = cv2.ORB_create(nfeatures=1200)
    kp1, des1 = orb.detectAndCompute(previous_gray, None)
    kp2, des2 = orb.detectAndCompute(current_gray, None)
    if des1 is None or des2 is None or len(kp1) < CAMERA_MOTION_MIN_MATCHES:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < CAMERA_MOTION_MIN_MATCHES:
        return None
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if matrix is None or inliers is None or int(inliers.sum()) < CAMERA_MOTION_MIN_MATCHES:
        return None
    return matrix


def _transform_point(matrix, point):
    if matrix is None:
        return point
    x, y = point
    result = matrix @ np.array([x, y, 1.0], dtype=np.float32)
    return int(round(float(result[0]))), int(round(float(result[1])))


def _point_zone(point, zones):
    x, y = point
    for zone in zones:
        if zone["x1"] <= x <= zone["x2"] and zone["y1"] <= y <= zone["y2"]:
            return zone["name"]
    return None


def _safe_text(frame, text, position, color=(255, 255, 255), scale=0.48, thickness=1):
    cv2.putText(frame, str(text), position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def process_video(
    input_path,
    output_path,
    model_name="yolo11n.pt",
    confidence=0.25,
    process_every=1,
    max_frames=0,
    zone_specs=None,
    progress_callback=None,
    status_callback=None,
    camera_mode="fixed",
    camera_id="camera_1",
):
    """
    Analyze a video and return frame/zone summaries.

    camera_mode:
      "fixed"  - use raw image-coordinate movement.
      "moving" - attempt ORB/RANSAC camera-motion compensation.

    Existing app.py callers remain compatible because camera_mode is optional.
    """
    process_every = max(int(process_every), 1)
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("The uploaded video has invalid frame dimensions.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    intermediate = output.with_name(output.stem + "_intermediate.avi")
    writer = cv2.VideoWriter(
        str(intermediate), cv2.VideoWriter_fourcc(*"MJPG"),
        fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create intermediate annotated video.")

    zones = build_pixel_zones(zone_specs or [], width, height)
    previous_track_state = {}
    track_histories = defaultdict(lambda: deque(maxlen=TRAJECTORY_LENGTH))
    track_first_seen = {}
    track_last_speed = {}
    track_last_angle = {}
    track_alert_cooldowns = defaultdict(lambda: defaultdict(lambda: -float("inf")))
    peak_composite_risk = 0
    congestion_start_times = {z["name"]: None for z in zones}
    crowd_count_history = {z["name"]: deque() for z in zones}
    crowd_count_smoothing = {
        z["name"]: deque(maxlen=CROWD_COUNT_SMOOTHING_SAMPLES) for z in zones
    }
    crowd_change_state = {
        z["name"]: {
            "gathering_start": None,
            "dispersal_start": None,
            "last_gathering_alert": -float("inf"),
            "last_dispersal_alert": -float("inf"),
            "gathering_alerted_this_event": False,
            "dispersal_alerted_this_event": False,
        } for z in zones
    }
    rows = []
    alerts = []
    peak_count = 0
    peak_risk = 0
    peak_zone_counts = {z["name"]: 0 for z in zones}
    frame_index = 0
    analyzed = 0
    previous_gray = None
    heatmap = np.zeros((height, width), dtype=np.float32)
    camera_mode = str(camera_mode).lower()
    if camera_mode not in ("fixed", "moving"):
        camera_mode = "fixed"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if max_frames and analyzed >= max_frames:
                break

            # Keep the output video at its original frame rate.
            if (frame_index - 1) % process_every != 0:
                writer.write(frame)
                continue

            timestamp = (frame_index - 1) / fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            camera_transform = None
            camera_compensated = False
            if camera_mode == "moving" and previous_gray is not None:
                camera_transform = _estimate_camera_transform(previous_gray, gray)
                camera_compensated = camera_transform is not None

            result = model.track(
                frame, persist=True, classes=[0], conf=confidence,
                tracker="bytetrack.yaml", verbose=False
            )[0]

            centres = {}
            foot_points = {}
            person_speeds = {}
            person_directions = {}
            person_dxdy = {}
            person_boxes = {}
            movement_details = []
            measured_speeds = []
            frame_alerts = []

            if result.boxes is not None and result.boxes.xyxy is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id
                track_ids = (ids.int().cpu().tolist() if ids is not None
                             else list(range(len(boxes))))

                for box, track_id in zip(boxes, track_ids):
                    track_id = int(track_id)
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width - 1, x2), min(height - 1, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    foot = (cx, y2)
                    centres[track_id] = (cx, cy)
                    foot_points[track_id] = foot
                    person_boxes[track_id] = (x1, y1, x2, y2)
                    track_histories[track_id].append((cx, cy))

                    direction = "INITIALIZING"
                    speed = None
                    dx = dy = 0.0
                    if track_id not in track_first_seen:
                        track_first_seen[track_id] = timestamp
                    track_duration = timestamp - track_first_seen[track_id]
                    track_zone = _point_zone(foot, zones) or "Unzoned"

                    old_state = previous_track_state.get(track_id)
                    if old_state is not None:
                        old_x, old_y, old_time, old_w, old_h = old_state
                        elapsed = timestamp - old_time
                        if elapsed > 0:
                            old_point = (old_x, old_y)
                            if camera_mode == "moving" and camera_compensated:
                                old_point = _transform_point(camera_transform, old_point)
                            dx = cx - old_point[0]
                            dy = cy - old_point[1]
                            speed = math.hypot(dx, dy) / elapsed
                            direction = classify_direction(dx, dy, speed)
                            measured_speeds.append(speed)
                            person_speeds[track_id] = speed
                            person_directions[track_id] = direction
                            person_dxdy[track_id] = (dx, dy)

                            if speed >= MOVING_PERSON_THRESHOLD_PX_SEC:
                                heatmap[y2, cx] += 1.0

                            # Feature B2: Sudden velocity change / acceleration spike
                            last_spd = track_last_speed.get(track_id)
                            curr_angle = math.degrees(math.atan2(dy, dx)) if (abs(dx) > 0.001 or abs(dy) > 0.001) else None
                            last_ang = track_last_angle.get(track_id)

                            if last_spd is not None and elapsed > 0:
                                vel_diff = abs(speed - last_spd)
                                accel = vel_diff / elapsed
                                if (accel >= SUDDEN_ACCEL_THRESHOLD_PX_SEC2 and vel_diff >= SUDDEN_VELOCITY_CHANGE_PX_SEC
                                        and (timestamp - track_alert_cooldowns[track_id]["sudden_accel"]) >= ABNORMAL_ALERT_COOLDOWN_SEC):
                                    track_alert_cooldowns[track_id]["sudden_accel"] = timestamp
                                    frame_alerts.append({
                                        "type": "sudden_movement_change",
                                        "track_id": track_id,
                                        "camera_id": str(camera_id),
                                        "zone": track_zone,
                                        "timestamp_sec": round(timestamp, 2),
                                        "metrics": {"speed_change_px_s": round(vel_diff, 1), "accel_px_s2": round(accel, 1)},
                                        "message": f"ID {track_id} in {track_zone}: Abrupt speed change of {vel_diff:.1f} px/s.",
                                        "review_flag": "Requires human review. Heuristic indicator only.",
                                    })

                            # Feature B2: Sharp direction reversal
                            if (curr_angle is not None and last_ang is not None
                                    and speed >= 20.0 and (last_spd or 0) >= 20.0):
                                ang_diff = abs(((curr_angle - last_ang + 180) % 360) - 180)
                                if (ang_diff >= SUDDEN_DIRECTION_REVERSAL_DEG
                                        and (timestamp - track_alert_cooldowns[track_id]["direction_reversal"]) >= ABNORMAL_ALERT_COOLDOWN_SEC):
                                    track_alert_cooldowns[track_id]["direction_reversal"] = timestamp
                                    frame_alerts.append({
                                        "type": "sudden_movement_change",
                                        "track_id": track_id,
                                        "camera_id": str(camera_id),
                                        "zone": track_zone,
                                        "timestamp_sec": round(timestamp, 2),
                                        "metrics": {"angle_change_deg": round(ang_diff, 1), "speed_px_s": round(speed, 1)},
                                        "message": f"ID {track_id} in {track_zone}: Sharp direction reversal ({ang_diff:.0f} deg shift).",
                                        "review_flag": "Requires human review. Heuristic indicator only.",
                                    })

                            track_last_speed[track_id] = speed
                            if curr_angle is not None:
                                track_last_angle[track_id] = curr_angle

                            # Sudden high image-coordinate speed: review flag.
                            if speed >= RUNNING_THRESHOLD_PX_SEC:
                                frame_alerts.append({
                                    "type": "possible_running",
                                    "track_id": track_id,
                                    "camera_id": str(camera_id),
                                    "zone": track_zone,
                                    "timestamp_sec": round(timestamp, 2),
                                    "metrics": {"speed_px_s": round(speed, 1)},
                                    "message": f"ID {track_id} in {track_zone}: Unusually fast movement ({speed:.1f} px/s); human review required.",
                                    "review_flag": "Requires human review. Heuristic indicator only.",
                                })

                            # Possible-fall cue: posture change + downward velocity
                            old_ratio = old_w / max(old_h, 1)
                            new_ratio = (x2 - x1) / max(y2 - y1, 1)
                            if (new_ratio >= POSSIBLE_FALL_ASPECT_RATIO
                                    and dy / elapsed >= POSSIBLE_FALL_MIN_DOWNWARD_PX_SEC
                                    and old_ratio < POSSIBLE_FALL_ASPECT_RATIO):
                                frame_alerts.append({
                                    "type": "possible_fall",
                                    "track_id": track_id,
                                    "camera_id": str(camera_id),
                                    "zone": track_zone,
                                    "timestamp_sec": round(timestamp, 2),
                                    "metrics": {"aspect_ratio": round(new_ratio, 2), "downward_speed": round(dy / elapsed, 1)},
                                    "message": f"ID {track_id} in {track_zone}: Possible fall-like posture change; human review required.",
                                    "review_flag": "Requires human review. Heuristic indicator only.",
                                })

                    # Feature B2: Unusual Trajectory (Tortuosity / Erratic wandering)
                    history_pts = list(track_histories[track_id])
                    if len(history_pts) >= TRAJECTORY_MIN_POINTS:
                        path_len = sum(
                            math.hypot(history_pts[i+1][0] - history_pts[i][0], history_pts[i+1][1] - history_pts[i][1])
                            for i in range(len(history_pts) - 1)
                        )
                        disp = math.hypot(history_pts[-1][0] - history_pts[0][0], history_pts[-1][1] - history_pts[0][1])
                        tortuosity = path_len / max(disp, 1.0)
                        if (path_len >= 60.0 and tortuosity >= UNUSUAL_TRAJECTORY_TORTUOSITY
                                and (timestamp - track_alert_cooldowns[track_id]["trajectory"]) >= ABNORMAL_ALERT_COOLDOWN_SEC):
                            track_alert_cooldowns[track_id]["trajectory"] = timestamp
                            frame_alerts.append({
                                "type": "unusual_trajectory",
                                "track_id": track_id,
                                "camera_id": str(camera_id),
                                "zone": track_zone,
                                "timestamp_sec": round(timestamp, 2),
                                "metrics": {"tortuosity_ratio": round(tortuosity, 2), "path_length_px": round(path_len, 1)},
                                "message": f"ID {track_id} in {track_zone}: Erratic wandering trajectory (tortuosity ratio {tortuosity:.1f}).",
                                "review_flag": "Requires human review. Heuristic indicator only.",
                            })

                    # Feature B2: Loitering Detection (Staying inside small radius for extended duration)
                    if track_duration >= LOITERING_DURATION_SEC and len(history_pts) >= 10:
                        pts_arr = np.array(history_pts)
                        center_pt = pts_arr.mean(axis=0)
                        max_radius = float(np.max(np.hypot(pts_arr[:, 0] - center_pt[0], pts_arr[:, 1] - center_pt[1])))
                        if (max_radius <= LOITERING_RADIUS_PX
                                and (timestamp - track_alert_cooldowns[track_id]["loitering"]) >= ABNORMAL_ALERT_COOLDOWN_SEC):
                            track_alert_cooldowns[track_id]["loitering"] = timestamp
                            frame_alerts.append({
                                "type": "loitering",
                                "track_id": track_id,
                                "camera_id": str(camera_id),
                                "zone": track_zone,
                                "timestamp_sec": round(timestamp, 2),
                                "metrics": {"dwell_time_sec": round(track_duration, 1), "spread_radius_px": round(max_radius, 1)},
                                "message": f"ID {track_id} in {track_zone}: Sustained loitering ({track_duration:.1f}s within {max_radius:.0f}px radius).",
                                "review_flag": "Requires human review. Heuristic indicator only.",
                            })

                    previous_track_state[track_id] = (
                        cx, cy, timestamp, x2 - x1, y2 - y1
                    )

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 210, 90), 2)
                    cv2.circle(frame, foot, 4, (0, 255, 255), -1)
                    label = f"ID {track_id}: {direction}"
                    _safe_text(frame, label, (x1, max(y1 - 23, 14)),
                               (255, 255, 0), 0.43, 1)
                    speed_label = "speed: --" if speed is None else f"{speed:.1f} px/s"
                    _safe_text(frame, speed_label, (x1, max(y1 - 7, 14)),
                               (255, 255, 255), 0.40, 1)

                    history = list(track_histories[track_id])
                    if len(history) >= 2:
                        cv2.polylines(
                            frame,
                            [np.asarray(history, dtype=np.int32).reshape(-1, 1, 2)],
                            False, (255, 180, 0), 2, cv2.LINE_AA
                        )

                    if speed is not None and speed >= MOVING_PERSON_THRESHOLD_PX_SEC:
                        mag = math.hypot(dx, dy)
                        if mag > 0:
                            end = (int(cx + dx / mag * 38), int(cy + dy / mag * 38))
                            cv2.arrowedLine(frame, (cx, cy), end, (0, 0, 255), 2,
                                            tipLength=0.30)
                    movement_details.append(
                        f"ID={track_id};Direction={direction};"
                        f"Speed={'NA' if speed is None else f'{speed:.2f}'}px/s"
                    )

            count = len(centres)
            mean_speed = sum(measured_speeds) / len(measured_speeds) if measured_speeds else 0.0
            risk = calculate_baseline_risk(count, width * height, mean_speed)
            zone_counts = count_people_by_zone(foot_points, zones)

            zone_speeds = {z["name"]: [] for z in zones}
            zone_directions = {z["name"]: [] for z in zones}
            for track_id, point in foot_points.items():
                zone_name = _point_zone(point, zones)
                if zone_name is None:
                    continue
                if track_id in person_speeds:
                    zone_speeds[zone_name].append(person_speeds[track_id])
                if track_id in person_directions:
                    direction = person_directions[track_id]
                    dx, dy = person_dxdy[track_id]
                    # Opposite-flow logic is only meaningful along the
                    # dominant horizontal walkway axis in this prototype.
                    if (person_speeds[track_id] >= MOVING_PERSON_THRESHOLD_PX_SEC
                            and abs(dx) > abs(dy)):
                        zone_directions[zone_name].append(
                            "RIGHT" if dx > 0 else "LEFT"
                        )

            congestion_details = {}
            opposite_details = {}
            crowd_change_details = {}
            for zone in zones:
                name = zone["name"]
                count_zone = zone_counts[name]
                capacity = max(int(zone.get("capacity", 1)), 1)
                occupancy = count_zone / capacity
                values = zone_speeds[name]
                avg_speed = sum(values) / len(values) if values else None
                congestion_condition = (
                    occupancy >= OCCUPANCY_THRESHOLD
                    and avg_speed is not None
                    and avg_speed <= SLOW_SPEED_THRESHOLD_PX_SEC
                )
                if congestion_condition:
                    if congestion_start_times[name] is None:
                        congestion_start_times[name] = timestamp
                    duration = timestamp - congestion_start_times[name]
                else:
                    congestion_start_times[name] = None
                    duration = 0.0
                congestion_alert = (
                    congestion_condition and duration >= CONGESTION_DURATION_SEC
                )
                congestion_details[name] = {
                    "occupancy_percent": round(occupancy * 100, 1),
                    "average_speed": round(avg_speed, 2) if avg_speed is not None else None,
                    "duration_sec": round(duration, 2),
                    "alert": bool(congestion_alert),
                }

                dirs = zone_directions[name]
                left_count = dirs.count("LEFT")
                right_count = dirs.count("RIGHT")
                total_horizontal = left_count + right_count
                minority_ratio = (
                    min(left_count, right_count) / total_horizontal
                    if total_horizontal else 0.0
                )
                opposite_alert = (
                    left_count >= OPPOSITE_FLOW_MIN_PEOPLE
                    and right_count >= OPPOSITE_FLOW_MIN_PEOPLE
                    and minority_ratio >= OPPOSITE_FLOW_RATIO
                )
                opposite_details[name] = {
                    "left_count": left_count,
                    "right_count": right_count,
                    "minority_ratio": round(minority_ratio, 3),
                    "alert": bool(opposite_alert),
                }

                # Smooth short-lived detector misses before crowd-change analysis.
                smooth_history = crowd_count_smoothing[name]
                smooth_history.append(int(count_zone))
                smoothed_count = int(round(float(np.median(list(smooth_history)))))

                # Compare smoothed counts with a sample at least one full
                # comparison window old. Keep a boundary sample for reference.
                history = crowd_count_history[name]
                history.append((timestamp, smoothed_count))
                cutoff = timestamp - CROWD_CHANGE_WINDOW_SEC
                while len(history) > 1 and history[1][0] <= cutoff:
                    history.popleft()

                reference_count = history[0][1]
                reference_time = history[0][0]
                window_ready = timestamp - reference_time >= CROWD_CHANGE_WINDOW_SEC
                increase = smoothed_count - reference_count
                decrease = reference_count - smoothed_count
                gathering_ratio = increase / max(reference_count, 1)
                dispersal_ratio = decrease / max(reference_count, 1)

                gathering_condition = (
                    window_ready
                    and increase >= CROWD_CHANGE_MIN_PEOPLE
                    and gathering_ratio >= CROWD_CHANGE_MIN_RATIO
                )
                dispersal_condition = (
                    window_ready
                    and decrease >= CROWD_CHANGE_MIN_PEOPLE
                    and dispersal_ratio >= CROWD_CHANGE_MIN_RATIO
                )

                state = crowd_change_state[name]
                if gathering_condition:
                    if state["gathering_start"] is None:
                        state["gathering_start"] = timestamp
                else:
                    state["gathering_start"] = None
                    state["gathering_alerted_this_event"] = False

                if dispersal_condition:
                    if state["dispersal_start"] is None:
                        state["dispersal_start"] = timestamp
                else:
                    state["dispersal_start"] = None
                    state["dispersal_alerted_this_event"] = False

                gathering_sustained = (
                    state["gathering_start"] is not None
                    and timestamp - state["gathering_start"] >= CROWD_CHANGE_SUSTAIN_SEC
                )
                dispersal_sustained = (
                    state["dispersal_start"] is not None
                    and timestamp - state["dispersal_start"] >= CROWD_CHANGE_SUSTAIN_SEC
                )
                gathering_alert = (
                    gathering_sustained
                    and not state["gathering_alerted_this_event"]
                    and timestamp - state["last_gathering_alert"] >= CROWD_ALERT_COOLDOWN_SEC
                )
                dispersal_alert = (
                    dispersal_sustained
                    and not state["dispersal_alerted_this_event"]
                    and timestamp - state["last_dispersal_alert"] >= CROWD_ALERT_COOLDOWN_SEC
                )
                if gathering_alert:
                    state["last_gathering_alert"] = timestamp
                    state["gathering_alerted_this_event"] = True
                if dispersal_alert:
                    state["last_dispersal_alert"] = timestamp
                    state["dispersal_alerted_this_event"] = True

                crowd_change_details[name] = {
                    "reference_people": int(reference_count),
                    "current_people": int(smoothed_count),
                    "raw_current_people": int(count_zone),
                    "change_people": int(smoothed_count - reference_count),
                    "window_sec": round(timestamp - reference_time, 2),
                    "gathering_alert": bool(gathering_alert),
                    "dispersal_alert": bool(dispersal_alert),
                }
                if gathering_alert:
                    frame_alerts.append({
                        "type": "sudden_gathering",
                        "zone": name,
                        "camera_id": str(camera_id),
                        "timestamp_sec": round(timestamp, 2),
                        "message": (
                            f"Sudden crowd gathering in {name}: "
                            f"smoothed count changed from {reference_count} to {smoothed_count}."
                        ),
                    })
                if dispersal_alert:
                    frame_alerts.append({
                        "type": "sudden_dispersal",
                        "zone": name,
                        "camera_id": str(camera_id),
                        "timestamp_sec": round(timestamp, 2),
                        "message": (
                            f"Sudden crowd dispersal in {name}: "
                            f"smoothed count changed from {reference_count} to {smoothed_count}."
                        ),
                    })
                if congestion_alert:
                    frame_alerts.append({
                        "type": "congestion", "zone": name,
                        "camera_id": str(camera_id),
                "timestamp_sec": round(timestamp, 2),
                        "message": f"Sustained congestion in {name}."
                    })
                if opposite_alert:
                    frame_alerts.append({
                        "type": "opposite_flow", "zone": name,
                        "camera_id": str(camera_id),
                "timestamp_sec": round(timestamp, 2),
                        "message": f"Opposing horizontal movement detected in {name}."
                    })

            # Calculate zone occupancies for composite risk evaluation
            zone_occupancies = {
                z["name"]: zone_counts[z["name"]] / max(int(z.get("capacity", 1)), 1)
                for z in zones
            }
            comp_risk = calculate_composite_risk(
                people_count=count,
                frame_area=width * height,
                mean_speed_px=mean_speed,
                active_alerts=frame_alerts,
                zone_occupancies=zone_occupancies,
            )
            peak_composite_risk = max(peak_composite_risk, int(comp_risk["risk_score"]))

            # Zone overlays and per-zone labels.
            for zone in zones:
                name = zone["name"]
                zone_count = zone_counts[name]
                zone_abnormal_count = sum(
                    1 for a in frame_alerts
                    if a.get("zone") == name and a.get("type") in (
                        "loitering", "sudden_movement_change", "unusual_trajectory",
                        "possible_running", "possible_fall"
                    )
                )
                congestion = congestion_details[name]
                opposite = opposite_details[name]
                crowd_change = crowd_change_details[name]
                zone_risk = calculate_zone_risk(
                    people_count=zone_count,
                    capacity=zone["capacity"],
                    congestion_alert=congestion["alert"],
                    opposite_flow_alert=opposite["alert"],
                    gathering_alert=crowd_change["gathering_alert"],
                    dispersal_alert=crowd_change["dispersal_alert"],
                    abnormal_count=zone_abnormal_count,
                )
                peak_zone_counts[name] = max(peak_zone_counts[name], zone_count)
                if congestion["alert"] or opposite["alert"] or zone_risk["risk_level"] in ("HIGH", "CRITICAL"):
                    color = (0, 0, 255)
                elif zone_risk["risk_level"] == "MEDIUM":
                    color = (0, 190, 255)
                else:
                    color = (0, 200, 0)
                cv2.rectangle(frame, (zone["x1"], zone["y1"]),
                              (zone["x2"], zone["y2"]), color, 2)
                _safe_text(
                    frame,
                    f"{name}: {zone_count}/{zone['capacity']} ({zone_risk['risk_level']})",
                    (zone["x1"] + 5, max(zone["y1"] + 20, 20)), color, 0.44, 2
                )
                y_label = min(zone["y1"] + 41, height - 12)
                if congestion["alert"]:
                    _safe_text(frame, f"CONGESTION ALERT {congestion['duration_sec']:.1f}s",
                               (zone["x1"] + 5, y_label), (0, 0, 255), 0.43, 2)
                    y_label = min(y_label + 19, height - 8)
                elif congestion["duration_sec"] > 0:
                    _safe_text(frame, f"Slow + crowded {congestion['duration_sec']:.1f}s",
                               (zone["x1"] + 5, y_label), (0, 165, 255), 0.40, 1)
                    y_label = min(y_label + 19, height - 8)
                if opposite["alert"]:
                    _safe_text(frame, f"OPPOSITE FLOW L={opposite['left_count']} R={opposite['right_count']}",
                               (zone["x1"] + 5, y_label), (0, 0, 255), 0.40, 2)
                if crowd_change["gathering_alert"]:
                    y_label = min(y_label + 19, height - 8)
                    _safe_text(
                        frame, "SUDDEN GATHERING",
                        (zone["x1"] + 5, y_label), (0, 0, 255), 0.42, 2
                    )
                elif crowd_change["dispersal_alert"]:
                    y_label = min(y_label + 19, height - 8)
                    _safe_text(
                        frame, "SUDDEN DISPERSAL",
                        (zone["x1"] + 5, y_label), (0, 165, 255), 0.42, 2
                    )

            # Human-review labels for unusual movement.
            y_alert_offset = 145
            for alert in frame_alerts:
                if alert["type"] in ("possible_running", "possible_fall", "loitering", "sudden_movement_change", "unusual_trajectory"):
                    alert_tag = alert["type"].replace("_", " ").upper()
                    track_txt = f" (ID {alert.get('track_id')})" if alert.get("track_id") is not None else ""
                    _safe_text(frame, f"FLAG: {alert_tag}{track_txt}",
                               (12, min(y_alert_offset, height - 10)),
                               (0, 0, 255) if alert["type"] == "possible_fall" else (0, 165, 255), 0.44, 2)
                    y_alert_offset += 20

            peak_count = max(peak_count, count)
            peak_risk = max(peak_risk, int(risk["risk_score"]))

            cv2.rectangle(frame, (8, 8), (480, 120), (20, 20, 20), -1)
            _safe_text(frame, f"People: {count} | Peak: {peak_count}", (18, 30), scale=0.58, thickness=2)
            _safe_text(frame, f"Mean motion: {mean_speed:.1f} px/s", (18, 52), scale=0.44)
            comp_color = (0, 220, 255) if comp_risk["risk_level"] in ("LOW", "MEDIUM") else (0, 0, 255)
            _safe_text(frame, f"Composite Risk: {comp_risk['risk_score']}/100 ({comp_risk['risk_level']})",
                       (18, 74), comp_color, 0.46, 2)
            _safe_text(frame, f"Baseline Risk: {risk['risk_score']}/100 ({risk['risk_level']})",
                       (18, 94), (180, 200, 220), 0.38)
            mode_label = "Camera motion compensated" if camera_compensated else (
                "Moving camera: compensation unavailable" if camera_mode == "moving"
                else "Fixed camera mode"
            )
            _safe_text(frame, mode_label, (18, 112), (200, 220, 255), 0.34)

            writer.write(frame)
            alerts.extend(frame_alerts)

            row = {
                "camera_id": str(camera_id),
                "timestamp_sec": round(timestamp, 2),
                "people_count": count,
                "mean_speed_px_per_sec": round(mean_speed, 2),
                "baseline_risk_score": risk["risk_score"],
                "baseline_risk_level": risk["risk_level"],
                "composite_risk_score": comp_risk["risk_score"],
                "composite_risk_level": comp_risk["risk_level"],
                "risk_score": comp_risk["risk_score"],
                "risk_level": comp_risk["risk_level"],
                "explanation": comp_risk["reasons"][0] if comp_risk["reasons"] else risk["explanation"],
                "xai_all_reasons": " | ".join(comp_risk["reasons"]),
                "suggested_operator_action": comp_risk["suggested_action"],
                "xai_density_points": comp_risk["factor_attribution"]["density_points"],
                "xai_congestion_points": comp_risk["factor_attribution"]["congestion_points"],
                "xai_flow_points": comp_risk["factor_attribution"]["flow_conflict_points"],
                "xai_surge_points": comp_risk["factor_attribution"]["surge_points"],
                "xai_anomaly_points": comp_risk["factor_attribution"]["anomaly_points"],
                "person_movement": " | ".join(movement_details),
                "camera_mode": camera_mode,
                "camera_motion_compensated": bool(camera_compensated),
                "possible_running_count": sum(a["type"] == "possible_running" for a in frame_alerts),
                "possible_fall_count": sum(a["type"] == "possible_fall" for a in frame_alerts),
                "loitering_count": sum(a["type"] == "loitering" for a in frame_alerts),
                "sudden_movement_count": sum(a["type"] == "sudden_movement_change" for a in frame_alerts),
                "unusual_trajectory_count": sum(a["type"] == "unusual_trajectory" for a in frame_alerts),
                "total_alerts_in_frame": len(frame_alerts),
                "frame_alerts": " | ".join(a["message"] for a in frame_alerts),
            }
            for zone in zones:
                name = zone["name"]
                zone_abnormal_count = sum(
                    1 for a in frame_alerts
                    if a.get("zone") == name and a.get("type") in (
                        "loitering", "sudden_movement_change", "unusual_trajectory",
                        "possible_running", "possible_fall"
                    )
                )
                cong = congestion_details[name]
                opp = opposite_details[name]
                change = crowd_change_details[name]
                zr = calculate_zone_risk(
                    people_count=zone_counts[name],
                    capacity=zone["capacity"],
                    congestion_alert=cong["alert"],
                    opposite_flow_alert=opp["alert"],
                    gathering_alert=change["gathering_alert"],
                    dispersal_alert=change["dispersal_alert"],
                    abnormal_count=zone_abnormal_count,
                )
                row[f"{name}_people"] = zone_counts[name]
                row[f"{name}_risk_score"] = zr["risk_score"]
                row[f"{name}_risk_level"] = zr["risk_level"]
                row[f"{name}_explanation"] = zr["explanation"]
                row[f"{name}_suggested_action"] = zr["suggested_action"]
                row[f"{name}_occupancy_percent"] = cong["occupancy_percent"]
                row[f"{name}_average_speed_px_sec"] = cong["average_speed"]
                row[f"{name}_congestion_duration_sec"] = cong["duration_sec"]
                row[f"{name}_congestion_alert"] = cong["alert"]
                row[f"{name}_left_moving_people"] = opp["left_count"]
                row[f"{name}_right_moving_people"] = opp["right_count"]
                row[f"{name}_opposite_flow_ratio"] = opp["minority_ratio"]
                row[f"{name}_opposite_flow_alert"] = opp["alert"]
                row[f"{name}_crowd_reference_people"] = change["reference_people"]
                row[f"{name}_crowd_current_smoothed_people"] = change["current_people"]
                row[f"{name}_crowd_current_raw_people"] = change["raw_current_people"]
                row[f"{name}_crowd_change_people"] = change["change_people"]
                row[f"{name}_crowd_change_window_sec"] = change["window_sec"]
                row[f"{name}_sudden_gathering_alert"] = change["gathering_alert"]
                row[f"{name}_sudden_dispersal_alert"] = change["dispersal_alert"]
                row[f"{name}_abnormal_movement_count"] = zone_abnormal_count
            rows.append(row)

            analyzed += 1
            previous_gray = gray
            if progress_callback:
                progress_callback(frame_index, min(total, max_frames) if max_frames else total)
            if status_callback and analyzed % 10 == 0:
                status_callback(f"Processed {analyzed} analyzed frames...")

    finally:
        cap.release()
        writer.release()

    if analyzed == 0 or not intermediate.exists() or intermediate.stat().st_size == 0:
        raise RuntimeError("No frames were analyzed; check the input video and processing settings.")

    playback_format = _make_browser_friendly_mp4(intermediate, output)
    intermediate.unlink(missing_ok=True)

    # Create a separate accumulated movement heatmap image.
    heatmap_path = output.with_name(output.stem + "_movement_heatmap.jpg")
    blurred = cv2.GaussianBlur(heatmap, (HEATMAP_BLUR_SIZE, HEATMAP_BLUR_SIZE), 0)
    if float(blurred.max()) > 0:
        normalized = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        base = np.zeros((height, width, 3), dtype=np.uint8)
        heatmap_image = cv2.addWeighted(base, 1.0 - HEATMAP_ALPHA,
                                        colored, HEATMAP_ALPHA, 0)
    else:
        heatmap_image = np.zeros((height, width, 3), dtype=np.uint8)
        _safe_text(heatmap_image, "No measured movement points for heatmap",
                   (20, 35), scale=0.6, thickness=2)
    for zone in zones:
        cv2.rectangle(heatmap_image, (zone["x1"], zone["y1"]),
                      (zone["x2"], zone["y2"]), (255, 255, 255), 1)
        _safe_text(heatmap_image, zone["name"],
                   (zone["x1"] + 4, max(zone["y1"] + 18, 18)),
                   (255, 255, 255), 0.42, 1)
    cv2.imwrite(str(heatmap_path), heatmap_image)

    zone_summaries = []
    for zone in zones:
        name = zone["name"]
        peak_zone_risk = calculate_zone_risk(
            people_count=peak_zone_counts[name],
            capacity=zone["capacity"],
        )
        zone_summaries.append({
            "name": name,
            "capacity": zone["capacity"],
            "peak_people": peak_zone_counts[name],
            "peak_risk": peak_zone_risk["risk_score"],
            "peak_level": peak_zone_risk["risk_level"],
            "peak_explanation": peak_zone_risk["explanation"],
            "suggested_action": peak_zone_risk["suggested_action"],
            "congestion_alerts": sum(
                bool(r.get(f"{name}_congestion_alert", False)) for r in rows
            ),
            "opposite_flow_alerts": sum(
                bool(r.get(f"{name}_opposite_flow_alert", False)) for r in rows
            ),
            "sudden_gathering_alerts": sum(
                bool(r.get(f"{name}_sudden_gathering_alert", False)) for r in rows
            ),
            "sudden_dispersal_alerts": sum(
                bool(r.get(f"{name}_sudden_dispersal_alert", False)) for r in rows
            ),
            "abnormal_movement_alerts": sum(
                int(r.get(f"{name}_abnormal_movement_count", 0)) for r in rows
            ),
        })

    return {
        "camera_id": str(camera_id),
        "frames_analyzed": analyzed,
        "peak_count": peak_count,
        "peak_risk": peak_risk,
        "peak_composite_risk": peak_composite_risk,
        "rows": rows,
        "zones": zone_summaries,
        "alerts": alerts,
        "alert_count": len(alerts),
        "abnormal_alerts_count": sum(1 for a in alerts if a.get("type") in ("loitering", "sudden_movement_change", "unusual_trajectory", "possible_running", "possible_fall")),
        "congestion_alerts_count": sum(1 for a in alerts if a.get("type") == "congestion"),
        "opposite_flow_alerts_count": sum(1 for a in alerts if a.get("type") == "opposite_flow"),
        "gathering_alerts_count": sum(1 for a in alerts if a.get("type") == "sudden_gathering"),
        "dispersal_alerts_count": sum(1 for a in alerts if a.get("type") == "sudden_dispersal"),
        "movement_heatmap_path": str(heatmap_path),
        "annotated_video_path": str(output),
        "playback_format": playback_format,
        "camera_mode": camera_mode,
        "camera_motion_compensation_note": (
            "ORB/RANSAC compensation was attempted on analyzed frames; "
            "individual frames may fall back to uncompensated movement when tracking features are insufficient."
            if camera_mode == "moving"
            else "Fixed-camera mode: movement is measured in image coordinates."
        ),
        "limitations": [
            "Pixel speeds are not real-world speeds; calibration is required for metres/second.",
            "Opposite-flow currently compares LEFT and RIGHT movement in image coordinates and works best when the passage runs horizontally.",
            "Running and possible-fall detections are heuristic review flags, not confirmed incidents.",
            "Congestion thresholds and zone capacities are demonstration settings and require validation.",
            "Camera-motion compensation is approximate and can fail with blur, low texture, large occlusion or abrupt camera movement.",
            "Sudden gathering/dispersal alerts compare zone counts over a rolling time window using prototype thresholds; they require camera-specific validation.",
            "No face recognition or person identity is performed; tracker IDs are temporary within a video."
        ],
    }



def process_multiple_videos(
    camera_inputs,
    output_directory,
    model_name="yolo11n.pt",
    confidence=0.25,
    process_every=1,
    max_frames=0,
    zone_specs_by_camera=None,
    camera_mode_by_camera=None,
    progress_callback=None,
    status_callback=None,
):
    """Process a mapping of camera IDs to video paths independently.

    Example:
        {
            "entrance": "data/entrance.mp4",
            "hall": "data/hall.mp4"
        }

    Each camera gets its own tracker state and zone configuration.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    zone_specs_by_camera = zone_specs_by_camera or {}
    camera_mode_by_camera = camera_mode_by_camera or {}
    results = {}
    total_cameras = len(camera_inputs)

    for index, (camera_id, input_path) in enumerate(camera_inputs.items(), start=1):
        safe_id = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in str(camera_id)
        )
        output_path = output_directory / f"{safe_id}_annotated.mp4"

        def _progress(current, total):
            if progress_callback:
                progress_callback(str(camera_id), current, total, index, total_cameras)

        def _status(message):
            if status_callback:
                status_callback(f"[{camera_id}] {message}")

        results[str(camera_id)] = process_video(
            input_path=input_path,
            output_path=output_path,
            model_name=model_name,
            confidence=confidence,
            process_every=process_every,
            max_frames=max_frames,
            zone_specs=zone_specs_by_camera.get(camera_id, []),
            progress_callback=_progress if progress_callback else None,
            status_callback=_status if status_callback else None,
            camera_mode=camera_mode_by_camera.get(camera_id, "fixed"),
            camera_id=str(camera_id),
        )
    return results
