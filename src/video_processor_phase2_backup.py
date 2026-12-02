from collections import defaultdict
from pathlib import Path
import subprocess
import cv2
from ultralytics import YOLO
from src.risk_engine import calculate_baseline_risk
from src.zone_manager import build_pixel_zones, count_people_by_zone
from src.zone_risk import calculate_zone_risk


def _make_browser_friendly_mp4(source_path, output_path):
    """Transcode to H.264/AAC-compatible MP4 where imageio-ffmpeg is available."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg, "-y", "-i", str(source_path), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
        ]
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if completed.returncode != 0 or not Path(output_path).exists() or Path(output_path).stat().st_size == 0:
            detail = completed.stderr[-1200:] if completed.stderr else "Unknown FFmpeg error"
            raise RuntimeError(f"H.264 conversion failed: {detail}")
        return "H.264 browser-compatible MP4"
    except ImportError:
        # Keep a playable OpenCV MP4 if the optional transcoder is unavailable.
        import shutil
        shutil.copy2(source_path, output_path)
        return "OpenCV MP4 (H.264 conversion unavailable; browser playback may vary)"


def process_video(input_path, output_path, model_name="yolo11n.pt", confidence=0.25,
                  process_every=1, max_frames=0, zone_specs=None,
                  progress_callback=None, status_callback=None):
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
    intermediate = output.with_name(output.stem + "_intermediate.avi")
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create intermediate annotated video.")

    zones = build_pixel_zones(zone_specs or [], width, height)
    previous_centres = {}
    rows = []
    peak_count = 0
    peak_risk = 0
    peak_zone_counts = {z["name"]: 0 for z in zones}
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

            if (frame_index - 1) % max(process_every, 1) != 0:
                # Draw zones on skipped frames too, so the exported video is consistent.
                for zone in zones:
                    cv2.rectangle(frame, (zone["x1"], zone["y1"]), (zone["x2"], zone["y2"]), (255, 180, 0), 2)
                    cv2.putText(frame, zone["name"], (zone["x1"] + 6, max(zone["y1"] + 22, 22)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)
                writer.write(frame)
                continue

            result = model.track(
                frame, persist=True, classes=[0], conf=confidence,
                tracker="bytetrack.yaml", verbose=False
            )[0]

            centres = {}
            foot_points = {}
            count = 0
            if result.boxes is not None and result.boxes.xyxy is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id
                track_ids = ids.int().cpu().tolist() if ids is not None else list(range(len(boxes)))
                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cx = (x1 + x2) // 2
                    foot_y = y2
                    centres[int(track_id)] = (cx, foot_y)
                    foot_points[int(track_id)] = (cx, foot_y)
                    count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 210, 90), 2)
                    cv2.circle(frame, (cx, foot_y), 4, (0, 255, 255), -1)
                    cv2.putText(frame, f"Person {track_id}", (x1, max(y1 - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 210, 90), 1)

            speeds = []
            for track_id, centre in centres.items():
                if track_id in previous_centres:
                    old = previous_centres[track_id]
                    speeds.append(((centre[0]-old[0])**2 + (centre[1]-old[1])**2)**0.5)
            mean_speed = sum(speeds) / len(speeds) if speeds else 0.0
            previous_centres = centres

            risk = calculate_baseline_risk(count, width * height, mean_speed)
            zone_counts = count_people_by_zone(foot_points, zones)
            zone_details = {}
            for zone in zones:
                zone_name = zone["name"]
                zone_count = zone_counts[zone_name]
                zone_risk = calculate_zone_risk(zone_count, zone["capacity"])
                peak_zone_counts[zone_name] = max(peak_zone_counts[zone_name], zone_count)
                zone_details[zone_name] = zone_risk["risk_score"]
                color = (0, 0, 255) if zone_risk["risk_level"] == "HIGH" else (0, 190, 255) if zone_risk["risk_level"] == "MEDIUM" else (0, 200, 0)
                cv2.rectangle(frame, (zone["x1"], zone["y1"]), (zone["x2"], zone["y2"]), color, 2)
                label = f"{zone_name}: {zone_count}/{zone['capacity']} ({zone_risk['risk_level']})"
                cv2.putText(frame, label, (zone["x1"] + 6, max(zone["y1"] + 22, 22)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            peak_count = max(peak_count, count)
            peak_risk = max(peak_risk, risk["risk_score"])
            timestamp = (frame_index - 1) / fps
            cv2.rectangle(frame, (8, 8), (380, 92), (20, 20, 20), -1)
            cv2.putText(frame, f"People: {count}", (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"Baseline risk: {risk['risk_score']}/100 ({risk['risk_level']})",
                        (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0,220,255), 1)
            writer.write(frame)

            row = {
                "timestamp_sec": round(timestamp, 2),
                "people_count": count,
                "mean_speed_px_per_frame": round(mean_speed, 2),
                "risk_score": risk["risk_score"],
                "risk_level": risk["risk_level"],
                "explanation": risk["explanation"],
            }
            for zone in zones:
                name = zone["name"]
                zr = calculate_zone_risk(zone_counts[name], zone["capacity"])
                row[f"{name}_people"] = zone_counts[name]
                row[f"{name}_risk_score"] = zr["risk_score"]
                row[f"{name}_risk_level"] = zr["risk_level"]
            rows.append(row)
            analyzed += 1
            if progress_callback:
                progress_callback(frame_index, min(total, max_frames) if max_frames else total)
            if status_callback and analyzed % 10 == 0:
                status_callback(f"Processed {analyzed} analyzed frames...")

    finally:
        cap.release()
        writer.release()

    if not intermediate.exists() or intermediate.stat().st_size == 0:
        raise RuntimeError("The analysis did not produce a video file.")
    playback_format = _make_browser_friendly_mp4(intermediate, output)
    intermediate.unlink(missing_ok=True)

    return {
        "frames_analyzed": analyzed,
        "peak_count": peak_count,
        "peak_risk": peak_risk,
        "rows": rows,
        "zones": [{"name": z["name"], "capacity": z["capacity"], "peak_people": peak_zone_counts[z["name"]],
                   "peak_risk": calculate_zone_risk(peak_zone_counts[z["name"]], z["capacity"])["risk_score"],
                   "peak_level": calculate_zone_risk(peak_zone_counts[z["name"]], z["capacity"])["risk_level"]}
                  for z in zones],
        "playback_format": playback_format,
    }
