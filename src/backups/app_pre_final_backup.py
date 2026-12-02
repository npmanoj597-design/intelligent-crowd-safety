import tempfile
from pathlib import Path
import streamlit as st
import pandas as pd
from src.video_processor import process_video

st.set_page_config(page_title="Intelligent Crowd Safety", page_icon="👥", layout="wide")
st.title("Intelligent Crowd Safety & Video Anomaly Detection")
st.caption("Phase 2 prototype • Person detection, tracking, fixed-camera zone counting and heuristic risk indicators")

with st.sidebar:
    st.header("Model settings")
    model_name = st.selectbox("YOLO model", ["yolo11n.pt", "yolov8n.pt"], index=0)
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
    process_every = st.slider("Process every Nth frame", 1, 5, 1)
    max_frames = st.number_input("Maximum frames (0 = all)", min_value=0, value=600, step=100)
    st.info("The first run downloads the selected pretrained model. GPU is optional; CPU processing may be slower.")

    st.header("Fixed CCTV monitoring zones")
    st.caption("Coordinates are percentages of the video frame. Adjust them to cover the real entrance, passage and exit areas.")
    zone_specs = []
    defaults = [
        ("Entrance", 0, 0, 33, 100, 15),
        ("Main passage", 33, 0, 67, 100, 20),
        ("Exit", 67, 0, 100, 100, 15),
    ]
    for name, dx1, dy1, dx2, dy2, cap in defaults:
        with st.expander(f"{name} zone", expanded=(name == "Entrance")):
            enabled = st.checkbox(f"Enable {name}", value=True, key=f"enable_{name}")
            x1 = st.slider("Left (%)", 0, 100, dx1, key=f"x1_{name}")
            y1 = st.slider("Top (%)", 0, 100, dy1, key=f"y1_{name}")
            x2 = st.slider("Right (%)", 0, 100, dx2, key=f"x2_{name}")
            y2 = st.slider("Bottom (%)", 0, 100, dy2, key=f"y2_{name}")
            capacity = st.number_input("Demo capacity (people)", min_value=1, max_value=500, value=cap, key=f"cap_{name}")
            if enabled:
                zone_specs.append({"name": name, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "capacity": int(capacity)})

uploaded = st.file_uploader("Upload a CCTV/video clip", type=["mp4", "avi", "mov", "mkv"])
st.warning("All risk values are configurable demonstration heuristics, not certified crowd-safety thresholds or trained incident predictions. Validate zone boundaries and capacities for each camera.")

if uploaded:
    if st.button("Analyze video", type="primary"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            input_path = tmp.name
        output_path = str(Path("outputs") / f"annotated_{Path(uploaded.name).stem}.mp4")
        Path("outputs").mkdir(exist_ok=True)
        status = st.empty()
        progress = st.progress(0)
        try:
            result = process_video(
                input_path=input_path,
                output_path=output_path,
                model_name=model_name,
                confidence=confidence,
                process_every=int(process_every),
                max_frames=int(max_frames),
                zone_specs=zone_specs,
                progress_callback=lambda current, total: progress.progress(min(current / max(total, 1), 1.0)),
                status_callback=status.write,
            )
            st.success("Analysis complete.")
            st.caption(f"Video output: {result['playback_format']}")
            st.video(output_path)
            c1, c2, c3 = st.columns(3)
            c1.metric("Frames analyzed", result["frames_analyzed"])
            c2.metric("Peak people tracked", result["peak_count"])
            c3.metric("Peak baseline risk", f'{result["peak_risk"]}/100')

            if result["zones"]:
                st.subheader("Zone-wise crowd status")
                cols = st.columns(len(result["zones"]))
                for col, zone in zip(cols, result["zones"]):
                    col.metric(f"{zone['name']} peak people", zone["peak_people"])
                    col.metric("Peak zone risk", f"{zone['peak_risk']}/100", zone["peak_level"])
                    col.caption(f"Configured demo capacity: {zone['capacity']}")
            else:
                st.info("No monitoring zones are enabled. Enable at least one zone in the sidebar to see zone-wise analysis.")

            st.subheader("Frame-by-frame indicators")
            df = pd.DataFrame(result["rows"])
            if not df.empty:
                chart_cols = ["people_count", "risk_score"]
                st.line_chart(df.set_index("timestamp_sec")[chart_cols])
                st.dataframe(df, use_container_width=True)
                st.download_button("Download analysis CSV", df.to_csv(index=False), "crowd_analysis_phase2.csv", "text/csv")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.exception(exc)
        finally:
            Path(input_path).unlink(missing_ok=True)
else:
    st.markdown("""
    ### Phase 2 workflow
    1. Upload a fixed-camera CCTV clip.
    2. Configure Entrance, Main passage and Exit zones in the sidebar using frame percentages.
    3. Set a demonstration capacity for each zone.
    4. Analyze the video and inspect annotated zones, per-zone counts, risk indicators and CSV export.

    **How zone counting works:** a detected person's bottom-centre point (approximately the feet position) is assigned to the first zone containing it. Avoid overlapping zones for this initial version.

    **Privacy:** Use footage you are authorized to process. This prototype does not identify people or perform face recognition.
    """)
