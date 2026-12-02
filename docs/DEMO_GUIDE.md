# Final-Year Engineering Project Demonstration & Viva Guide

## Project Title
**Intelligent Crowd Safety & Predictive Video Anomaly Detection Using Explainable AI**

---

## 🎯 Demonstration Objective
This guide provides an end-to-end, foolproof demonstration procedure for academic evaluators, project guides, and external examiners during final-year project viva/defense examinations.

---

## ⏱️ Quick 7-Minute Demonstration Script

| Time | Action | Screen/Feature to Highlight | Key Dialogue / Talking Point |
| :--- | :--- | :--- | :--- |
| **0:00 - 1:00** | Open Dashboard & Architecture | Home Page & Sidebar Controls | *"Good morning, examiners. Today we present our intelligent crowd safety and video anomaly detection system using deep vision and Explainable AI."* |
| **1:00 - 2:00** | Video Ingestion & Zone Layout | Quick Demo Load & Zone Sliders | *"We load a 720p CCTV feed. In the sidebar, we define three critical transit zones: Entrance, Main Passage, and Exit, each with a calibrated capacity."* |
| **2:00 - 3:30** | Run Pipeline & Video Playback | Click 'Run Analysis' $\rightarrow$ Tab 1 Video | *"The pipeline executes YOLO11 person detection coupled with ByteTrack Kalman tracking. The annotated video displays real-time track IDs, foot points, movement vectors, and trajectory trails."* |
| **3:30 - 4:30** | Movement Heatmap & Zone Status | Tab 1 Heatmap $\rightarrow$ Tab 2 Zones | *"Notice the cumulative spatial heatmap highlighting pedestrian concentration. In Tab 2, each zone tracks individual occupancy, density ratios, and local risk levels."* |
| **4:30 - 5:30** | Explainable AI (XAI) Breakdown | Tab 3 Explainable AI | *"Crucially, our system does not rely on opaque black-box outputs. Our Explainable AI engine decomposes the risk score into density, stagnation, counter-flow, surge, and individual anomalies, offering plain-English operator guidance."* |
| **5:30 - 6:30** | Anomaly Log & B2 Behaviors | Tab 4 Incident Log | *"Tab 4 shows Feature B2 in action: detecting abrupt speed spikes, sharp heading reversals, winding trajectories (tortuosity), and localized loitering with clear human-review tags."* |
| **6:30 - 7:00** | Analytics & CSV Download | Tab 5 Line Charts & CSV | *"Finally, operators can inspect velocity and density trends over time and export comprehensive frame-by-frame audit reports in CSV format."* |

---

## 🛠️ Step-by-Step Execution Sequence

### Step 1: Launch the System
Open PowerShell in the project directory and execute:
```powershell
cd "c:\Users\apman\OneDrive\old version of project\crowd_safety_source-1"
.\.venv\Scripts\streamlit.exe run app.py
```
*The browser opens automatically at `http://localhost:8501`.*

### Step 2: Configure Parameters in Sidebar
1. Ensure **Surveillance Mode** is set to `Single CCTV Feed`.
2. Under **Vision & Tracking Model**, select `yolo11n.pt` with Confidence `0.25` and Frame Stride `2` (ideal for responsive CPU execution).
3. Under **Camera Mode**, choose `Fixed CCTV Camera`.
4. Review the three monitoring zones (Entrance: 0–33%, Main passage: 33–67%, Exit: 67–100%).

### Step 3: Load Footage
Click the **"Use Sample Video (crowd_test.mp4)"** button in the dashboard. The system automatically links the benchmark test video `crowd_test.mp4.mp4`.

### Step 4: Run Analysis
Click the primary button: **🚀 Run Crowd Safety & Anomaly Analysis**.
- Point out the real-time progress bar and frame counter to examiners.
- Within ~55 seconds (on CPU), the analysis completes and the four KPI cards appear at the top:
  - **Peak Crowd Density:** 24 People
  - **Peak Composite Risk:** 38/100 (LOW-MEDIUM)
  - **Total Safety Alerts:** 69 Movement Flags
  - **Processing Throughput:** ~3.0 FPS on standard CPU

### Step 5: Tour the Deep-Dive Tabs
1. **Tab 1: 🎥 Video & Heatmap**:
   - Play the annotated video in the browser to showcase bounding boxes, IDs, foot points, and directional arrows.
   - Point out the high-density zones on the cumulative movement heatmap.
2. **Tab 2: 📍 Zone Safety & Occupancy**:
   - Review the three zone cards (Entrance, Main passage, Exit).
   - Show how each zone tracks occupancy and alerts.
3. **Tab 3: 🧠 Explainable AI (XAI)**:
   - Highlight the **Factor Attribution Bar Chart** attributing risk points.
   - Show the **Root Cause Reasons** and **Recommended Operator Actions**.
4. **Tab 4: 🚨 Anomaly & Alert Log**:
   - Filter by `sudden_movement_change`, `unusual_trajectory`, or `loitering`.
   - Explain that every alert has a timestamp, zone, track ID, and explicit `"Requires human review"` tag.
5. **Tab 5: 📈 Temporal Analytics & CSV**:
   - Show the interactive density and velocity graphs.
   - Click **Download Full Analysis CSV Report** to demonstrate auditability.
6. **Sidebar Switch to Multi-Camera Mode**:
   - Demonstrate the ability to ingest multiple CCTV streams and generate a cross-camera summary table.

---

## 🎓 Frequently Asked Viva Questions & Model Answers

### Q1: Why did you choose YOLO and ByteTrack over classical optical flow (e.g., Lucas-Kanade)?
**Answer:**  
*"Classical optical flow estimates pixel displacement without semantic object context, making it vulnerable to background movement, illumination changes, and shadows. By utilizing YOLO for deep semantic person detection and ByteTrack for Kalman-filter association, our system tracks individual humans as distinct agents, maintains IDs across partial occlusions, and extracts structured foot-point trajectories for spatial analytics."*

### Q2: Is your risk score an AI machine learning prediction or a heuristic?
**Answer:**  
*"We are completely transparent that our risk engine is a multi-factor rule-based heuristic indicator, not an opaque black-box machine learning regressor. In critical safety domains, machine learning models without ground-truth incident datasets risk hallucinating or overfitting. Our Explainable AI approach decomposes risk into verifiable, physical parameters (occupancy percentage, congestion duration, flow contradiction ratio, gathering dynamics, and velocity anomalies), ensuring that human security operators understand exactly why a risk score was escalated."*

### Q3: How do you handle privacy and ethical compliance?
**Answer:**  
*"Our system strictly adheres to privacy-by-design principles. We do not incorporate facial recognition, biometric identity extraction, or person re-identification across different days. Detected individuals are represented solely by temporary bounding boxes and transient tracking IDs that expire when they exit the field of view."*

### Q4: Why are speeds measured in pixels per second rather than meters per second?
**Answer:**  
*"A 2D surveillance camera maps a 3D physical world onto a 2D image plane via perspective projection. Without camera calibration (intrinsic focal lengths and extrinsic tilt/elevation angles) or planar homography matrices, treating image pixels as physical meters introduces severe non-linear distortion. Therefore, our system accurately measures pixel-per-second image coordinate speed and clearly documents camera calibration as the necessary step for metric conversion."*

### Q5: How does the system handle moving or vibrating CCTV cameras?
**Answer:**  
*"For moving cameras (such as PTZ or pole-mounted cameras subject to wind vibration), we provide a Moving Camera mode utilizing ORB feature detection and RANSAC partial affine estimation. It calculates inter-frame background transformation matrices to subtract camera ego-motion before computing person velocities."*
