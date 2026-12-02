# Intelligent Crowd Safety & Predictive Video Anomaly Detection Using Explainable AI

**Academic Final-Year Engineering Capstone Project**  
*Computer Vision • Deep Learning • Behavioral Video Anomaly Detection • Explainable AI (XAI) Decision Support*

---

## 📌 Project Overview

Urban public venues, transportation terminals, and event arenas require vigilant crowd monitoring to mitigate hazardous bottlenecks, stampede dynamics, and anomalous behavioral disturbances. This project delivers an automated, intelligent CCTV video analytics pipeline capable of:
1. Detecting pedestrians in real-time using deep learning (Ultralytics YOLO11 / YOLOv8).
2. Associating individual trajectories across video frames with Kalman-filter tracking (ByteTrack).
3. Analyzing spatial occupancy across multi-zone walkway layouts (Entrance, Main Passage, Exit).
4. Quantifying pedestrian movement vectors (pixel-per-second velocity, 8-directional heading classification, and trajectory trails).
5. Detecting sustained pedestrian congestion (high occupancy + slow velocity).
6. Detecting hazardous opposite-flow counter-currents along transit corridors.
7. Identifying sudden crowd gathering and panic dispersal surges (Feature B1 with rolling-window median smoothing).
8. Detecting localized behavioral anomalies (Feature B2: sudden acceleration spikes, sharp direction reversals, erratic winding paths, and spatial loitering).
9. Providing transparent **Explainable AI (XAI)** multi-factor risk attribution with actionable security operator advisories.
10. Generating cumulative 2D spatial density heatmaps and browser-compatible H.264 annotated video streams.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    VideoInput["CCTV Video Stream (MP4/AVI)"] --> FrameExtraction["Frame Decoupling & Stride Controller"]
    FrameExtraction --> CamMotion{"Camera Mode"}
    CamMotion -->|"Moving Camera"| ORB["ORB Feature Matching & RANSAC Affine Transform"]
    CamMotion -->|"Fixed Camera"| DirectFrame["Image Coordinates"]
    ORB --> Detect["YOLO Person Detection (Class 0: Person)"]
    DirectFrame --> Detect
    Detect --> Tracker["ByteTrack Multi-Object Association"]
    Tracker --> FootPoint["Foot-Point & Centroid Extraction"]
    Tracker --> Trajectory["Trajectory History & Vector Analysis"]
    
    FootPoint --> ZoneMgr["Zone Manager (Entrance, Passage, Exit)"]
    Trajectory --> AnomalyB2["Feature B2: Movement Anomaly Detectors"]
    ZoneMgr --> Congestion["Congestion & Opposite Flow Detection"]
    ZoneMgr --> SurgeB1["Feature B1: Gathering & Dispersal Filter"]
    
    Congestion --> XAIEngine["Explainable AI (XAI) Risk Engine"]
    SurgeB1 --> XAIEngine
    AnomalyB2 --> XAIEngine
    
    XAIEngine --> AnnotatedVideo["H.264 Annotated Video Playback"]
    XAIEngine --> Heatmap["Cumulative Movement Density Heatmap"]
    XAIEngine --> Dashboard["Streamlit Interactive Decision-Support Dashboard"]
    XAIEngine --> CSVReport["Comprehensive Frame-by-Frame CSV Report"]
```

---

## 🚀 Setup & Execution Guide (Windows 11 PowerShell)

### Prerequisites
- **Operating System:** Windows 11 (or Windows 10)
- **Python Version:** Python 3.12 (Recommended: Python 3.12.10)
- **Hardware:** Standard Multi-core CPU (Intel i5/i7 or AMD Ryzen); optional CUDA-enabled GPU.

### 1. Clone or Open Project Directory
```powershell
cd "c:\Users\apman\OneDrive\old version of project\crowd_safety_source-1"
```

### 2. Virtual Environment Setup
If recreating or initializing a clean environment:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
*The web interface will open automatically in your browser at `http://localhost:8501`.*

---

## 💻 Repository Structure

```text
crowd_safety_source/
├── app.py                     # Streamlit multi-tab visual analytics dashboard
├── requirements.txt           # Verified Python 3.12 dependencies
├── README.md                  # Project overview and instructions
├── crowd_test.mp4.mp4         # Benchmark surveillance test footage (1280x720, 25 FPS)
├── yolo11n.pt                 # YOLO11 nano model weights
├── yolov8n.pt                 # YOLOv8 nano model weights
├── src/
│   ├── __init__.py
│   ├── video_processor.py     # Core computer vision & anomaly detection engine
│   ├── risk_engine.py         # Multi-factor Explainable AI risk attribution
│   ├── zone_manager.py        # Coordinate conversion & foot-point assignment
│   ├── zone_risk.py           # Multi-factor zone safety scoring
│   └── backups/               # Verified baseline source backups
├── docs/
│   ├── PROJECT_REPORT.md      # Comprehensive 19-chapter academic final report
│   ├── PRESENTATION.md        # Defense slide deck script and slide outlines
│   └── DEMO_GUIDE.md          # Viva examiner demonstration script
└── outputs/                   # Generated annotated videos, heatmaps, and CSV reports
```

---

## 🔬 Core Algorithms & Heuristic Thresholds

| Analytical Module | Logic & Heuristic Criteria | Explainable Alert Output |
| :--- | :--- | :--- |
| **Congestion Detection** | Occupancy $\ge 80\%$, Mean Velocity $\le 25\text{ px/s}$, Duration $\ge 5.0\text{ s}$ | `congestion` (Sustained walkway bottleneck) |
| **Opposite Flow** | Bi-directional flow where minority opposing ratio $\ge 30\%$ with $\ge 2$ opposing persons | `opposite_flow` (Transit counter-current) |
| **Feature B1: Gathering** | Median-smoothed count change $\ge +3$ persons and $\ge +40\%$ within $5.0\text{ s}$ | `sudden_gathering` (Rapid crowd influx) |
| **Feature B1: Dispersal** | Median-smoothed count change $\ge -3$ persons and $\ge -40\%$ within $5.0\text{ s}$ | `sudden_dispersal` (Rapid crowd evacuation) |
| **Feature B2: Velocity Spike** | Acceleration $|\Delta v| / \Delta t \ge 140\text{ px/s}^2$ and $|\Delta v| \ge 50\text{ px/s}$ | `sudden_movement_change` (Abrupt speed shift) |
| **Feature B2: Reversal** | Heading angle delta $|\Delta \theta| \ge 135^\circ$ while $v \ge 20\text{ px/s}$ | `sudden_movement_change` (Sharp reversal) |
| **Feature B2: Trajectory** | Path Length / Displacement ratio $\ge 2.6$ over $\ge 12$ tracking frames | `unusual_trajectory` (Erratic wandering) |
| **Feature B2: Loitering** | Track persistence $\ge 8.0\text{ s}$ confined within radius $\le 45\text{ px}$ | `loitering` (Prolonged dwell time) |
| **Explainable AI (XAI)** | Transparent score aggregation: Density (35) + Congestion (20) + Flow (15) + Surge (15) + Anomalies (15) | Categorical tier (LOW, MED, HIGH, CRITICAL) + Action |

---

## ⚖️ Academic Integrity & Ethical Disclaimers

1. **Decision Support Nature**: All risk scores, anomaly flags, and level categorizations are transparent heuristic approximations intended for human verification. They do not constitute an automated life-safety certificate or legal emergency declaration.
2. **Privacy Preservation**: The system operates purely on geometric bounding boxes and centroid tracking. No facial recognition, demographic classification, or personal identification is implemented or supported.
3. **2D Coordinate Limitation**: Speed and distance calculations are expressed in pixel coordinates ($px/s$). Calibration and homography matrix computation are required to map pixel measurements to real-world metric units ($m/s$).

## Live project Link = https://intelligent-crowd-safety-mijsucikm9fedyjjensxuq.streamlit.app/
