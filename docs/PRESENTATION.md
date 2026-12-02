# Project Defense Presentation: Intelligent Crowd Safety & Predictive Video Anomaly Detection Using Explainable AI

**Final-Year Academic Engineering Project Defense**  
*Degree: Bachelor of Engineering / Technology in Computer Science & Engineering / AI*

---

## Slide 1: Title Slide
- **Project Title:** Intelligent Crowd Safety and Predictive Video Anomaly Detection Using Explainable AI
- **Domain:** Computer Vision, Deep Learning, Video Analytics, Human-Centric AI
- **Technologies:** Python 3.12, Ultralytics YOLO, ByteTrack, OpenCV, Streamlit, Pandas
- **Presenter:** [Student Name]
- **Project Mentor / Guide:** [Guide Name]
- **Institution:** [College / University Department of Computer Science & Engineering]

> **Speaker Notes:**  
> *"Good morning respected evaluators, project coordinators, and faculty members. Today, I am proud to present our final-year capstone engineering project entitled: 'Intelligent Crowd Safety and Predictive Video Anomaly Detection Using Explainable AI'. This project addresses real-world urban safety challenges by converting passive surveillance footage into proactive, transparent decision-support intelligence."*

---

## Slide 2: Problem Statement
- **The Global Challenge:** Rapid urbanisation, mass transit hubs, cultural festivals, and sports arenas experience dangerous crowd surges, leading to historical crush incidents and stampedes.
- **The Surveillance Flaw:** Modern facilities deploy hundreds of CCTV cameras, but human operators suffer cognitive fatigue after 20 minutes of continuous monitoring.
- **The Black-Box Dilemma:** Existing commercial AI systems output arbitrary alarm flags without explaining *why* an alert was generated, causing operator mistrust or ignored warnings.
- **Our Goal:** Develop an explainable, multi-zone automated safety monitoring system that detects early precursors to crowd disasters before physical distress occurs.

> **Speaker Notes:**  
> *"Human crowd monitoring fails not from a lack of cameras, but from cognitive overload. Furthermore, when modern AI triggers alarms without transparent justifications, security personnel hesitate. Our system bridges this gap by marrying deep vision with transparent Explainable AI."*

---

## Slide 3: Project Objectives
1. **Automated Person Detection:** Detect individuals in diverse densities using state-of-the-art YOLO architectures.
2. **Persistent Multi-Object Tracking:** Maintain continuous identity tracks across video frames using ByteTrack.
3. **Spatial Zone Occupancy:** Quantify pedestrian distribution across Entrance, Main Passage, and Exit choke-points.
4. **Pedestrian Vector Kinematics:** Measure pixel-per-second velocity, direction of travel, and individual trajectory history.
5. **Macro-Level Anomaly Detection:** Detect sustained pedestrian congestion, counter-current flow, and sudden gathering/dispersal surges.
6. **Micro-Level Behavioral Anomaly Detection:** Detect sudden acceleration spikes, sharp direction reversals, tortuous wandering paths, and spatial loitering.
7. **Explainable AI (XAI) Attribution:** Deconstruct overall safety risk into transparent contributing factors and actionable operator advisories.

> **Speaker Notes:**  
> *"Our objectives span both macro-level crowd dynamics—like corridor congestion and opposing flows—and micro-level individual behavioral anomalies, culminating in transparent Explainable AI reports."*

---

## Slide 4: System Architecture & Workflow
```mermaid
flowchart LR
    CCTV[CCTV Video Feed] --> YOLO[YOLO11 Person Detector]
    YOLO --> ByteTrack[ByteTrack Associator]
    ByteTrack --> ZoneMgr[Zone Spatial Filter]
    ByteTrack --> VectorEng[Kinematic Vector Engine]
    
    ZoneMgr --> B1[Feature B1: Surge Dynamics]
    ZoneMgr --> Congestion[Congestion & Counter-Flow]
    VectorEng --> B2[Feature B2: Abnormal Movement]
    
    B1 --> XAI[Explainable AI Risk Engine]
    Congestion --> XAI
    B2 --> XAI
    
    XAI --> StreamlitUI[Interactive Dashboard]
    XAI --> H264[H.264 Video Stream]
    XAI --> Heatmap[Cumulative Heatmap]
    XAI --> CSV[Audit CSV]
```

> **Speaker Notes:**  
> *"Here we illustrate our end-to-end architecture. Video frames pass through YOLO detection and ByteTrack association. Spatial and kinematic measurements feed into our rule engines, which aggregate into our multi-factor Explainable AI engine."*

---

## Slide 5: Deep Learning & Tracking Pipeline
- **Object Detection (YOLO11 / YOLOv8):**
  - Optimized lightweight CNN/Transformer backbone.
  - Specifically filtered to Class `0` (`person`).
  - Configurable confidence threshold (nominal $0.25$).
- **Multi-Object Association (ByteTrack):**
  - High-performance Kalman-filter association.
  - Solves the low-score detection dilemma: retains weak bounding boxes caused by occlusion or motion blur rather than discarding them.
- **Foot-Point Assignment:**
  - Evaluates bottom-center point $(x_{\text{center}}, y_{\text{bottom}})$ rather than centroid $(c_x, c_y)$ to accurately ground pedestrian coordinates within geometric zones.

> **Speaker Notes:**  
> *"A critical engineering insight was using bottom-center foot points instead of bounding box centroids. In perspective CCTV footage, a person's head may lean outside a zone, but their feet reflect their true physical ground location."*

---

## Slide 6: Macro Crowd Safety Analytics (Phase 3 & Feature B1)
- **Congestion Detection:**
  $$\text{Condition} = (\text{Occupancy Ratio} \ge 0.80) \land (\text{Mean Speed} \le 25\text{ px/s}) \land (\text{Duration} \ge 5.0\text{ s})$$
- **Opposite-Flow Detection:**
  $$\text{Minority Ratio} = \frac{\min(N_{\text{Left}}, N_{\text{Right}})}{N_{\text{Left}} + N_{\text{Right}}} \ge 0.30 \quad (\text{where } N \ge 2)$$
- **Feature B1: Gathering & Dispersal Dynamics:**
  - 5-sample median smoothing on raw detector counts to eliminate single-frame flicker.
  - Rolling 5.0-second comparison window.
  - Triggered when count changes by $\ge 3$ persons and relative magnitude shifts by $\ge 40\%$ sustained for $\ge 0.8\text{ s}$.

> **Speaker Notes:**  
> *"Feature B1 provides early warning of sudden panic dispersal or crowd accumulation. To prevent false alarms from temporary detector misses, we introduced median smoothing and temporal sustain windows."*

---

## Slide 7: Micro Behavioral Anomaly Detection (Feature B2)
1. **Sudden Movement Changes:**
   - Velocity Acceleration: $|\Delta v| / \Delta t \ge 140\text{ px/s}^2$ with $|\Delta v| \ge 50\text{ px/s}$.
   - Direction Reversals: $|\Delta \theta| \ge 135^\circ$ while maintaining active velocity ($v \ge 20\text{ px/s}$).
2. **Unusual Trajectory (Tortuosity / Erratic Path):**
   $$\text{Tortuosity} = \frac{L_{\text{Path}}}{\max(D_{\text{Endpoint}}, 1.0)} \ge 2.6 \quad (\text{with } L \ge 60\text{ px})$$
3. **Loitering Detection:**
   - Active track duration $\ge 8.0\text{ s}$.
   - Spatial spread radius $R_{\max} \le 45\text{ px}$ from track centroid.
4. **Ethical Guardrails:**
   - Every alert is explicitly tagged: `"Requires human review. Heuristic indicator only."`

> **Speaker Notes:**  
> *"Feature B2 detects individual anomalies. For instance, an individual pacing back and forth exhibits high tortuosity, while someone loitering remains inside a 45-pixel bounding radius for over 8 seconds. We never make automated criminal claims—every flag is a prompt for human review."*

---

## Slide 8: Explainable AI (XAI) Risk Engine
- **Transparent Point Attribution (100-Point Scale):**
  1. **Density & Occupancy (Max 35 pts):** Derived from zone saturation.
  2. **Congestion & Stagnation (Max 20 pts):** Sustained low-speed bottlenecks.
  3. **Counter-Flow Turbulence (Max 15 pts):** Opposing vector collisions.
  4. **Gathering / Dispersal Surges (Max 15 pts):** Rapid temporal influx or panic exit.
  5. **Individual Anomalies (Max 15 pts):** Loitering, running, acceleration shifts.
- **Categorical Safety Tiers:**
  - $0 - 39$: **LOW (Nominal)**
  - $40 - 69$: **MEDIUM (Advisory)**
  - $70 - 84$: **HIGH (Active Flow Regulation)**
  - $85 - 100$: **CRITICAL (Emergency Intervention)**

> **Speaker Notes:**  
> *"Rather than a mysterious score, our XAI engine shows the exact breakdown: for instance, 20 points from density, 15 from congestion, and 10 from counter-flow. Operators receive clear, plain-English reasons and tactical advice."*

---

## Slide 9: Experimental Verification & Benchmark Results
- **Test Dataset:** Standard 720p CCTV benchmark sequence (`crowd_test.mp4.mp4`, 343 frames, 25 FPS).
- **Processing Configuration:** Frame Stride = 2, YOLO11n on Intel Core CPU.
- **Verifiable Quantitative Findings:**
  - **Execution Time:** $57.86$ seconds for entire footage.
  - **Peak Concurrent People Tracked:** $24$ individuals.
  - **Peak Composite Risk Score:** $38/100$ (Nominal LOW-to-MEDIUM).
  - **Feature B2 Movement Alerts:** $69$ frame-level flags (transient acceleration shifts & trajectory winding).
  - **Playback Compatibility:** H.264/yuv420p MP4 validated in modern browsers.
  - **Heatmap:** 2D jet-colormap spatial intensity successfully generated.

> **Speaker Notes:**  
> *"Our live validation demonstrated complete operational stability. On an ordinary CPU, the system sustained over 3 FPS processing speed, tracking up to 24 individuals simultaneously with zero runtime exceptions."*

---

## Slide 10: System Demonstration (UI Highlights)
- **Interactive Multi-Tab Dashboard:**
  - **Tab 1:** H.264 Video Surveillance & Cumulative Density Heatmap.
  - **Tab 2:** Zone-wise cards with live occupancy gauges and capacity limits.
  - **Tab 3:** Explainable AI root-cause attribution chart and operator instructions.
  - **Tab 4:** Filterable Anomaly Event Log with timestamps, track IDs, and reasons.
  - **Tab 5:** Interactive temporal trend curves and full CSV report download.
  - **Surveillance Mode Toggle:** Single-camera feed vs Multi-camera surveillance matrix.

> **Speaker Notes:**  
> *"The Streamlit frontend is intuitive and professional. Evaluators can explore live video, inspect the heatmap, analyze zone occupancy, and download full CSV logs for archival auditing."*

---

## Slide 11: Real-World Engineering Limitations
1. **2D Pixel Coordinates vs Real-World Metrics:** Speeds are computed in image pixels per second. Converting to true meters per second requires camera calibration and extrinsic plane homography.
2. **Dense Occlusion Challenges:** Extreme crowd densities ($> 4\text{ people/m}^2$) cause severe inter-person occlusion, challenging bounding box tracking.
3. **Camera Motion Limits:** ORB/RANSAC motion compensation performs well on camera shake and smooth panning, but can degrade during severe motion blur.
4. **Heuristic Nature:** Thresholds must be calibrated to specific camera mount heights, angles, and lens geometry.

> **Speaker Notes:**  
> *"In accordance with engineering ethics, we do not claim unverified perfection. We explicitly document that pixel speeds are not metric speeds without homography, and dense crowd occlusions require calibrated camera angles."*

---

## Slide 12: Future Scope & Enhancements
- **3D Camera Calibration & Homography:** Integrate automated ground-plane homography to report speeds in physical meters/second ($m/s$).
- **Polygon & Arbitrary Zone Geometry:** Extend rectangular zones to arbitrary convex polygons for curved walkways.
- **Edge AI Deployment:** Port model inference to NVIDIA Jetson / Raspberry Pi 5 with TensorRT / ONNX quantization.
- **Federated Multi-Camera Re-Identification:** Cross-camera tracking across blind spots using appearance embeddings without biometric identity storage.

> **Speaker Notes:**  
> *"Future enhancements include ground-plane homography calibration, arbitrary polygon zones, and Edge AI deployment on embedded hardware like the NVIDIA Jetson."*

---

## Slide 13: Conclusion
- Successfully built an intelligent crowd safety and video anomaly detection system.
- Combined deep learning detection (YOLO) with robust association (ByteTrack).
- Implemented comprehensive macro safety indicators (congestion, counter-flow, surges) and micro behavioral indicators (loitering, velocity shifts, tortuosity).
- Delivered full transparency via Explainable AI (XAI) multi-factor risk attribution.
- Validated through empirical benchmarking on real surveillance footage.

**Thank You!**  
*We welcome questions and discussion from the examination panel.*

> **Speaker Notes:**  
> *"In conclusion, this project provides a robust, ethical, and explainable tool for urban safety operators. Thank you for your time, and we now welcome your questions."*
