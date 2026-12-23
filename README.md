# Self-Driving Car Lane Detection & Obstacle Avoidance (Hybrid CV + Deep Learning)

**Bachelor of Technology Final Year Project**  
**Department of Computer Science & Engineering**  
**KCC Institute of Technology and Management, Greater Noida**  
**Affiliated to Dr. A.P.J. Abdul Kalam Technical University (AKTU), Lucknow**

### Project Team:
1. **Ajay Kumar** (Roll No: 2304920100016)
2. **Anuj Gupta** (Roll No: 2304920100038)
3. **Ankit Kumar Shahani** (Roll No: 2304920100033)

**Project Guide:** Dr. Balak Ram, Assistant Professor, Department of CSE

---

## 🚗 Overview
A CPU-only, advisory driver-assistance (ADAS) prototype. It must not be used to control a vehicle. It performs:
1. **Classical Computer Vision Lane Detection**: Gaussian Smoothing (5x5) -> Canny Edge Detection (50, 150) -> Trapezoidal Region of Interest (ROI) Masking -> Probabilistic Hough Line Transform (`HoughLinesP`).
2. **Deep Learning Obstacle Detection**: YOLOv8 Nano (`yolov8n.pt`, ~6MB) pretrained on COCO, keeping six classes (person, bicycle, car, motorcycle, bus, truck).
3. **Monocular Metric Distance Estimation**: Class-aware physical scale combined with road ground-plane horizon projection to estimate distance in meters. The camera values are assumed, not calibrated, and the estimates have not been checked against measured distances.
4. **Obstacle Avoidance & Collision Warning**: Dynamic travel corridor monitoring with real-time hazard severity (`SAFE`, `SLOW DOWN`, `BRAKE`).
5. **Navigation Advisory**: Steering, lane-change and emergency-stop arrows. It does not check whether the next lane is free.

---

## 📁 Project Structure
```text
├── config.py             # Global hyperparameters, camera calibration, thresholds & colors
├── utils.py              # Metric distance estimation, collision risk assessment, FPS, drawing utilities
├── lane_detection.py     # Classical CV pipeline (Canny + ROI + HoughLinesP + Corridor overlay)
├── object_detection.py   # YOLOv8 Nano inference and bounding box extraction
├── obstacle_avoidance.py # Driving corridor evaluation and hazard warning overlays
├── navigation.py         # ADAS navigation decisions and HUD trajectory guidance
├── main.py               # Main real-time pipeline execution loop
├── test_distance.py      # Unit test & validation for distance estimation
└── requirements.txt      # Python dependencies
```

---

## ⚡ Setup & Execution

### 1. Install Dependencies
The pinned versions match the paper. Use Python 3.13:
```bash
pip install -r requirements.txt
```

### 2. Verify Distance Estimation Algorithm
```bash
python test_distance.py
```

### 3. Run Pipeline on Video
```bash
# Test videos are not included. Pass the path to your own file:
python main.py test_video/test_video.mp4
```

### 4. Run Pipeline on Live Webcam
```bash
python main.py 0
```

### ⌨️ Keyboard Controls During Video Playback
- Press `q` : Exit pipeline cleanly and close all OpenCV windows.
- Press `p` : Pause / Resume video playback.
- Press `s` : Save high-resolution annotated screenshot (`adas_screenshot.jpg`).

---

## 📏 Monocular Distance Estimation Formula
$$d = \alpha \left(\frac{f \cdot H_{real}}{h_{box}}\right) + (1 - \alpha) \left(\frac{H_{cam} \cdot f}{y_{bottom} - y_{horizon}}\right)$$
- $f$: Camera focal length in pixels ($820\text{ px}$)
- $H_{real}$: Physical height of detected obstacle class (e.g., $1.52\text{ m}$ for car, $3.0\text{ m}$ for truck, $1.7\text{ m}$ for pedestrian)
- $h_{box}$: Detected bounding box pixel height
- $H_{cam}$: Camera mounting height above ground ($1.25\text{ m}$)
- $y_{bottom} - y_{horizon}$: Distance from ground contact point to road horizon
