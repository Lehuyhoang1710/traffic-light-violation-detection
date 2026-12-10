<div align="center">

# 🚦 Real-Time Traffic Light Violation Detection & ALPR System

**An End-to-End Intelligent Transportation System (ITS) for Multi-Vehicle Tracking, Red-Light Enforcement, and Vietnamese License Plate Recognition**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11n-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![EasyOCR](https://img.shields.io/badge/ALPR-YOLO%20%2B%20EasyOCR-2EA44F?style=for-the-badge)](https://github.com/JaidedAI/EasyOCR)

[Architecture](#-system-architecture) •
[Key Innovations](#-key-engineering-innovations) •
[Visual Demo](#-visual-output-showcase) •
[Benchmark Results](#-experimental-results--benchmark) •
[Configuration](#-configuration--evidence-schema) •
[Quickstart](#-quickstart)

</div>

---

## 📖 Overview

Urban intersections in Vietnam present unique computer vision challenges: high-density mixed traffic (`car` and `motorbike`), small distant traffic signals prone to frame flicker, and diverse camera perspectives.

This repository implements a modular, real-time **Red-Light Violation Detection & Automated License Plate Recognition (ALPR)** pipeline powered by a fine-tuned **YOLOv11n** detector (`5.4 MB`, **97.5% mAP@0.5**), polygon-based spatial filtering, temporal signal debouncing, and a two-stage license plate OCR engine.

---

## 🏗️ System Architecture

The end-to-end inference pipeline transforms raw intersection video feeds into timestamped violation evidence and decoded plate numbers across 6 core stages:

```mermaid
flowchart TD
    A[🎥 1. Video Ingestion<br/>Traffic Surveillance Camera Feed] --> B[Frame Standardization<br/>640×640 Letterbox + Denoising]
    B --> C[🎯 2-3. ROI Filtering & YOLOv11n Detection<br/>Classes: car, motorbike, green, red, yellow]
    
    C --> D{Traffic Light ROI<br/>Polygon Filter}
    C --> E{Vehicle ROI<br/>Polygon Filter}
    
    D --> F[🚦 4. Temporal Light-State Smoothing<br/>Sliding-Window Consensus ≥ 3 / 5 Frames]
    F -- "RED_LIGHT_ACTIVE = True" --> G[⚠️ 5. Spatial Violation Check<br/>Vehicle Centroid vs. Stop Line]
    E --> G
    
    G -- "New Violation ID" --> H[📸 6. Evidence Capture & Logging<br/>Full-Frame Snapshot + 50px Padded Crop]
    H --> I[🔍 Two-Stage ALPR Engine<br/>Plate Localization + EasyOCR]
    I --> J[(🗂️ Violation Records & Plate Output)]

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style C fill:#0f172a,stroke:#00ffff,color:#fff
    style F fill:#450a0a,stroke:#ef4444,color:#fff
    style G fill:#450a0a,stroke:#f97316,color:#fff
    style I fill:#064e3b,stroke:#10b981,color:#fff
```

---

## 🎯 Key Engineering Innovations

1. **Unified 5-Class Detection & Persistent Tracking (`YOLOv11n`):** Performs single-pass joint detection and object ID tracking across **5 classes** (`car`, `motorbike`, `green`, `red`, `yellow`) using a compact `5.4 MB` weight file (`weights/best_n.pt`) achieving **0.975 mAP@0.5** overall.
2. **Decoupled Dual-Confidence Thresholding:** Applies separate confidence thresholds tailored to object scale: **`0.50`** for distant, small-scale traffic lights (`LIGHT_CONF_THRESHOLD`) to maximize recall, and **`0.60`** for foreground vehicles (`VEHICLE_CONF_THRESHOLD`) to suppress false detections.
3. **Temporal Light-State Smoothing (Anti-Flicker Debouncing):** Eliminates false-positive tickets caused by single-frame signal occlusion or illumination flicker by enforcing a sliding-window consensus requiring **≥ 3 positive detections out of the last 5 frames** (`RED_LIGHT_DETECTION_HISTORY_SIZE = 5`) before arming violation enforcement.
4. **Interactive Polygon ROI & Stop-Line Calibration (`src/roi_selector.py`):** Includes an OpenCV mouse-callback GUI tool allowing operators to calibrate any camera angle in seconds by defining custom polygon enforcement zones (`VEHICLE_DETECT_ROI_POLYGON`, `RED_LIGHT_DETECT_ROI_POLYGON`) and a 2-point stop line (`STOP_LINE_COORDS`).
5. **Deduplicated Evidence Capture & Two-Stage ALPR (`src/violation_with_alpr.py`):** Tracks `CAPTURED_VIOLATIONS` by persistent `track_id` so each offending vehicle is logged once—exporting both an annotated full-scene frame (`id{id}_{date}_full.jpg`) and a `+50px` padded vehicle crop (`id{id}_{date}_crop.jpg`), followed by license plate localization and `EasyOCR` character extraction.
6. **Class-Balanced Bbox-Aware Augmentation (`src/dataset_augmentation.py`):** Solves severe class imbalance on minority traffic signal labels (`green`, `red`, `yellow`) via bounding-box-preserving geometric augmentations (`5x` oversampling on rare classes using horizontal flip, affine corner-projected rotation, contrast/brightness jitter, and Non-Local Means denoising)—boosting signal **mAP@0.5** to **0.974–0.995**.

---

## 📸 Visual Output Showcase & Training Convergence

| Real-Time Red-Light Violation Detection | 100-Epoch Training & Validation Curves |
| :---: | :---: |
| ![Red-Light Violation Detection](assets/demo_violation.jpg) | ![Training Curves](assets/training_curves.png) |
| **Scene Overlay:** Active `RED` signal (`09s` countdown) inside the cyan light ROI, magenta `VEHICLE_ROI` polygon, cyan `Vach Dung` (stop line), and tracked violator (`ID:1 - motorbike`) crossing during red phase. | **Training Stability:** Smooth convergence across `box_loss`, `cls_loss`, and `dfl_loss` over 100 epochs, reaching **97.5% mAP@0.5** and **95.1% Recall** without overfitting. |

---

## 📈 Experimental Results & Benchmark

### Per-Class Detection Evaluation (`YOLOv11n` — 100 Epochs)

Evaluated across all 5 target classes (`car`, `motorbike`, `green`, `red`, `yellow`):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| **`car`** | 0.884 | 0.922 | 0.952 | 0.757 |
| **`motorbike`** | 0.925 | 0.903 | 0.961 | 0.711 |
| **`green` (Traffic Light)** | 0.963 | 0.958 | 0.974 | 0.708 |
| **`red` (Traffic Light)** | 0.957 | 0.972 | 0.991 | 0.716 |
| **`yellow` (Traffic Light)** | 0.927 | 0.976 | 0.995 | 0.793 |
| **All Classes (Overall)** | **0.931** | **0.951** | **0.975** | **0.737** |

### Key Performance Takeaways
* **High Overall Accuracy:** Achieves **93.1% Precision**, **95.1% Recall**, and **97.5% mAP@0.5** (`73.7% mAP@0.5:0.95`) while maintaining a lightweight **`5.4 MB`** model footprint (`weights/best_n.pt`).
* **Strong Signal Recognition:** Traffic light state classes reach **0.974–0.995 mAP@0.5** (`0.991` on `red`), ensuring reliable red-phase triggering even for distant intersection signals.
* **Robust Vehicle Localization:** Both `car` (`0.952 mAP@0.5`) and `motorbike` (`0.961 mAP@0.5`) maintain high detection consistency under dense mixed-traffic conditions.

---

## 📊 Technical Specifications

| Module / Parameter | Configuration | Engineering Rationale |
| :--- | :--- | :--- |
| **Detection Backbone** | Fine-tuned `YOLOv11n` (`5.4 MB`) | High FPS inference with low memory footprint |
| **Input Standardization** | `640 × 640` Letterbox (`RGB(114,114,114)`) | Preserves aspect ratio of small traffic lights |
| **Confidence Thresholds** | Light: `0.50` \| Vehicle: `0.60` | Balances small-object recall vs. vehicle precision |
| **Signal Debouncing** | `3 / 5` frames sliding window | Prevents false triggers from transient occlusion |
| **Stop-Line Margin** | `VIOLATION_THRESHOLD = 20 px` | Avoids false positives for vehicles stopping right on the line |
| **ALPR Pipeline** | Secondary Plate YOLO + `EasyOCR` | Decodes Vietnamese alphanumeric plate formats |

```python
# Class ID Mapping (data.yaml)
CAR_CLASS_ID = 0
MOTORBIKE_CLASS_ID = 1
GREEN_LIGHT_CLASS_ID = 2
RED_LIGHT_CLASS_ID = 3
YELLOW_LIGHT_CLASS_ID = 4

# Core Enforcement Parameters (src/violation_detector.py)
LIGHT_CONF_THRESHOLD = 0.5
VEHICLE_CONF_THRESHOLD = 0.6
VIOLATION_THRESHOLD = 20          # Pixel margin past Y_STOP_LINE
RED_LIGHT_DETECTION_HISTORY_SIZE = 5
RED_LIGHT_MIN_DETECTIONS = 3
CROP_PADDING = 50                 # Pixels around violator bounding box
```

---

## 🔧 Configuration & Evidence Schema

### 1. Camera Geometry Configuration (`configs/roi_config.json`)
Generated automatically by `src/roi_selector.py` to decouple camera perspective from inference logic:

```json
{
  "VEHICLE_DETECT_ROI_POLYGON": [
    [0, 496], [2, 369], [53, 319], [544, 327], [639, 450], [637, 496], [3, 496]
  ],
  "RED_LIGHT_DETECT_ROI_POLYGON": [
    [622, 182], [638, 181], [637, 222], [622, 223], [622, 183]
  ],
  "STOP_LINE_COORDS": [4, 449, 632, 446]
}
```

### 2. Automated Evidence Naming Convention
Each confirmed red-light violation generates two audit-ready artifacts:
* `id{track_id}_{YYYYMMDD}_full.jpg` — Annotated full intersection frame proving the red light state and stop-line crossing simultaneously.
* `id{track_id}_{YYYYMMDD}_crop.jpg` — High-resolution padded crop of the offending vehicle for license plate verification.

---

## 📂 Repository Structure

```text
traffic-light-violation-detection/
├── assets/
│   ├── demo_violation.jpg            # Real-time red-light violation detection output
│   └── training_curves.png           # 100-epoch training & validation convergence curves
├── configs/
│   └── roi_config.json               # Calibrated polygon ROIs & stop-line coordinates
├── src/
│   ├── violation_detector.py         # Core red-light violation tracking & evidence capture
│   ├── violation_with_alpr.py        # Extended pipeline with license plate detection & EasyOCR
│   ├── roi_selector.py               # Interactive OpenCV mouse-callback ROI calibration tool
│   ├── dataset_augmentation.py       # Bbox-preserving augmentation for rare traffic-light classes
│   └── video_preprocessor.py       # Letterbox resizing (640×640) & video denoising utility
├── weights/
│   └── best_n.pt                     # Fine-tuned YOLOv11n model weights (5.4 MB)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Quickstart

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/Lehuyhoang1710/traffic-light-violation-detection.git](https://github.com/Lehuyhoang1710/traffic-light-violation-detection.git)
cd traffic-light-violation-detection
pip install -r requirements.txt
```

### 2. Calibrate Camera ROI & Stop Line (Optional)
Run the interactive calibration GUI on a reference video from any new intersection camera to update `configs/roi_config.json`:
```bash
python src/roi_selector.py
```
* **Controls:** Left-click to place polygon vertices for **Vehicle ROI** and **Red-Light ROI** (press `q` to confirm each polygon), then click **2 points** to define the **Stop Line**.

### 3. Run Violation Detection
```bash
# Mode 1: Core real-time red-light violation detection & evidence capture
python src/violation_detector.py

# Mode 2: Full pipeline with License Plate Detection & EasyOCR
python src/violation_with_alpr.py
```

---

## 🔮 Future Roadmap

* [ ] **Arbitrary-Angle Stop-Line Geometry:** Upgrade horizontal Y-axis threshold checks to vector cross-product line-segment intersection to support steep diagonal camera angles.
* [ ] **Edge Inference Acceleration:** Export `best_n.pt` to **ONNX / TensorRT (FP16)** for multi-stream real-time deployment on NVIDIA Jetson devices.
* [ ] **Multi-Violation Analytics:** Extend trajectory tracking to detect wrong-way driving and illegal lane encroachment within the same polygon ROI framework.