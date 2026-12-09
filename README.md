# Real-Time Traffic Light Violation Detection & ALPR System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-green)

An end-to-end Intelligent Transportation System (ITS) pipeline for **real-time red-light violation detection**, **multi-object vehicle tracking**, and **Automated License Plate Recognition (ALPR)** tailored for Vietnamese urban traffic intersections.

![Violation Detection Demo](assets/demo_violation.jpg)

---

## 🎯 Key Engineering Features

* **Multi-Class Detection & Persistent Tracking (`YOLOv11`):** Simultaneously detects and tracks 5 traffic classes (`car`, `motorbike`, `green`, `red`, `yellow`) with real-time ID persistence across frames.
* **Interactive Polygon ROI & Stop-Line Calibration (`src/roi_selector.py`):** Provides an OpenCV mouse-callback GUI to define custom polygon zones (`VEHICLE_DETECT_ROI`, `RED_LIGHT_DETECT_ROI`) and a 2-point stop line (`STOP_LINE_COORDS`), serializing coordinates cleanly into `configs/roi_config.json`.
* **Temporal Light-State Smoothing:** Prevents false-positive violation triggers caused by single-frame flicker or occlusion by requiring a sliding-window consensus (`>= 3` positive detections out of the last `5` frames) before activating red-light enforcement.
* **Automated Violation Evidence Capture & ALPR (`src/violation_with_alpr.py`):**
  * Triggers violation alerts only when a tracked vehicle's centroid enters the detection polygon and crosses `Y_STOP_LINE` beyond a configurable pixel margin during an active red light.
  * Automatically saves both a padded vehicle crop and an annotated full-frame evidence snapshot, then runs a secondary license plate detector + `EasyOCR` pipeline to extract Vietnamese plate numbers.
* **Class-Balanced Data Augmentation (`src/dataset_augmentation.py`):** Addresses class imbalance on small traffic light classes (`green`, `red`, `yellow`) using bounding-box-aware geometric transformations (horizontal flip, affine rotation, brightness/contrast jitter) and Non-Local Means denoising.

---

## 📂 Repository Structure

```text
traffic-light-violation-detection/
├── assets/
│   └── demo_violation.jpg            # Sample red-light violation detection output
├── configs/
│   └── roi_config.json               # Calibrated polygon ROIs & stop-line coordinates
├── src/
│   ├── violation_detector.py         # Core red-light violation tracking & evidence capture
│   ├── violation_with_alpr.py        # Extended pipeline with license plate detection & EasyOCR
│   ├── roi_selector.py               # Interactive OpenCV tool for drawing ROIs & stop lines
│   ├── dataset_augmentation.py       # Bbox-preserving augmentation for rare traffic-light classes
│   └── video_preprocessor.py         # Letterbox resizing (640x640) & video denoising utility
├── weights/
│   └── best_n.pt                     # Fine-tuned YOLOv11n model weights (vehicles & signals)
├── .gitignore
├── requirements.txt
└── README.md