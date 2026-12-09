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
[Configuration](#-configuration--evidence-schema) •
[Quickstart](#-quickstart)

</div>

---

## 📖 Overview

Urban intersections in Vietnam present unique computer vision challenges: high-density mixed traffic (cars and motorbikes), small distant traffic signals prone to frame flicker, and diverse camera perspectives. 

This repository implements a modular, real-time **Red-Light Violation Detection & Automated License Plate Recognition (ALPR)** pipeline powered by a fine-tuned **YOLOv11n** detector (`5.4 MB`), polygon-based spatial filtering, temporal signal debouncing, and a two-stage license plate OCR engine.

---

## 🏗️ System Architecture

The end-to-end inference pipeline transforms raw intersection video feeds into timestamped violation evidence and decoded plate numbers:

```mermaid
flowchart TD
    A[🎥 Raw Intersection Video Feed] --> B[Frame Standardization<br/>640×640 Letterbox + Denoising]
    B --> C[YOLOv11n Multi-Object Detector & Tracker<br/>Classes: car, motorbike, green, red, yellow]
    
    C --> D{Traffic Light ROI<br/>Polygon Filter}
    C --> E{Vehicle ROI<br/>Polygon Filter}
    
    D --> F[Temporal Sliding-Window Smoothing<br/>Consensus ≥ 3 / 5 Frames]
    F -- "RED_LIGHT_ACTIVE = True" --> G[Spatial Violation Trigger<br/>Centroid Y < Y_stop - 20px]
    E --> G
    
    G -- "New Violation ID" --> H[📸 Automated Evidence Capture<br/>Full-Frame Snapshot + 50px Padded Crop]
    H --> I[🔍 Two-Stage ALPR Engine<br/>Plate Localization + EasyOCR]
    I --> J[(🗂️ Violation Logs & Plate Output)]

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style C fill:#0f172a,stroke:#00ffff,color:#fff
    style F fill:#450a0a,stroke:#ef4444,color:#fff
    style G fill:#450a0a,stroke:#f97316,color:#fff
    style I fill:#064e3b,stroke:#10b981,color:#fff