# AI-Based Scrap Warehouse Management System (ScrapWMS)

An AI-powered **Scrap Warehouse Management System (ScrapWMS)** developed during a two-month internship under the **Indian Institute of Science (IISc), Bengaluru**.

The project integrates **Computer Vision** with a **Warehouse Management System (WMS)** to automate scrap detection, measurement, inventory management, and warehouse storage operations.

---

# Project Overview

The project consists of two integrated modules:

### 🔹 Computer Vision Pipeline

Automatically detects scrap pieces, measures their dimensions using an ArUco marker for scale calibration, classifies their shapes, and stores the extracted information in a SQLite database.

### 🔹 ScrapWMS

A desktop-based Warehouse Management System developed using **Python** and **PySide6**, providing inventory management, warehouse storage allocation, dashboard analytics, and movement tracking.

---

# System Workflow

```text
Live Camera Capture
        ↓
ArUco Marker Detection
        ↓
Scale Calibration
        ↓
Perspective Correction
        ↓
Lighting Normalization (CLAHE)
        ↓
HSV Segmentation
        ↓
Morphological Cleaning
        ↓
Contour Detection
        ↓
Shape Classification
        ↓
Measurement Extraction
        ↓
SQLite Database
        ↓
Inventory Management
        ↓
Storage Assignment
        ↓
Warehouse Tracking
```

---

# Features

## Computer Vision

- Live camera capture
- ArUco marker-based scale calibration
- Perspective correction
- Lighting normalization using CLAHE
- HSV-based segmentation
- Morphological filtering
- Shape detection and classification
- Area and perimeter calculation
- Side length extraction
- Automatic batch processing
- Annotated output generation
- JSON generation
- SQLite database integration

---

## Inventory Management

- Inventory dashboard
- Search inventory
- Scrap image preview
- Piece details viewer
- Batch information
- Shape information
- Area measurement display
- Inventory status management

---

## Warehouse Management

- Rack–Shelf–Bin warehouse structure
- Storage location management
- Assign scrap to storage locations
- Automatic inventory status updates
- Storage occupancy tracking
- Movement history logging
- Warehouse visualization

---

## Dashboard

- Total scrap pieces
- Available inventory
- Total batches
- Shape statistics

---

# Technology Stack

### Programming Language

- Python

### Computer Vision

- OpenCV
- NumPy

### Desktop Application

- PySide6 (Qt Widgets)

### Database

- SQLite

### Image Processing

- ArUco Marker Detection
- Perspective Transformation
- CLAHE
- HSV Segmentation
- Contour Analysis

---

# Project Structure

```text
IISC_PROJECT/
│
├── app.py
├── pipeline.py
├── database.py
├── scrap_detector.py
├── perspective_correction.py
├── marker_detector.py
├── semantic_database.py
├── rebuild_batches.py
├── migrate_json_to_sqlite.py
│
├── scrap_wms/
│   ├── main.py
│   ├── config.py
│   ├── theme.py
│   ├── database/
│   ├── services/
│   ├── ui/
│   └── assets/
│
├── output/
├── temp_captures/
├── screenshot/
├── README.md
└── requirements.txt
```

---

# Installation

Clone the repository

```bash
git clone <repository-url>
```

Navigate to the project

```bash
cd IISC_PROJECT
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Computer Vision Pipeline

```bash
python app.py
```

---

# Running ScrapWMS

```bash
cd scrap_wms
python main.py
```

---

# Screenshots

## Computer Vision Pipeline

![Computer Vision](screenshot/Computer%20Vision.png)

---

## Dashboard

![Dashboard](screenshot/Dashboard.jpeg)

---

## Inventory Management

![Inventory](screenshot/inventory.jpeg)

---

## Storage Management

![Storage](screenshot/storage.jpeg)

---

# Database

The application uses **SQLite** to store:

- Batch information
- Scrap measurements
- Shape data
- Semantic information
- Inventory records
- Storage locations
- Storage assignments
- Movement history

---

# Current Functionalities

- ✅ Computer vision-based scrap detection
- ✅ Automatic measurement extraction
- ✅ Shape classification
- ✅ SQLite database integration
- ✅ Inventory Management System
- ✅ Dashboard analytics
- ✅ Rack–Shelf–Bin storage management
- ✅ Storage assignment workflow
- ✅ Image preview
- ✅ Movement logging
- ✅ Batch management

---

# Future Enhancements

- Move scrap between storage locations
- Scrap dispatch workflow
- QR/Barcode integration
- Warehouse analytics dashboard
- Advanced inventory filtering
- Mobile/Web interface
- AI-assisted scrap recommendation system

---

# Developed During

This project was developed during a **two-month internship under the Indian Institute of Science (IISc), Bengaluru**, focusing on AI-driven computer vision and software development.

---

# Author

**Sakshi Chowdhary**

B.Tech – Artificial Intelligence & Machine Learning  
Dayananda Sagar University

---

