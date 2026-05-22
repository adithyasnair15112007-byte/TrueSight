# TrueSight — AI-Powered CCTV Attendance System

A smart CCTV-based automated attendance system using facial recognition.  
Built with **OpenCV**, **PyQt5**, and **SQLite**.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN-green)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-orange)

---

## Features

- 🎥 **Live Camera Feed** with CCTV-style HUD overlay
- 🔍 **Real-time Face Detection** using DNN (Caffe SSD)
- 🧠 **Face Recognition** using LBPH
- 👤 **User Registration** — capture face samples through the GUI
- 📋 **Automatic Attendance Logging** with duplicate prevention (30-min window)
- 📊 **Dashboard Stats** — registered users, today's count, live detections
- 📥 **CSV Export** for attendance records
- 🎨 **Modern Dark Theme** resembling a security monitoring dashboard

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python main.py
```

### 3. Usage

1. Click **Start Camera** to begin the live feed
2. Click **Register Face** to register a new person (enter name → capture 30 samples)
3. Click **Start Attendance** to begin automatic attendance tracking
4. Recognized faces are logged in the attendance table
5. Click **Export CSV** to save attendance records

---

## Project Structure

```
truesight/
├── main.py                # Application entry point
├── gui.py                 # PyQt5 dark-themed dashboard
├── face_engine.py         # DNN face detection + LBPH recognition
├── camera_manager.py      # QThread-based video capture
├── database_manager.py    # SQLite database operations
├── requirements.txt       # Python dependencies
├── models/                # DNN model weights
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── dataset/               # Face samples (auto-created)
└── trainer/               # Trained recognition model (auto-created)
```

---

## Tech Stack

| Component        | Technology                          |
|-----------------|-------------------------------------|
| GUI             | PyQt5 (Fusion style, dark theme)   |
| Face Detection  | OpenCV DNN (Caffe SSD)             |
| Face Recognition| LBPH (Local Binary Pattern Histograms) |
| Database        | SQLite3                             |
| Video Capture   | OpenCV + QThread                   |
