<div align="center">

# TruckScan — Edge AI ANPR & IoT Smart Gate

**Real-time Indonesian license plate recognition and fail-safe automated barrier control running natively on Raspberry Pi 4.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi%204-Embedded%20Linux-C51A4A?style=for-the-badge&logo=raspberry-pi&logoColor=white)
![YOLOv11](https://img.shields.io/badge/YOLOv11n-ONNX%20Runtime-00B4D8?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Edge%20Stream-000000?style=for-the-badge&logo=flask&logoColor=white)
![Cloudflare](https://img.shields.io/badge/Cloudflare-Tunnel-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-Central%20API-4479A1?style=for-the-badge&logo=mysql&logoColor=white)

[Overview](#overview) • [Architecture](#system-architecture) • [Model Performance](#model-performance) • [Engineering Challenges](#engineering-challenges--solutions) • [Hardware](#hardware--iot-setup) • [Deployment](#installation--deployment)

</div>

---

## Overview

**TruckScan** is an end-to-end **Edge AI + IoT** access control engine built to automate truck and vehicle gate logging in industrial/mining environments. Instead of running a camera 24/7 or trusting unverified local detections, this Raspberry Pi service wakes up only when a vehicle arrives, detects and reads Indonesian license plates locally with **YOLOv11n (ONNX)** and **OCR**, and enforces a **fail-safe server-side whitelist check** before actuating the physical barrier.

### Core Goals
- **Automate Gate Logging:** Capture and record incoming vehicle license plates digitally without manual operator entry.
- **Prevent Unauthorized Access:** Keep the physical barrier locked unless explicitly approved by the central server API.
- **Run Reliably on the Edge:** Optimize inference for Raspberry Pi 4 CPU with isolated Python dependencies and `systemd` auto-recovery.

---

## Key Features

- **On-Demand Dual Ultrasonic Triggering:** Entry sensor (**S1**) wakes the camera only when a vehicle enters the gate zone to save power and reduce thermal load. Exit sensor (**S2**) confirms clearance before lowering the barrier back to `0°`.
- **Multi-Stage Vision & Tracking Pipeline:** Combines `YOLOv11n` (`models/best.onnx`) plate localization, close-up text-band fallback (`detect_closeup_text_band`), real-time **Elastic RANSAC plate tracking**, and character-level OCR.
- **Strict Fail-Safe Server Gatekeeping:** The Raspberry Pi executes decisions strictly from central server responses (`api.php`).
  - `HTTP 200` (`allowed=True`) → Logs entry & opens SG90 servo to **`90°`**.
  - `HTTP 403` (Unregistered) → Denies entry, keeps servo locked at **`0°`**.
  - `HTTP 503` / Timeout (Network or DB outage) → Holds gate locked at **`0°`** and retries safely.
- **Automated Live Video Sync via Cloudflare Tunnel:** `start_tunnel_sync.py` and `tunnel_bridge.py` expose the local Flask camera stream and automatically push the latest active tunnel URL to the cloud dashboard without requiring a static IP or port forwarding.
- **Production Embedded Linux Setup:** Runs inside an isolated virtual environment (`anpr_env`) under a single `systemd` unit (`anpr-truckscan.service`) to prevent `GPIO busy` hardware conflicts and automatically restart after reboot or power loss.

---

## System Architecture

```mermaid
flowchart TB
    A["Vehicle Arrives at Gate"] --> S1["Ultrasonic Sensor S1 (Entry Trigger)"]
    S1 -->|"Object within threshold"| CAM["USB Webcam Activated On-Demand"]
    S1 -->|"Clear"| STBY["Standby Mode (Camera Off, Gate 0°)"]

    subgraph EDGE["Raspberry Pi 4 — anpr_engine.py"]
        CAM --> DET["YOLOv11n ONNX + Close-Up Text Band Fallback"]
        DET --> TRK["Elastic RANSAC Tracker & ROI Crop"]
        TRK --> OCR["Character OCR & Confidence Check"]
        OCR --> LOCAL["Local Cache (SQLite WAL)"]
    end

    OCR -->|"hostinger_bridge.py"| API["Central Hostinger API (api.php + MySQL)"]
    API -->|"HTTP 200 (allowed=True)"| OPEN["SG90 Servo -> 90° (Gate Open)"]
    API -->|"HTTP 403 / 503 / Error"| LOCK["Fail-Safe: Stay Locked at 0° & Retry"]

    OPEN --> S2["Ultrasonic Sensor S2 (Exit Clearance)"]
    S2 -->|"Vehicle Cleared"| CLOSE["SG90 Servo -> 0° (Gate Closed)"]
    CLOSE --> STBY

    EDGE -.->|"start_tunnel_sync.py / tunnel_bridge.py"| CF["Cloudflare Tunnel"]
    CF -.-> WEB["Remote Web Monitoring Dashboard"]
```

---

## Model Performance

Stage 2 character recognition evaluation metrics recorded in Google Colab across 10 training epochs, paired with live edge streaming verification on Raspberry Pi 4:

| Metric / Benchmark | Recorded Result | Notes |
| :--- | :--- | :--- |
| **Train Character Accuracy** | **~94%** | Evaluated over 10 epochs |
| **Validation Character Accuracy** | **~90%** | Steady convergence toward production target |
| **Letters Precision (A–Z)** | **0.91** | Normalized Confusion Matrix |
| **Digits Precision (0–9)** | **0.93** | Normalized Confusion Matrix |
| **Edge Live Stream Sample** | **16 FPS** | Local Flask feed during live test (`DET 1327ms`) |

> **Why confidence alone isn't enough:** In real-world testing, `AE 2964 IG` was once misread as `AE 2962 IG` at `93.6%` confidence due to light glare over the digit `4`. That insight drove the decision to remove manual dashboard bypasses and lock final access strictly behind clean central whitelist validation.

---

## Engineering Challenges & Solutions

| Challenge Encountered | Root Cause | Solution Implemented |
| :--- | :--- | :--- |
| **`lgpio.error: 'GPIO busy'`** | Duplicate `systemd` services (`anpr-engine.service` & `anpr-truckscan.service`) contending for the same GPIO pins | Stopped and disabled the legacy service so a single `anpr-truckscan.service` owns hardware access |
| **`RPi.GPIO` incompatibility** | Newer Raspberry Pi OS kernels changed the underlying GPIO access interface | Migrated hardware control to `rpi-lgpio` / `lgpio` with `swig` and `liblgpio-dev` |
| **Glare-induced OCR misread** | Reflection caused `AE 2964 IG` to read as `AE 2962 IG` above 90% confidence | Added multi-mode OCR evaluation, Elastic RANSAC tracking, whitelist cleanup, and strict server-side `api.php` validation |
| **Remote camera access on dynamic IP** | Local LAN IP changes across mobile hotspots prevent direct public web access | Automated Cloudflare Tunnel launch and URL synchronization via `start_tunnel_sync.py` |
| **5V sensor risk to 3.3V GPIO** | HC-SR04 `Echo` outputs 5V logic while Raspberry Pi GPIO pins tolerate 3.3V | Inserted a resistor voltage divider (1 kΩ / 2 kΩ) on each `Echo` line with shared `GND` |
| **MySQL FK error `#1451`** | Deleting invalid plates in `kendaraan` while child rows remained in `riwayat_masuk` | Removed referencing rows from `riwayat_masuk` first to preserve relational integrity |

---

## Hardware & IoT Setup

| Component | Role | Wiring / Interface Notes |
| :--- | :--- | :--- |
| **Raspberry Pi 4** | Main Edge AI & IoT Controller | Raspberry Pi OS, BCM pin numbering (`rpi-lgpio`) |
| **2× Ultrasonic Sensor (HC-SR04)** | **S1** entry wake trigger / **S2** exit gate closer | 5V `VCC`, common `GND`, voltage divider on `Echo` (5V → ~3.3V) |
| **USB Webcam** | On-demand plate capture & live stream | Managed via OpenCV (`cv2`) |
| **SG90 Micro Servo** | Physical barrier actuator | PWM control (`0°` closed / `90°` open) |
| **Relay Module & Breadboard Power** | Power distribution & auxiliary switching | Shared ground reference with Raspberry Pi |

> **Fail-Safe Sensor Behavior:** If **S1** fails, the system stays safely in *Standby* (`0°`) without allowing unauthorized entry. If **S2** fails after opening, the barrier holds at `90°` rather than closing blindly onto a vehicle, prioritizing physical safety until inspected.

---

## Repository Structure

```text
truckscan-anpr-raspberrypi/
├── anpr_engine.py         # Core edge engine: GPIO, camera loop, YOLO+OCR, Elastic RANSAC tracker, Flask stream
├── hostinger_bridge.py    # Fail-safe HTTP bridge syncing plate checks to the central PHP/MySQL API
├── db.py                  # Database connection configuration module
├── start_tunnel_sync.py   # Cloudflare Tunnel launcher & active URL updater
├── tunnel_bridge.py       # Tunnel connectivity helper module
├── requirements.txt       # Python package dependencies
├── models/                # Exported YOLOv11 ONNX detection weights (best.onnx)
├── static/                # Local Flask monitoring CSS/JS assets
└── templates/             # Local Flask monitoring HTML templates
```

> Local runtime artifacts (`*.db`, `*.db-wal`, `*.db-shm`, `tunnel_url.txt`, `anpr_env/`, `.env`, and runtime capture logs) are excluded via `.gitignore`.

---

## Installation & Deployment

### 1. Clone the Repository & Create Virtual Environment
```bash
git clone [https://github.com/e41242093shilsytrisnarasika/truckscan-anpr-raspberrypi.git](https://github.com/e41242093shilsytrisnarasika/truckscan-anpr-raspberrypi.git)
cd truckscan-anpr-raspberrypi

python3 -m venv anpr_env
source anpr_env/bin/activate
```

### 2. Install OS & Python Dependencies (Raspberry Pi OS)
```bash
sudo apt update && sudo apt install -y swig build-essential liblgpio-dev
pip install --upgrade pip
pip install -r requirements.txt
pip install rpi-lgpio onnxruntime
```

### 3. Configure Environment & Run Manually
Update your server API endpoint and database credentials in `hostinger_bridge.py` / `db.py` (or export them via environment variables), then test:
```bash
python3 anpr_engine.py
```

### 4. Production Auto-Start with `systemd`
Create `/etc/systemd/system/anpr-truckscan.service`:
```ini
[Unit]
Description=TruckScan ANPR Edge Engine
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/anpr_project
ExecStart=/home/pi/anpr_project/anpr_env/bin/python3 /home/pi/anpr_project/anpr_engine.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and monitor the single active service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now anpr-truckscan.service
sudo journalctl -u anpr-truckscan.service -f
```

---

## Tech Stack

- **Edge AI & Vision:** Python, YOLOv11n (`onnxruntime`), OpenCV, NumPy, Character OCR, Elastic RANSAC Tracking
- **IoT & Embedded Linux:** Raspberry Pi 4, `rpi-lgpio`, HC-SR04 Ultrasonic Sensors, SG90 Servo (PWM), `systemd`
- **Backend & Networking:** Flask, PHP REST API, MySQL (Hostinger), SQLite (WAL), Cloudflare Tunnel

---

## Author

**Shilsy Trisna Rasika** — *IoT & Embedded Software Engineer*  
D4 Informatics Engineering, Politeknik Negeri Jember

[![GitHub](https://img.shields.io/badge/GitHub-e41242093shilsytrisnarasika-181717?style=flat-square&logo=github)](https://github.com/e41242093shilsytrisnarasika)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-shilsytrisnar-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/shilsytrisnar)
[![Email](https://img.shields.io/badge/Email-shilsytrisnarasika%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:shilsytrisnarasika@gmail.com)
