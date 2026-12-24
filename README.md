
# TRINETRA AI: Smart Helmet Safety Surveillance System 🛡️

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-Ultralytics-00FFFF?style=flat&logo=yolo&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat&logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat&logo=fastapi&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?style=flat&logo=mongodb&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

| Live Demo | Status |
| :--- | :--- |
| [TRINETRA AI Live App](https://helmet-detection-system-x0zh.onrender.com/) | Hosted on Render |

Welcome to **TRINETRA AI**! This repository implements an automated road, construction, and industrial helmet-safety surveillance system powered by **YOLO26 (CNN)**, **FastAPI**, **OpenCV**, and **MongoDB Atlas**. It delivers real-time `Helmet` vs. `No Helmet` detection with instant audio alerts, timestamped photo evidence, and searchable NoSQL safety analytics.

---


## 📌 Overview

Manual CCTV monitoring is slow, tiring, and prone to missed safety violations. **TRINETRA AI** transforms standard cameras into intelligent safety sentinels. Using a custom-trained **YOLO26** deep learning model (`best.pt`), it detects **Helmet (Safe)** vs. **No Helmet (Violation)** in real time across live webcams, static images, and recorded videos—triggering immediate audio sirens, saving timestamped photo evidence, and logging searchable telemetry in **MongoDB Atlas**.

---

## ✨ Key Features

- 🧠 **Real-Time Deep Learning Detection:** Single-stage CNN-based YOLO26 inference (`model/best.pt`) with automatic CUDA GPU / CPU selection.
- 🎥 **Multi-Modal Input Support:** Live webcam MJPEG streaming, static image uploads (`/predict/`), and strided batch video processing (`/predict/video`).
- 🚨 **Cooldown-Gated Alerting:** Configurable `conf_threshold` (default `0.50`), `alert_threshold` (default `0.70`), and `cooldown_sec` (default `5.0s`) prevent duplicate alarm flooding.
- 🔊 **Acoustic Siren & Evidence Capture:** Plays `alert.wav` (generated via `make_alert.py`) asynchronously and saves annotated `.jpg` violation snapshots to `app/results/violations/`.
- 🍃 **Hybrid MongoDB Persistence:** Stores structured logs, camera states, and alert metadata in MongoDB (`helmet_surveillance_db`) while keeping heavy images on disk via lightweight `snapshot_url` references.
- 📊 **Safety Analytics & Audit Exports:** Computes live compliance percentages, latency stats, and camera hotspots with 1-click **CSV / JSON** export.
- 🛡️ **Fault-Tolerant & Git-Safe:** Built with a 3-second timeout and `PyMongoError` fallback so live detection never crashes if the database is offline. Sensitive credentials stay isolated in `config/mongo_local.py` (`.gitignore`).

---

## 🏗️ System Architecture

```text
[ Camera / Image / Video ]
           |
           v
   [ OpenCV Ingestion ]
   (Resize & Pre-process)
           |
           v
[ YOLO26 Deep Learning Model ]
       (model/best.pt)
           |
     +-----+----------------------------------+
     |                                        |
     v                                        v (No Helmet >= Threshold)
[ FastAPI Backend & Locks ]        [ Siren Alert (alert.wav) & JPEG ]
     |                                        |
     +---> [ Dashboard UI / MJPEG ]           +---> [ Local Disk: app/results/ ]
     |                                        |
     +-------------> [ MongoDB Atlas: helmet_surveillance_db ] <-----+
                     (cameras | detection_logs | violation_alerts)
```

---

## 📁 Project Structure

```text
Helmet Detection/
├── app/
│   ├── results/                   # Detection & violation snapshot outputs
│   ├── templates/                 # Frontend HTML dashboard UI
│   ├── uploads/                   # Uploaded images/videos for inference
│   ├── app.py                     # Main FastAPI backend, MJPEG streaming & API endpoints
│   └── db.py                      # MongoDB Atlas handler (HelmetMongoStore, CRUD & indexes)
├── archive/
│   ├── helmet_training_results.zip# Archived training artifacts (excluded via .gitignore)
│   └── results.csv                # Training / evaluation metrics log
├── config/
│   └── mongo_local.py             # Local MongoDB Atlas URI (ignored via .gitignore)
├── model/
│   └── best.pt                    # Custom-trained YOLO26 helmet detection weights
├── notebooks/
│   └── Helmet_Data_Collection_.ipynb # Dataset collection & experimentation notebook
├── src/
│   ├── __init__.py
│   ├── detect.py                  # Core YOLO26 inference & detection helpers
│   ├── train.py                   # Model training script
│   ├── utils.py                   # Helper utilities & drawing/processing functions
│   ├── webcam_alert.py            # Violation alert & siren trigger logic
│   └── webcam_feed.py             # Live webcam capture & streaming logic
├── video_feed/                    # Temporary / sample video feed directory
├── .dockerignore                  # Excludes secrets, cache & heavy artifacts from Docker build
├── .gitignore                     # Keeps secrets, cache & temp media out of Git
├── Dockerfile                     # Containerization recipe for deployment
├── alert.wav                      # Audio alert siren file
├── make_alert.py                  # Script to generate/configure alert.wav
├── requirements.txt               # Python dependencies list
├── LICENSE                        # MIT License
└── README.md                      # Project documentation
```

---

## 📦 Dataset & Model Training

- **Target Classes:** `Helmet` (safe compliance) and `No Helmet` (safety violation).
- **Dataset Source:** Roboflow Universe (custom Helmet vs. No Helmet object detection dataset).
- **Data & Training Workflow:** Prepared in `notebooks/Helmet_Data_Collection_.ipynb`, trained via `src/train.py`, with training logs archived in `archive/results.csv` and weights saved at `model/best.pt`.

---

## 🗄️ MongoDB Database Structure (`helmet_surveillance_db`)

| Collection | Key Fields | Purpose |
| :--- | :--- | :--- |
| **`cameras`** | `camera_id`, `zone`, `status`, `updated_at` | Tracks camera registry, assigned zone labels, and live status (`Active` / `Stopped`). |
| **`detection_logs`** | `Time`, `Source`, `Total`, `Helmet`, `No Helmet`, `Latency (ms)`, `detections[]`, `created_at` | Stores per-frame telemetry, counts, inference latency, and embedded bounding boxes. |
| **`violation_alerts`** | `time`, `source`, `camera_id`, `confidence`, `status`, `snapshot_url`, `created_at` | Logs high-confidence violation alerts with review status (`Open` / `Reviewed`) and snapshot link. |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone [https://github.com/sanjaysahu121/Helmet-Detection.git](https://github.com/sanjaysahu121/Helmet-Detection.git)
cd Helmet-Detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure MongoDB (Optional for Offline Mode)
Create `config/mongo_local.py` (ignored by Git):
```python
MONGO_URI = "mongodb+srv://<username>:<password>@<cluster>.mongodb.net/"
DB_NAME = "helmet_surveillance_db"
```

### 4. Run the Application
```bash
python -m uvicorn app.app:app --reload
```
Open your browser and go to: `http://127.0.0.1:8000`

*(To test MongoDB connection independently, run `python app/db.py`.)*

---

## 🐳 Docker Deployment

### Build Image
```bash
docker build -t trinetra-ai:latest .
```

### Run Container
```bash
docker run -d --name trinetra-container -p 8000:8000 -e MONGO_URI="your_mongodb_uri" -e DB_NAME="helmet_surveillance_db" trinetra-ai:latest
```

---

## 📈 Performance Notes

- **CPU Inference Latency:** `~837–1,176 ms/frame` on Intel Iris Xe (no dedicated CUDA GPU).
- **Recommended Live Settings:** Use `imgsz=416` and `640×480` webcam resolution for smoother live streaming on CPU-only laptops.

---

## 🌍 UN Sustainable Development Goals

- **SDG 3:** Good Health & Well-Being (reduces head injuries on roads and worksites)
- **SDG 8:** Decent Work & Economic Growth (safer construction and factory environments)
- **SDG 9:** Industry, Innovation & Infrastructure (AI vision + cloud NoSQL safety systems)
- **SDG 11:** Sustainable Cities & Communities (promotes urban road and traffic discipline)

---

## 👨‍💻 Author

**Sanjay Kumar**  
MCA (Hons.) Data Science, Lovely Professional University  
GitHub: [@sanjaysahu121](https://github.com/sanjaysahu121)

---

## 📄 License

This project is licensed under the MIT License.
