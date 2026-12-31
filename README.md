# Face Beauty Analyzer

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![Platform: Linux | Windows](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-success.svg)](#installation)
[![Flask](https://img.shields.io/badge/Web-Flask-000000.svg)](https://flask.palletsprojects.com)
[![Computer Vision](https://img.shields.io/badge/CV-dlib%20%2B%20OpenCV-5C3EE8.svg)](https://opencv.org)
[![CI](https://github.com/xqmo910-code/face_beauty/actions/workflows/ci.yml/badge.svg)](https://github.com/xqmo910-code/face_beauty/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A privacy-first web application built with **Flask, dlib (68 facial landmarks), and OpenCV** that computes golden ratio proportions, facial symmetry, and 10 geometric metrics directly on your machine. Includes a bilingual **English / Turkish** dark-mode UI, multi-face detection, and automatic landmark model provisioning.

*68 yüz noktası (dlib) ile altın oran, yüz simetrisi ve 10 estetik metriği yerel olarak hesaplayan Flask web uygulaması. Linux ve Windows üzerinde ek C++/Boost derlemesi gerektirmeden çalışır.*

---

## Features / Özellikler

- **68 Facial Landmark Detection** — Powered by `dlib` frontal face detector and shape predictor, overlaid cleanly on output images.
- **10 Geometric & Symmetry Metrics** — Face shape ratio, vertical thirds, eye-nose ratio, eye spacing, mouth-nose ratio, lip shape, jawline, cheekbones, facial symmetry, and eye alignment (with male/female reference profiles).
- **Single & Multi-Face Support** — Detects all faces in a photo and visualizes landmarks for each face.
- **Bilingual Interface (EN / TR)** — Clean dark-mode responsive frontend with real-time language switching.
- **Privacy by Design** — Images are processed locally and uploaded/processed files are automatically purged after 10 minutes (`UPLOAD_RETENTION_SECONDS`).
- **Zero C++ Build Required** — Uses prebuilt `dlib-bin` and `opencv-python-headless` wheels, running seamlessly on headless Linux servers and Windows desktops.
- **Automatic Model Download** — `shape_predictor_68_face_landmarks.dat` (~95 MB) is excluded from Git; run `download_model.py` once or let startup provision it automatically.

---

## Quick Start / Hızlı Başlangıç

### Linux (Debian / Ubuntu / Fedora / Arch)

```bash
cd face_beauty
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download the dlib 68-landmark model (optional — also auto-downloads on first run)
python3 download_model.py

./run.sh
# or: python3 app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Windows (PowerShell / CMD)

```powershell
cd face_beauty
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python download_model.py

.\run.bat
# or: python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Configuration / Ortam Değişkenleri

Copy `.env.example` if you want custom settings:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `127.0.0.1` | Bind address (use `0.0.0.0` for LAN access) |
| `PORT` | `5000` | HTTP port |
| `FLASK_DEBUG` | `0` | Set `1` for debug mode |
| `AUTO_DOWNLOAD_MODEL` | `1` | Automatically download dlib model if missing |
| `DLIB_LANDMARK_MODEL` | `./shape_predictor_68_face_landmarks.dat` | Custom model file path |
| `UPLOAD_FOLDER` | `./uploads` | Temporary upload/output directory |

---

## API Endpoints

- `GET /` — Web interface (EN / TR)
- `GET /health` — Health check & dlib model readiness (`200` ready, `503` missing model)
- `POST /analyze` — Upload a frontal photo (`file` + optional `gender=male|female` and `face_index`) and receive landmark annotations + 10 beauty metrics

---

## Project Structure

```text
face_beauty/
├── app.py                 # Flask application & REST endpoints
├── beauty_analyzer.py     # dlib face detection & landmark extraction
├── face_math.py           # Golden ratio, symmetry & 10 aesthetic metrics
├── landmark_drawer.py     # OpenCV landmark overlay renderer
├── model_manager.py       # Cross-platform model resolver & auto-downloader
├── download_model.py      # CLI helper to download the dlib model
├── templates/index.html   # Responsive bilingual UI
├── requirements.txt       # Cross-platform Python dependencies
├── run.sh / run.bat       # Linux & Windows launchers
└── .env.example           # Sample environment configuration
```

---

## License

MIT License — see [LICENSE](LICENSE).
