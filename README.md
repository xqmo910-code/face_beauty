# Face Beauty Analyzer

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![Platform: Linux | Windows](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-success.svg)](#quick-start--hızlı-başlangıç)
[![Flask](https://img.shields.io/badge/Web-Flask-000000.svg)](https://flask.palletsprojects.com)
[![Computer Vision](https://img.shields.io/badge/CV-dlib%20%2B%20OpenCV-5C3EE8.svg)](https://opencv.org)
[![CI](https://github.com/xqmo910-code/face_beauty/actions/workflows/ci.yml/badge.svg)](https://github.com/xqmo910-code/face_beauty/actions/workflows/ci.yml)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

A privacy-first web application built with **Flask, dlib (68 facial landmarks), and OpenCV** that computes facial geometry, bilateral symmetry, anatomical proportion ratios, and a dedicated **golden-ratio (1.618)** comparison score directly in memory on your machine. Includes a bilingual **English / Turkish** dark-mode UI, multi-face detection, automatic head-tilt alignment, and `.env` configuration.

*68 yüz noktası (dlib) ile baş eğikliğini düzelterek yüz geometrisi, bilateral simetri, anatomik oranlar ve altın oran (1.618) karşılaştırmasını tamamen bellekte hesaplayan yerel Flask web uygulaması. Linux ve Windows üzerinde ek C++/Boost derlemesi gerektirmeden çalışır.*

---

## Model License Notice / Model Lisans Uyarısı

> [!WARNING]
> **Source code vs. pretrained model license:**
> - The application **source code** in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)).
> - The pretrained dlib model (`shape_predictor_68_face_landmarks.dat`, ~95 MB) automatically downloaded from `dlib.net` is trained on the **iBUG 300-W** facial landmark dataset. The license for the **iBUG 300-W dataset excludes commercial use**.
> - As noted in dlib's official examples ([dlib.net/face_landmark_detection.py.html](https://dlib.net/face_landmark_detection.py.html), [github.com/davisking/dlib-models](https://github.com/davisking/dlib-models)), if you intend to use this model in a **commercial product**, you should **contact Imperial College London** to confirm licensing permission — or provide a commercially licensed 68-landmark model via `DLIB_LANDMARK_MODEL`.

> [!WARNING]
> **Kod ve model lisans farkı:**
> - Bu deponun **kaynak kodu** **MIT** lisansı altındadır.
> - Uygulamanın otomatik indirdiği `shape_predictor_68_face_landmarks.dat` modeli, **iBUG 300-W** veri seti ile eğitilmiştir ve bu veri setinin lisansı **ticari kullanıma kapalıdır**. dlib resmi dokümantasyonunda belirtildiği üzere ticari ürünlerde kullanmadan önce **Imperial College London** ile iletişime geçilmeli veya `DLIB_LANDMARK_MODEL` ile ticari kullanıma uygun alternatif bir model sağlanmalıdır.

---

## Features / Özellikler

- **68 Facial Landmark Detection** — Powered by `dlib` frontal face detector and shape predictor, overlaid cleanly on output images (single & multi-face support).
- **Head-Tilt Alignment (Rotation & Translation Invariance)** — Landmarks and bounding boxes are translated and rotated into a canonical upright frame before measurement, so tilting your head (e.g. 10° roll) does not penalize symmetry or eye alignment.
- **26-Pair Bilateral Symmetry** — Evaluates true mirrored landmark pairs (jawline, eyebrows, eyes `36–41 ↔ 45–42`, nose base, mouth) using 2D reflection distance across the facial midline (a perfectly symmetric face scores `100.0`).
- **10 Geometric Metrics + Dedicated Golden Ratio (1.618) Score** — Computes face shape ratio, vertical proportion, eye-nose ratio, eye spacing, mouth-nose ratio, lip shape, jawline, cheek contour, facial symmetry, and eye alignment (using realistic male/female anatomical reference ratios), **plus** an explicit `golden_ratio_score` evaluated directly against `1.618034`. *(Classical golden ratio `1.618` is explicitly evaluated in the golden-ratio comparison and female mouth-to-nose reference rather than forcing `1.618` onto every facial feature.)*
- **True Privacy by Design (Zero Disk Persistence)** — Uploaded photos are decoded and processed **entirely in memory (RAM)**. The original photo is discarded immediately after decoding and the annotated preview is returned directly as a base64 `data:image/jpeg;base64,...` payload; **no uploaded or annotated images are ever written to disk or retained on the server**.
- **Bilingual Interface (EN / TR)** — Clean dark-mode responsive frontend with real-time language switching.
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

# Optional: download the dlib 68-landmark model upfront (also auto-downloads on first run)
python3 download_model.py

# Optional: customize HOST/PORT via .env
cp .env.example .env

./run.sh
# or: python3 app.py
```

Open `http://127.0.0.1:5000` (or your configured `PORT`) in your browser.

### Windows (PowerShell / CMD)

```powershell
cd face_beauty
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python download_model.py

copy .env.example .env

.\run.bat
# or: python app.py
```

Open `http://127.0.0.1:5000` (or your configured `PORT`) in your browser.

---

## Configuration / Ortam Değişkenleri

`app.py` automatically loads `.env` from the project directory (zero external dependencies; works on Linux & Windows with CRLF and quotes). Existing OS environment variables take precedence over `.env`.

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
| `UPLOAD_FOLDER` | `./uploads` | Legacy directory (unused during normal in-memory analysis) |
| `UPLOAD_RETENTION_SECONDS` | `600` | Retention threshold for purging any legacy files in `UPLOAD_FOLDER` |

---

## API Endpoints

- `GET /` — Web interface (EN / TR)
- `GET /health` — Health check & dlib model readiness (`200` ready, `503` missing model)
- `POST /analyze` — Upload a frontal photo (`file` + optional `gender=male|female` and `face_index`) and receive in-memory landmark overlay (`data:image/jpeg;base64,...`) + 11 metric scores (10 geometric/symmetry + `golden_ratio_score`) + `overall_score`. Responses include `Cache-Control: no-store`.

---

## Project Structure

```text
face_beauty/
├── app.py                 # Flask application, .env loader & zero-disk in-memory endpoints
├── beauty_analyzer.py     # dlib face detection & 68-landmark extraction (in-memory)
├── face_math.py           # Canonical tilt alignment, 26-pair symmetry & geometric/golden metrics
├── landmark_drawer.py     # OpenCV landmark overlay renderer
├── model_manager.py       # Cross-platform model resolver & auto-downloader
├── download_model.py      # CLI helper to download the dlib model
├── templates/index.html   # Responsive bilingual UI (EN / TR)
├── requirements.txt       # Cross-platform Python dependencies
├── run.sh / run.bat       # Linux & Windows launchers
└── .env.example           # Sample environment configuration
```

---

## License

- **Source code:** [MIT License](LICENSE)
- **Pretrained dlib model (`shape_predictor_68_face_landmarks.dat`):** Trained on iBUG 300-W (non-commercial license — see [Model License Notice](#model-license-notice--model-lisans-uyarısı) above).
