---
title: Mango Disease Detection AI
emoji: 🥭
colorFrom: yellow
colorTo: green
sdk: gradio
app_file: gradio_app.py
pinned: false
---

# 🥭 Mango Disease Detection AI

A Flask + TensorFlow (**MobileNetV2**) web application that detects **8 mango leaf conditions** (plus `Non_Mango` image rejection) and provides bilingual (**English & Hindi**) symptoms, severity levels, confidence scores, top-3 predictions, and remedies.

## Features

- **Real-time Leaf Disease Detection:** Uses the trained `mango_disease_model_v2(updated).keras` MobileNetV2 model (9 classes).
- **Bilingual Support (EN / HI):** Full English and Hindi interface, disease labels, symptoms, warnings, and remedies.
- **Top-3 Prediction Breakdown:** Shows confidence bars for the top 3 predicted classes.
- **Low-Confidence Warning:** Flags uncertain predictions (below 55%) and prompts for a clearer photo.
- **Robust Image Handling:** Drag-and-drop, gallery upload, mobile camera capture, EXIF auto-orientation, file type/size validation (max 10 MB), and corrupt-image rejection.
- **Mango Disease Guide:** Built-in reference cards displaying symptoms, severity, and remedies for all 8 conditions.
- **Hardened Backend:** Safe DOM rendering (XSS-protected), structured JSON errors (`400`, `404`, `413`, `500`), path-independent model loading, and env-configurable debug/host/port.

## Detected Classes

| Class | Severity |
| --- | --- |
| Anthracnose | High |
| Bacterial Canker | High |
| Die Back | High |
| Cutting Weevil | Medium |
| Gall Midge | Medium |
| Powdery Mildew | Medium |
| Sooty Mould | Low |
| Healthy | None |
| Non_Mango | Rejects non-mango images |

## Project Structure

```text
Mango-Disease-Detection/
├── .gitignore
├── venv/
└── backend/
    ├── app.py                               # Flask backend & inference API
    ├── class_names_Mango.json               # Model output class labels
    ├── mango_disease_model_v2(updated).keras # Trained MobileNetV2 model
    ├── requirements.txt                     # Python dependencies
    ├── data/
    │   └── plants.json                      # Bilingual Mango disease metadata
    └── templates/
        └── Mango_leaves.html                # Web UI (EN/HI, drag & drop, camera)
```

## Setup & Run

```powershell
# 1. Activate the virtual environment
venv\Scripts\activate

# 2. (If setting up fresh) Install dependencies
pip install -r backend\requirements.txt

# 3. Run the server
python backend\app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Optional Environment Variables

- `FLASK_DEBUG=true` — Enable auto-reload & debug mode for development (default: `false`)
- `HOST=0.0.0.0` — Network bind host (default: `127.0.0.1`)
- `PORT=5000` — Server port (default: `5000`)

## API Endpoints

- `GET /` — Mango Disease Detection web interface
- `GET /health` — Server status, loaded model name, and class count
- `GET /api/diseases?language=en|hi` — Mango disease guide (symptoms, severity, remedies)
- `POST /predict` — Multipart form upload with `file` (image) and optional `language` (`en` or `hi`)
