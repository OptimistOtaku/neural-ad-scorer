# 🧠 Neural Ad Impact Scorer

**Neural Ad Impact Scorer** is an AI-powered tool that predicts the neurological impact of video advertisements. It processes a video ad through a multi-modal deep learning pipeline, runs brain-activity inference via the **TRIBE v2** model, and produces a **Neural Impact Score (NIS)** — a single 0–100 metric that reflects how effectively an ad activates the brain regions most relevant to purchase intent, emotional resonance, and memory encoding.

---

## How It Works

```
Video Ad (.mp4 / .mov / .avi / .webm)
        │
        ├─ Frame Extraction  → VideoMAE encoder  → visual features
        ├─ Audio Extraction  → Wav2Vec2 encoder  → audio features
        └─ Transcript (Whisper) → RoBERTa encoder → text features
                                        │
                                 TRIBE v2 Model
                           (predicts ~70,000 fMRI voxels)
                                        │
                              ROI Activation Mapping
                          (Destrieux 2009 brain atlas)
                                        │
                           Neural Impact Score (0–100)
                                  + PDF Report
```

### Brain Regions Tracked

| Region | Role | NIS Weight |
|--------|------|-----------|
| Nucleus Accumbens | Purchase intent | 30% |
| Amygdala Zone | Emotional resonance | 25% |
| Hippocampal Formation | Memory encoding | 20% |
| vmPFC | Rational decision-making | 13% |
| Fusiform Face Area | Social attention | 12% |
| Anterior Cingulate | Annoyance detection | reported separately |

### NIS Grading

| Score | Grade |
|-------|-------|
| 80–100 | A |
| 65–79 | B |
| 50–64 | C |
| 35–49 | D |
| 0–34 | F |

> **Annoyance Alert**: If the Anterior Cingulate score exceeds 65, an annoyance alert is raised in the report.

---

## Project Structure

```
neural-ad-scorer/
├── backend/                  # FastAPI server & ML pipeline
│   ├── main.py               # API entry point (/analyze, /report, /health)
│   ├── requirements.txt
│   ├── pipeline/
│   │   ├── extractor.py      # Frame / audio / transcript extraction
│   │   ├── encoders.py       # VideoMAE, Wav2Vec2, RoBERTa encoders
│   │   ├── tribe_inference.py# TRIBE v2 voxel prediction
│   │   ├── roi_mapper.py     # Voxel → ROI score mapping
│   │   └── scorer.py         # Neural Impact Score computation
│   └── report/
│       └── generator.py      # PDF report generation
├── frontend/                 # React + Vite UI
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api.js
│   │   └── components/
│   │       └── RadarChart.jsx# ROI radar chart (Recharts)
│   └── package.json
├── scripts/
│   ├── download_models.py    # One-shot model weight downloader
│   ├── test_pipeline.py      # CLI end-to-end pipeline test
│   └── validate_study.py
├── tribev2/                  # TRIBE v2 model source (git submodule)
├── atlases/                  # Brain atlases (auto-downloaded)
├── models/                   # Model weights (auto-downloaded)
└── start.bat                 # Windows one-click startup script
```

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| Node.js | 18+ |
| GPU (recommended) | CUDA-capable |
| RAM | 16 GB+ |
| Disk space | ~10 GB (models + atlases) |

---

## Installation

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/OptimistOtaku/neural-ad-scorer.git
cd neural-ad-scorer
```

### 2. Set up the Python environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate

pip install -r backend/requirements.txt
```

### 3. Download model weights and brain atlases

```bash
python scripts/download_models.py
```

This downloads (~10 GB total):
- TRIBE v2 weights (~4.2 GB)
- VideoMAE (`MCG-NJU/videomae-base`)
- Wav2Vec2 (`facebook/wav2vec2-base-960h`)
- RoBERTa (`roberta-base`)
- Whisper (`base`)
- Destrieux 2009 & Harvard-Oxford brain atlases

### 4. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

### Windows (one-click)

Double-click `start.bat`. This opens two terminal windows — one for the backend and one for the frontend — and prints the URL to open in your browser.

### Linux / macOS (manual)

**Terminal 1 — Backend:**
```bash
source venv/bin/activate
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Then open **http://localhost:5173** in your browser.

---

## API Reference

Base URL: `http://localhost:8000`

### `POST /analyze`

Upload a video ad for analysis.

**Request:** `multipart/form-data` with field `video` (`.mp4`, `.mov`, `.avi`, or `.webm`).

**Response:**

```json
{
  "neural_impact_score": 74.3,
  "grade": "B",
  "annoyance_alert": false,
  "annoyance_score": 41.2,
  "roi_scores": {
    "nucleus_accumbens": 82.1,
    "amygdala_zone": 68.4,
    "hippocampal": 71.0,
    "fusiform_face_area": 55.3,
    "vmPFC": 60.0,
    "anterior_cingulate": 41.2
  },
  "transcript": "...",
  "ad_name": "my_ad.mp4",
  "pdf_url": "/report/my_ad_report.pdf"
}
```

### `GET /report/{filename}`

Download a previously generated PDF report.

### `GET /health`

Returns `{"status": "ok"}` if the backend is running.

---

## CLI Testing

Test the full pipeline from the command line without the frontend:

```bash
python scripts/test_pipeline.py --video path/to/your_ad.mp4
```

Example output:

```
Processing: your_ad.mp4

Extracting frames...    done (30 frames)
Extracting audio...     done
Transcribing...         done (142 words)
Encoding video...       done (shape: (30, 768))
...

────────────────────────────────────────────
  NEURAL IMPACT SCORE:   74.3 / 100
  Grade:                 B
────────────────────────────────────────────
  Nucleus Accumbens      82.1   ████████░
  Amygdala Zone          68.4   ██████░░░
  ...

  PDF report saved: /tmp/reports/your_ad_report.pdf
────────────────────────────────────────────
```

---

## Tech Stack

**Backend**
- [FastAPI](https://fastapi.tiangolo.com/) — REST API framework
- [PyTorch](https://pytorch.org/) — Deep learning inference
- [Transformers](https://huggingface.co/docs/transformers) — VideoMAE, Wav2Vec2, RoBERTa
- [Whisper](https://github.com/openai/whisper) — Speech-to-text transcription
- [nilearn](https://nilearn.github.io/) / [nibabel](https://nipy.org/nibabel/) — Brain atlas & neuroimaging
- [ReportLab](https://www.reportlab.com/) — PDF report generation
- [OpenCV](https://opencv.org/) — Video frame extraction

**Frontend**
- [React 19](https://react.dev/) + [Vite](https://vitejs.dev/)
- [Recharts](https://recharts.org/) — ROI radar chart
- [react-dropzone](https://react-dropzone.js.org/) — Drag-and-drop upload
- [Axios](https://axios-http.com/) — API client

**Model**
- [TRIBE v2](https://github.com/facebookresearch/TRIBE) — Multi-modal brain encoding model (predicts fMRI voxel activations from video, audio, and text)

---

## License

This project is for research and educational purposes. Please review the licenses of the underlying models (VideoMAE, Wav2Vec2, RoBERTa, Whisper, TRIBE v2) before any commercial use.
