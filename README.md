# NEURO-VISION — EEG-Based Intelligent Interaction and Assistive Technology System

**NEURO-VISION** is an assistive motor-imagery Brain–Computer Interface (BCI) platform built with a **7-Class EEG Conformer (`EEGConformerLite`)**, a **FastAPI** inference backend, and a **React + Vite + Three.js (`@pixiv/three-vrm`)** frontend.

---

## 1. Seven-Class Motor Imagery Contract

All dataset mappings, model outputs, API payloads, and frontend visualizations use this exact class order:

1. `Left Fist` *(PhysioNet EEGMMIDB — Runs 04, 08, 12: T1)*
2. `Right Fist` *(PhysioNet EEGMMIDB — Runs 04, 08, 12: T2)*
3. `Both Fists` *(PhysioNet EEGMMIDB — Runs 06, 10, 14: T1)*
4. `Left Hand` *(BCI Competition IV-2a — Left hand)*
5. `Right Hand` *(BCI Competition IV-2a — Right hand)*
6. `Both Feet` *(Harmonised across PhysioNet Runs 06, 10, 14: T2 and BCI Competition IV-2a Feet)*
7. `Tongue` *(BCI Competition IV-2a — Tongue)*

- Resting `T0` annotations in PhysioNet EEGMMIDB and `EOG1`/`EOG2`/`EOG3` channels in BCI Competition IV-2a are excluded.
- `Left Fist` / `Right Fist` are kept distinct from `Left Hand` / `Right Hand`.

---

## 2. System Architecture & Workflow

```text
EEG Recording Upload (.edf / .mat / .csv / .fif)
        │
        ▼
MNE / SciPy Extraction & Event-Locked Trial Windowing (4.0s, T0 Rest Excluded)
        │
        ▼
Canonical 22-Channel Name Alignment (FZ, FC3, ..., POZ) + 128 Hz Resampling
        │
        ▼
4–40 Hz 4th-Order Butterworth Bandpass + Training-Set StandardScaler
        │
        ▼
7-Class EEG Conformer (EEGConformerLite: Temporal/Spatial Conv + Transformer)
        │
        ▼
Prediction + Confidence + 7-Class Probabilities + Per-Trial Breakdown
        │
        ├──► Prediction Dashboard & Results
        ├──► Automatic 3D VRM Anime Avatar (neurovision_avatar.vrm)
        ├──► Visual Movement Feedback
        ├──► Command-to-Audio Voice Synthesis
        └──► Virtual Wheelchair Simulation (Software Only)
```

---

## 3. EEG Preprocessing & Conformer Details

- **Architecture:** `EEGConformerLite` (`backend/model_loader.py`)
  - Spatio-temporal convolutional frontend: `Conv2d(1→16, (1,25))` → `BatchNorm2d` + `ELU` → spatial `Conv2d(16→32, (22,1))` → `AvgPool2d(1,4)` + `Dropout(0.35)` → `Conv2d(32→64, (1,15))` → `AvgPool2d(1,4)`
  - 2-layer `TransformerEncoder` (`d_model=64`, `heads=4`, `dim_feedforward=128`, `norm_first=True`, `gelu`)
  - `LayerNorm(64)` + `Dropout(0.35)` + `Linear(64→7)`
- **Exact Canonical Channel Order (22 channels):**
  `FZ, FC3, FC1, FCZ, FC2, FC4, C5, C3, C1, CZ, C2, C4, C6, CP3, CP1, CPZ, CP2, CP4, P1, PZ, P2, POZ`
- **Tensor Shape:** `(batch, 22, 512)` corresponding to `4.0` seconds at `128 Hz`.
- **Bandpass Filter:** `4.0–40.0 Hz` zero-phase 4th-order Butterworth (`sosfiltfilt`).
- **Trained Checkpoint:** `models/eeg_conformer_7class.pt` (trained on `9,357` trials across 47 PhysioNet subjects and 9 BCI Competition IV-2a subjects with a subject-independent split).

---

## 4. Setup & Startup Instructions (Windows PowerShell)

### Prerequisites
- Python 3.11 / 3.12 virtual environment with dependencies from `backend/requirements.txt`
- Node.js (v18+ / v24 tested) and npm

### A. Backend (FastAPI)

From `C:\Users\Hp\Downloads\NEURO-VISION`:

```powershell
# Optional if creating a fresh venv:
# python -m venv backend\.venv
# .\backend\.venv\Scripts\pip install -r backend\requirements.txt

# Configure optional environment overrides:
copy backend\.env.example backend\.env

# Start FastAPI using the configured Python environment:
C:\Users\Hp\Downloads\eeg_conformer_project-1\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend URL: `http://127.0.0.1:8000` (Swagger UI: `http://127.0.0.1:8000/docs`).

### B. Frontend (React + Vite)

In a second PowerShell terminal from `C:\Users\Hp\Downloads\NEURO-VISION\frontend`:

```powershell
# Optional if node_modules is not yet installed:
# npm install

# Optional: override backend URL (defaults to http://127.0.0.1:8000)
# $env:VITE_API_URL = "http://127.0.0.1:8000"

npm run dev
```

Frontend URL: `http://localhost:5173`

---

## 5. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata & endpoint map |
| `GET` | `/health` | Backend liveness and loaded model status |
| `GET` | `/model/status` | 7-class model status, tensor shape, and checkpoint metadata |
| `POST` | `/upload-eeg` | Validate EEG file (`.edf`, `.mat`, `.csv`, `.fif`) and extract trial/channel summary |
| `POST` | `/predict` | Run preprocessing + inference on a `22 x 512` JSON EEG matrix |
| `POST` | `/predict/file` | Run MNE/SciPy trial extraction, channel alignment, preprocessing, and 7-class inference; returns aggregated prediction + per-trial `trial_results` |
| `GET` | `/features/{class_name}` | Returns decoupled Avatar, Visual, Voice, and simulated Wheelchair mappings |

---

## 6. EDF Upload & Demonstration Workflow

1. Start the **FastAPI backend** (`127.0.0.1:8000`) and **React/Vite frontend** (`localhost:5173`).
2. Sign in on the Login page to reach the **Dashboard**.
3. Verify the live status banner in the Engine panel (`EEG Conformer Active · 7 Classes (22ch × 512 @ 128Hz)`).
4. **Automatic 3D Avatar Flow:**
   - Open **3D Avatar** directly at `/avatar` (or via Dashboard → **3D Avatar** → upload → Results → **Launch 3D Avatar**).
   - Select an EDF recording (for example, `C:\Users\Hp\mne_data\PhysioNet_EEGMMIDB\MNE-eegbci-data\files\eegmmidb\1.0.0\S047\S047R04.edf`).
   - Click **Launch** once.
   - The backend extracts motor-imagery trials (excluding `T0` rest), aligns the 22 canonical channels, resamples to 128 Hz, filters `4–40 Hz`, normalizes, and runs `EEGConformerLite`.
   - The VRM avatar (`neurovision_avatar.vrm`) automatically executes the predicted class gesture and displays the real class, confidence, and 7-class probabilities.
5. **Other Integrated Modules:**
   - **Visual Output (`/visual`):** Displays the predicted class, confidence, 7-class probability bars, and SVG movement animation.
   - **Voice Communication (`/voice`):** Speaks mapped assistive command phrases via the browser Web Speech API (`window.speechSynthesis`).
   - **Wheelchair Assistance (`/wheelchair`):** Feeds real EEG Conformer predictions into the virtual safety-filtered 2D wheelchair simulator.

---

## 7. Automated Testing

From `C:\Users\Hp\Downloads\NEURO-VISION`:

```powershell
# Backend API, EDF channel reordering, T0 exclusion, and real-dataset tests:
C:\Users\Hp\Downloads\eeg_conformer_project-1\.venv\Scripts\python.exe -m pytest backend\tests -v

# Frontend production build:
npm --prefix frontend run build
```

---

## 8. Limitations & Scientific Disclaimers

- **Subject-Independent Accuracy:** Cross-subject 7-class motor-imagery EEG classification is inherently challenging; unseen recordings yield realistic probabilistic confidence distributions rather than 100% certainty.
- **VRM 1.0 Tongue Approximation:** `frontend/public/models/neurovision_avatar.vrm` uses standard VRM 1.0 humanoid bones and preset expressions (`aa`, `oh`, `happy`, `blink`, etc.) and does **not** include a tongue bone or `tongueOut` blendshape. Therefore, the `Tongue` prediction triggers a synchronized mouth-articulation and attentive head/gesture approximation.
- **Voice Module:** Generates mapped assistive command speech from classified motor-imagery classes; it does **not** decode imagined speech or free-form thoughts.
- **Wheelchair Module:** Runs purely as a **virtual simulation** in the browser; no physical wheelchair hardware is connected or controlled.
- **Visual Module:** Displays movement-class visual feedback; it does **not** reconstruct arbitrary imagined images from EEG.
