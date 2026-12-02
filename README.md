# NEURO-VISION — EEG-Based Intelligent Interaction and Assistive Technology System

**NEURO-VISION** is an end-to-end assistive motor-imagery Brain–Computer Interface (BCI) platform combining a trained **7-Class EEG Conformer (`EEGConformerLite`)**, a **FastAPI** signal-processing and persistent-history backend, and a **React + Vite + Three.js (`@pixiv/three-vrm`)** frontend across five integrated assistive and diagnostic novelties.

---

## 1. Objectives & Overview

- Classify real multi-channel motor-imagery EEG recordings (`.edf`, `.mat`, `.csv`, `.fif`) into **seven distinct motor-imagery classes** using a single unified PyTorch checkpoint (`models/eeg_conformer_7class.pt`).
- Standardize heterogeneous recording formats automatically via canonical 22-channel alignment, `T0` rest/EOG exclusion, resampling (`128 Hz`), zero-phase `4–40 Hz` bandpass filtering, and saved training-set standardization.
- Power **five interactive novelties** from real EEG Conformer inference without introducing unverified models or replacing real predictions with fake backend outputs:
  1. **3D Anime Avatar (`/avatar`)**
  2. **Voice Communication (`/voice`)**
  3. **Visual Output (`/visual`)**
  4. **Wheelchair Assistance Simulation (`/wheelchair`)**
  5. **EEG Prediction & Persistent History Dashboard (`/prediction-dashboard`)**

---

## 2. Seven-Class Motor Imagery Contract

All dataset mappings, model outputs, backend responses, and frontend visualizations preserve this exact class order (`0`–`6`):

| Index | Class Label | Dataset Source & Event Mapping |
| --- | --- | --- |
| `0` | `Left Fist` | PhysioNet EEGMMIDB — Runs `04, 08, 12` (`T1`) |
| `1` | `Right Fist` | PhysioNet EEGMMIDB — Runs `04, 08, 12` (`T2`) |
| `2` | `Both Fists` | PhysioNet EEGMMIDB — Runs `06, 10, 14` (`T1`) |
| `3` | `Left Hand` | BCI Competition IV-2a (`BNCI 001-2014`) — Left hand |
| `4` | `Right Hand` | BCI Competition IV-2a (`BNCI 001-2014`) — Right hand |
| `5` | `Both Feet` | Harmonised across PhysioNet Runs `06, 10, 14` (`T2`) and BCI IV-2a Feet |
| `6` | `Tongue` | BCI Competition IV-2a (`BNCI 001-2014`) — Tongue |

- Resting `T0` annotations (PhysioNet) and EOG channels (`EOG1`, `EOG2`, `EOG3` in BCI IV-2a) are excluded during extraction and training.
- `Left Fist` / `Right Fist` are kept distinct from `Left Hand` / `Right Hand`.

---

## 3. System Architecture & Workflow

```text
EEG Recording Upload (.edf / .mat / .csv / .fif)
        │
        ▼
MNE / SciPy Extraction & Event-Locked 4.0 s Windowing (T0 Rest Excluded)
        │
        ▼
Canonical 22-Channel Alignment (FZ, FC3, ..., POZ) + 128 Hz Polyphase Resampling
        │
        ▼
4.0–40.0 Hz 4th-Order Zero-Phase Butterworth Bandpass + Saved StandardScaler
        │
        ▼
7-Class EEG Conformer (EEGConformerLite: Temporal/Spatial Conv + 2-Layer Transformer)
        │
        ├──► Per-Trial Breakdown + Recording-Level Mean Softmax + 4-Ch Waveform Preview
        │
        ├──► SQLite History Store (backend/data/prediction_history.db)
        │
        └──► Five Frontend Novelties:
               1. /avatar                 — Three.js + @pixiv/three-vrm Gesture Animation
               2. /voice                  — Predefined Class Command Speech (Web Speech API)
               3. /visual                 — SVG Biomechanical & Neural Visual Feedback
               4. /wheelchair             — Software-Only Safety-Gated 2D Simulator
               5. /prediction-dashboard   — Real Waveform, 7-Class Bars, History & Comparison
```

---

## 4. Datasets, Preprocessing & EEG Conformer Architecture

### Dataset Sources
- **PhysioNet EEG Motor Movement/Imagery Dataset (`eegmmidb v1.0.0`, Schalk et al.):** `47` subjects, motor-imagery runs `R04, R06, R08, R10, R12, R14` (`160 Hz`), covering `Left Fist`, `Right Fist`, `Both Fists`, and `Both Feet`. Accessible publicly via MNE: `mne.datasets.eegbci.load_data(subject, runs)`.
- **BCI Competition IV Dataset 2a (`BNCI 001-2014`, Brunner et al.):** `9` subjects (`A01`–`A09`, `250 Hz`, 22 EEG + 3 EOG channels), covering `Left Hand`, `Right Hand`, `Feet`, and `Tongue`. Accessible publicly via MOABB / BNCI Horizon 2020.

### Preprocessing Pipeline (`backend/preprocessing.py` & `backend/services/eeg_service.py`)
1. **Channel Standardization:** Canonical 22 motor-cortex sensors in exact order:
   `FZ, FC3, FC1, FCZ, FC2, FC4, C5, C3, C1, CZ, C2, C4, C6, CP3, CP1, CPZ, CP2, CP4, P1, PZ, P2, POZ`.
2. **Epoch Windowing:** `4.0` second event-locked motor-imagery windows (`T0` resting intervals rejected; rest-only files return HTTP `422`).
3. **Resampling:** Polyphase filtering (`scipy.signal.resample_poly`) to `128 Hz`, yielding `(22, 512)` per trial.
4. **Bandpass Filtering:** `4.0–40.0 Hz` 4th-order Butterworth zero-phase (`scipy.signal.sosfiltfilt`).
5. **Normalization:** Per-channel `scaler_mean` and `scaler_scale` stored inside `models/eeg_conformer_7class.pt`.

### Model Architecture (`EEGConformerLite` in `backend/model_loader.py`)
- **Total Parameters:** `110,362` (`46` state tensors)
- **Temporal & Spatial Patch Embedding:**
  `Conv2d(1 -> 16, kernel=(1, 25))` -> `BatchNorm2d` + `ELU` -> spatial `Conv2d(16 -> 32, kernel=(22, 1))` -> `BatchNorm2d` + `ELU` -> `AvgPool2d(1, 4)` + `Dropout(0.35)` -> `Conv2d(32 -> 64, kernel=(1, 15))` -> `BatchNorm2d` + `ELU` -> `AvgPool2d(1, 4)` -> `Dropout(0.35)`
- **Transformer Encoder:** `2` encoder layers (`d_model=64`, `nhead=4`, `dim_feedforward=128`, `activation="gelu"`, `norm_first=True`, `dropout=0.35`)
- **Classification Head:** Temporal mean pooling -> `LayerNorm(64)` -> `Dropout(0.35)` -> `Linear(64 -> 7)`

### Checkpoint & Measured Evaluation Metrics

- **Included Checkpoint:** [`models/eeg_conformer_7class.pt`](models/eeg_conformer_7class.pt) (`~447 KB`) is committed directly in this repository (`!models/eeg_conformer_7class.pt` in `.gitignore`), so no separate external download is required after cloning.
- **Measured Evaluation Results (`seed=42`, `subject_independent_split`, `Best Epoch: 10`, `1,737` test samples):**
  - **Training Accuracy:** `38.95%`
  - **Validation Accuracy:** `29.35%`
  - **Validation Macro F1:** `26.90%`
  - **Test Accuracy:** `38.40%`
  - **Test Macro F1:** `37.65%`

---

## 5. Setup & Running Instructions

### Verified Runtime Versions
- **Python:** `3.12.10` (`3.11+` supported)
- **Node.js / npm:** Node `v24.15.0` / npm `11.14.1` (`Node v20+` supported)

### A. Backend Setup (FastAPI)

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\.venv\Scripts\pip install -r backend\requirements.txt
copy backend\.env.example backend\.env
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- Default API URL: `http://127.0.0.1:8000` (Swagger docs: `http://127.0.0.1:8000/docs`).
- Environment variables in [`backend/.env.example`](backend/.env.example):
  - `MODEL_PATH=models/eeg_conformer_7class.pt`
  - `HISTORY_DB_PATH=backend/data/prediction_history.db` *(created automatically at runtime and ignored by Git)*
  - `MAX_UPLOAD_MB=64` *(supports larger multi-trial `.mat` files)*
  - `ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000`

### B. Frontend Setup (React + Vite)

In a second terminal from `frontend/`:

```powershell
npm ci
# Optional override if backend is on a non-default port:
# $env:VITE_API_URL = "http://127.0.0.1:8000"
npm run dev
```

- Default Frontend URL: `http://localhost:5173`

### C. Downloading Public Sample EDF Recordings (For Fresh Machines)

To download real PhysioNet EDF test files anywhere using MNE:

```powershell
.\backend\.venv\Scripts\python.exe -c "import mne; print(mne.datasets.eegbci.load_data(47, [4])); print(mne.datasets.eegbci.load_data(7, [6]))"
```

---

## 6. Five Novelties & Screenshots

| Feature | Route | Description |
| --- | --- | --- |
| **Main Dashboard** | `/dashboard` | Live backend status indicator (`22ch × 512 @ 128Hz`), navigation cards, and entry link to EEG Prediction & History Dashboard |
| **1. 3D Anime Avatar** | `/avatar` | Three.js + `@pixiv/three-vrm` humanoid character (`frontend/public/models/neurovision_avatar.vrm`) executing 7 class gestures from live EDF/MAT inference |
| **2. Voice Communication** | `/voice` | Synthesizes predefined assistive command phrases corresponding to the predicted motor-imagery class via the browser Web Speech API |
| **3. Visual Output** | `/visual` | Displays animated SVG movement illustrations, 7-class probability bars, and class explanations from live EEG Conformer predictions |
| **4. Wheelchair Simulation** | `/wheelchair` | Software-only 2D obstacle-aware arena translating 7 EEG classes to 4 commands (`LEFT`, `RIGHT`, `FORWARD`, `STOP`) behind a configurable confidence safety gate |
| **5. EEG Prediction & Persistent History Dashboard** | `/prediction-dashboard` | Displays `4–40 Hz` filtered microvolt traces (`FZ`, `C3`, `CZ`, `C4`), 7-class distribution, per-trial table, SQLite-backed history across restarts, side-by-side comparison, and confirmation-gated clear |

### Verified Application Screenshots

![NEURO-VISION Main Dashboard](docs/screenshots/dashboard.png)

![EEG Prediction and Persistent History Dashboard](docs/screenshots/prediction_dashboard.png)

![3D VRM Avatar Novelty](docs/screenshots/avatar_3d.png)

![Voice Communication Novelty](docs/screenshots/voice_communication.png)

![Visual Output Novelty](docs/screenshots/visual_output.png)

![Wheelchair Assistance Virtual Simulation](docs/screenshots/wheelchair_simulation.png)

---

## 7. API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health and loaded checkpoint indicator |
| `GET` | `/model/status` | Architecture, `7` canonical classes, tensor shape (`[1, 22, 512]`), checkpoint metadata |
| `POST` | `/upload-eeg` | Validate EEG upload and return channel/trial/preview statistics |
| `POST` | `/predict` | Classify a JSON `22 x 512` EEG matrix with `EEGConformerLite` |
| `POST` | `/predict/file` | Run extraction + preprocessing + 7-class inference + `waveform_preview`, persisting verified runs (`status == "real_prediction"`) to SQLite |
| `GET` | `/history` | List persisted real EEG prediction summaries (newest first) |
| `GET` | `/history/{item_id}` | Retrieve full stored prediction details, waveform traces, and trial breakdown |
| `DELETE` | `/history?confirm=true` | Clear persisted history only when explicit `confirm=true` is supplied (`400` otherwise) |
| `GET` | `/features/{class_name}` | Return assistive metadata for Avatar, Visual, Voice, and simulated Wheelchair |

---

## 8. Mentor Demonstration Guide & Fallbacks

### Recommended Live Demo Sequence
1. Verify backend (`http://127.0.0.1:8000/model/status`) and frontend (`http://localhost:5173/login`).
2. Sign in on `/login` -> confirm green `"EEG Conformer Active · 7 Classes (22ch × 512 @ 128Hz)"` on `/dashboard`.
3. Open **EEG Prediction & History Dashboard (`/prediction-dashboard`)**:
   - Upload `S047R04.edf` -> inspect predicted class, `4–40 Hz` EEG traces (`FZ`, `C3`, `CZ`, `C4`), 7-class bars, and 15-row trial breakdown.
   - Upload `S007R06.edf` -> refresh the browser to demonstrate SQLite persistence -> toggle **Compare** to compare both recordings side by side.
4. Open **3D Avatar (`/avatar`)**, upload an EDF/MAT file, and click **Launch** to trigger real EEG Conformer bone/expression animation.
5. Open **Voice (`/voice`)** -> upload/classify a recording to trigger Web Speech API synthesis.
6. Open **Visual Output (`/visual`)** via `/upload/visual` -> `/results` -> **View Visual Output**.
7. Open **Wheelchair Simulation (`/wheelchair`)** -> observe the `VIRTUAL SIMULATION ONLY` banner, run a real EDF prediction, show the 75% safety threshold gating low-confidence averaged outputs safely to `STOP`, and demonstrate **Manual Override** movement in the 2D arena.

### Troubleshooting / Fallback Steps
- **CORS or Offline Engine Banner:** Ensure `ALLOWED_ORIGINS` in `backend/.env` matches the frontend port (`http://localhost:5173` or custom Vite port) and `VITE_API_URL` points to the running FastAPI port.
- **Port Already in Use:** Run uvicorn on another port (e.g., `--port 8001`) and set `$env:VITE_API_URL="http://127.0.0.1:8001"` + `ALLOWED_ORIGINS`.
- **Upload Fails with 422:** Confirm the uploaded `.edf`/`.mat` contains at least `22` EEG channels and at least one non-`T0` motor-imagery trial (`backend/tests/test_api.py` includes rest-only `422` verification). Failed predictions are never written to history.

---

## 9. Render Free Deployment (`512 MB` RAM)

[`render.yaml`](render.yaml) configures a single-worker CPU-only backend deployment for Render Free:
- **Root Directory:** `.` | **Python:** `3.12.10` | **Workers:** `--workers 1` (`WEB_CONCURRENCY=1`, `TORCH_NUM_THREADS=1`)
- **CPU-Only PyTorch Build:** Installs `torch` from `https://download.pytorch.org/whl/cpu` + [`backend/requirements-render.txt`](backend/requirements-render.txt) (no CUDA libraries).
- **Safe Upload Caps:** `MAX_UPLOAD_MB=10` and `MAX_MAT_UPLOAD_MB=8` keep single-trial `.csv` and PhysioNet `.edf` recordings (`~2.44 MB`) working while rejecting heavy `40+ MB` multi-trial `.mat` files cleanly with HTTP `413` before hitting 512 MB RAM limits.
- **Ephemeral SQLite Limitation:** Render Free instances reset `/tmp` and container local storage whenever the service sleeps after inactivity or redeploys; persisted prediction history works within an active session but requires persistent disk or an external DB for long-term cloud retention.

---

## 10. Automated Verification Commands

```powershell
# Backend test suite (runs FastAPI TestClient across checkpoint, EDF extraction, preprocessing, and SQLite history)
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v

# Frontend lint and production build
npm --prefix frontend run lint
npm --prefix frontend run build
```

---

## 10. Academic Integrity & Limitations

1. **Subject-Independent 7-Class Difficulty & Mixed Runs:** Subject-independent 7-class motor-imagery classification achieved `38.40%` test accuracy (`37.65%` test macro F1) across `1,737` test trials. Individual PhysioNet `.edf` runs contain `~15` alternating `T1`/`T2` trials (`2` motor classes per file), and BCI IV-2a `.mat` files contain `288` mixed 4-class trials; therefore, recording-level probabilities represent mean softmax aggregation across all extracted trials rather than single-class ground truth.
2. **Predefined Voice Commands (No Imagined-Speech Decoding):** `/voice` speaks mapped assistive phrases corresponding to the predicted motor-imagery class; it does **not** decode imagined words or continuous speech from EEG.
3. **Virtual Wheelchair Simulation Only (No Hardware Control):** `/wheelchair` executes exclusively in the browser 2D simulator (`simulation_only: true`, `hardware_connected: false`) and does not actuate physical hardware.
4. **VRM 1.0 Tongue Representation:** `neurovision_avatar.vrm` uses VRM 1.0 humanoid bones and facial blendshapes (`aa`, `oh`) because the VRM rig has no tongue bone or tongue-out blendshape.
5. **Visual Output Scope:** `/visual` renders symbolic biomechanical illustrations matched to the 7 motor classes; it does **not** reconstruct arbitrary mental imagery.
