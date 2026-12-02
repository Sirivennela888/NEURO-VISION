# NEURO-VISION FastAPI Backend

Modular FastAPI backend for the **NEURO-VISION** 7-class EEG Conformer classification pipeline and assistive novelty feature mappings (3D Avatar, Visual Output, Voice Communication, and Virtual Wheelchair Simulation).

> **Important:** Predictions are produced **only** by a validated 7-class EEG Conformer checkpoint (`EEGConformerLite`). When `MODEL_PATH` does not yet point to a trained 7-class checkpoint, the backend safely reports `model_loaded: false` and returns HTTP `503` (`model_integration_pending`) on inference endpoints instead of fabricating predictions.

---

## 1. Seven-Class Contract

All model outputs and `/features/{class_name}` responses preserve this exact 7-class order:

1. `Left Fist`
2. `Right Fist`
3. `Both Fists`
4. `Left Hand`
5. `Right Hand`
6. `Both Feet`
7. `Tongue`

Default EEG input parameters (verified against the checkpoint when loaded):
- **Channels:** `22`
- **Time samples:** `512` (4.0 seconds at 128 Hz)
- **Sampling rate:** `128 Hz` (uploads at higher rates like `250 Hz` are resampled)
- **Bandpass filter:** `4–40 Hz` (4th-order Butterworth SOS)

---

## 2. Folder Structure

```text
backend/
├── __init__.py
├── main.py                  # FastAPI app factory, CORS, exception handlers
├── config.py                # Env settings (MODEL_PATH, CORS, EEG dimensions)
├── model_loader.py          # EEGConformerLite + strict 7-class checkpoint loader
├── preprocessing.py         # Shape validation, resampling, 4-40 Hz bandpass, scaling
├── schemas.py               # Pydantic request/response contracts
├── routes/
│   ├── health.py            # GET /health
│   ├── prediction.py        # GET /model/status, POST /predict, POST /predict/file
│   ├── history.py           # GET /history, GET /history/{item_id}, DELETE /history
│   ├── upload.py            # POST /upload-eeg
│   └── features.py          # GET /features/{class_name}
├── services/
│   ├── eeg_service.py       # .edf, .fif, .mat, .csv validation and extraction
│   ├── history_service.py   # SQLite persistent storage for verified predictions
│   └── prediction_service.py# Preprocessing + PyTorch inference + waveform preview
├── tests/
│   └── test_api.py          # Automated FastAPI TestClient suite
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Installation & Setup (Windows PowerShell)

From the repository root (`NEURO-VISION/`):

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
copy backend\.env.example backend\.env
```

---

## 4. Configuring the Final 7-Class Checkpoint

Once the 7-class `EEG Conformer` model checkpoint is ready, save it (for example at `models/eeg_conformer_7class.pt`) and configure `MODEL_PATH` in `backend/.env` or your environment:

```powershell
$env:MODEL_PATH = "models/eeg_conformer_7class.pt"
```

Expected checkpoint keys (matching `eeg_conformer_project/train_eeg_conformer.py` extended to 7 classes):
- `state_dict` (from `EEGConformerLite(..., n_classes=7)`)
- `n_channels` (default `22`)
- `n_classes` (`7`)
- `n_samples` (default `512`)
- `sampling_rate` (default `128`)
- `class_names` (optional; if provided must match the 7-class order above)
- `scaler_mean`, `scaler_scale` (training-set normalization statistics)

> Legacy 4-class checkpoints are automatically rejected with `model_status: "incompatible_checkpoint"`.

---

## 5. Running the FastAPI Server

From the repository root:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

---

## 6. API Endpoints & Examples

### `GET /health`
```json
{
  "status": "ok",
  "service": "NEURO-VISION Backend API",
  "version": "1.0.0",
  "model_loaded": false,
  "model_status": "pending_7_class_checkpoint",
  "model_architecture": "EEG Conformer",
  "model_path": "C:\\...\\models\\eeg_conformer_7class.pt"
}
```

### `GET /model/status`
Returns `model_available`, `model_loaded`, `supported_classes`, `expected_input` (`22` channels, `512` samples, `128` Hz, `[4.0, 40.0]` Hz bandpass), and checkpoint metadata.

### `POST /predict`
Request body (`22 x 512` numeric EEG matrix):
```json
{
  "eeg": [[0.12, -0.04, "... 512 samples ..."]],
  "sampling_rate": 128,
  "apply_bandpass": true
}
```
Response (when 7-class checkpoint is loaded):
```json
{
  "success": true,
  "predicted_class": "Left Fist",
  "confidence": 87.5,
  "probabilities": {
    "Left Fist": 87.5,
    "Right Fist": 3.0,
    "Both Fists": 2.5,
    "Left Hand": 2.0,
    "Right Hand": 1.5,
    "Both Feet": 2.0,
    "Tongue": 1.5
  },
  "model": "EEG Conformer",
  "status": "real_prediction"
}
```
Response when checkpoint is pending (`503 Service Unavailable`):
```json
{
  "success": false,
  "model": "EEG Conformer",
  "status": "model_integration_pending",
  "detail": "Checkpoint not found at '...'. Backend infrastructure is active; 7-class model integration is pending."
}
```

### `POST /upload-eeg`
Multipart form upload (`file`) supporting `.edf`, `.mat`, `.csv`, `.fif`. Validates extension, size (`MAX_UPLOAD_MB`), channel count (`>= 22`), and finite values.

### `POST /predict/file`
Multipart form upload (`file`) running extraction -> preprocessing -> 7-class EEG Conformer prediction. Automatically persists verified `real_prediction` results to SQLite (`HISTORY_DB_PATH`) and attaches `waveform_preview`, `history_id`, and `created_at`.

### `GET /history` & `GET /history/{item_id}`
Returns persisted real EEG prediction summaries (`id`, `created_at`, `filename`, `predicted_class`, `confidence`, `probabilities`, `num_trials`, `model`, `status`) or full entry details including `waveform_preview` and per-trial `trial_results`.

### `DELETE /history?confirm=true`
Clears persisted prediction history only when `confirm=true` is explicitly passed (`400 Bad Request` otherwise). Failed predictions (`422`) are never stored.

### `GET /features/{class_name}`
Example: `GET /features/Left%20Fist` returns decoupled payloads for `avatar`, `visual`, `voice`, and `wheelchair` (`simulation_only: true`, `hardware_connected: false`).

---

## 7. Connecting the React Frontend

CORS is pre-configured for Vite (`http://localhost:5173`, `http://127.0.0.1:5173`). During final integration, create a central API helper in the frontend (e.g. `frontend/src/services/api.js`):

```javascript
const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function getModelStatus() {
  const res = await fetch(`${API_BASE}/model/status`);
  if (!res.ok) throw new Error("Failed to fetch model status");
  return res.json();
}

export async function predictEegFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/predict/file`, {
    method: "POST",
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Prediction failed");
  return data;
}

export async function getFeatureActions(className) {
  const res = await fetch(`${API_BASE}/features/${encodeURIComponent(className)}`);
  if (!res.ok) throw new Error("Failed to fetch feature mapping");
  return res.json();
}
```

---

## 8. Render Free (512 MB RAM) Deployment & Ephemeral SQLite Note

A ready-to-use Render Blueprint is provided at [`render.yaml`](../render.yaml) together with [`backend/requirements-render.txt`](requirements-render.txt):

- **Root Directory:** `.` (repository root so `models/eeg_conformer_7class.pt` is resolved cleanly)
- **Build Command (CPU-only PyTorch):** `pip install --upgrade pip && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0" && pip install --no-cache-dir -r backend/requirements-render.txt`
- **Start Command (Single Worker):** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Memory Guardrails (`LOW_MEMORY_MODE=true`):** Caps uploads to `MAX_UPLOAD_MB=10` (all small `.edf`/`.csv` files supported) and `MAX_MAT_UPLOAD_MB=8` so large `40+ MB` multi-trial `.mat` files return a clear HTTP `413` error instead of triggering a 512 MB OOM crash.
- **SQLite Ephemeral Storage Limitation:** Render Free containers do not provide persistent disk across sleep/restarts/redeploys. `HISTORY_DB_PATH=/tmp/neurovision_prediction_history.db` persists prediction history cleanly while the container stays awake, **but resets to empty when Render Free sleeps or redeploys**. Use a Render Persistent Disk or external database if permanent cloud history retention is required.

---

## 9. Running Tests

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```
