# NEURO-VISION — Ready-to-Use EEG Demo Sample Pack

This folder contains **19 verified original motor-imagery EEG recordings** covering all **seven canonical NEURO-VISION classes**, organized for live mentor demonstrations and demo video recording using the existing frontend and 7-class EEG Conformer backend (`models/eeg_conformer_7class.pt`).

> **Zero Modification Guarantee:** Every file in `physionet/` and `bci_iv_2a/` is an exact byte-for-byte copy of the original dataset recording (verified via SHA-256). No model weights were changed, no thresholds were lowered, and no predictions or confidences were fabricated.

---

## 1. Quick-Pick Table (All 7 Canonical Classes)

| # | Target Class | Recommended Demo Sample(s) | Dataset | Recorded Prediction (`POST /predict/file`) | Whole-File Confidence | Extracted Trials | Highest Matching Single Trial Inside File | Wheelchair Safety Gate (`75%`) |
|---|---|---|---|---|---|---|---|---|
| **1** | **Left Fist** | `physionet/S021R08.edf`<br>`physionet/S047R08.edf`<br>`physionet/S037R12.edf` | PhysioNet EEGMMIDB | `Left Fist` | `34.87%`<br>`33.29%`<br>`33.26%` | `15`<br>`15`<br>`14` | Trial #3 (`39.46%`)<br>Trial #11 (`37.59%`)<br>Trial #5 (`34.40%`, `T1`) | `LEFT` -> Filtered to `STOP` (`<75%`) |
| **2** | **Right Fist** | `physionet/S015R12.edf`<br>`physionet/S015R08.edf`<br>`physionet/S044R08.edf` | PhysioNet EEGMMIDB | `Right Fist` | `48.33%`<br>`45.09%`<br>`43.61%` | `15`<br>`15`<br>`15` | Trial #12 (`61.12%`, `T2`)<br>Trial #9 (`66.13%`, `T2`)<br>Trial #15 (`65.41%`, `T2`) | `RIGHT` -> Filtered to `STOP` (`<75%`) |
| **3** | **Both Fists** | `physionet/S024R10.edf`<br>`physionet/S024R14.edf`<br>`physionet/S024R06.edf` | PhysioNet EEGMMIDB | `Both Fists` | `36.92%`<br>`36.84%`<br>`36.50%` | `15`<br>`15`<br>`15` | Trial #11 (`40.97%`)<br>Trial #5 (`41.49%`, `T1`)<br>Trial #10 (`41.34%`) | `STOP` (`<75%`) |
| **4** | **Left Hand** | `bci_iv_2a/A02T.mat`<br>`bci_iv_2a/A05E.mat` | BCI Competition IV-2a | `Left Hand` | `31.74%`<br>`31.63%` | `288`<br>`288` | Trial #132 (`45.45%`)<br>Trial #122 (`54.08%`, `left hand`) | `LEFT` -> Filtered to `STOP` (`<75%`) |
| **5** | **Right Hand** | `bci_iv_2a/A02E.mat`<br>`bci_iv_2a/A07T.mat` | BCI Competition IV-2a | `Right Hand` | `39.10%`<br>`29.16%` | `288`<br>`288` | Trial #99 (`71.08%`)<br>Trial #7 (`57.38%`, `right hand`) | `RIGHT` -> Filtered to `STOP` (`<75%`) |
| **6** | **Both Feet** | `physionet/S033R14.edf`<br>`physionet/S033R06.edf`<br>`physionet/S043R10.edf` | PhysioNet EEGMMIDB | `Both Feet` | `57.52%`<br>`44.80%`<br>`42.78%` | `15`<br>`15`<br>`15` | Trial #15 (`83.22%`, `T2`)<br>Trial #6 (`85.92%`, `T2`)<br>Trial #14 (`82.09%`, `T2`) | `FORWARD` -> Filtered to `STOP` (`<75%`) |
| **7** | **Tongue** | `bci_iv_2a/A03E.mat`<br>`bci_iv_2a/A03T.mat`<br>`bci_iv_2a/A08E.mat` | BCI Competition IV-2a | `Tongue` | `54.63%`<br>`50.72%`<br>`41.60%` | `288`<br>`288`<br>`288` | Trial #200 (`89.21%`, `tongue`)<br>Trial #56 (`88.94%`, `tongue`)<br>Trial #45 (`91.40%`, `tongue`) | `STOP` (`<75%`) |

Full per-file metadata and annotations are recorded in [`demo_samples_manifest.csv`](demo_samples_manifest.csv).

---

## 2. Where to Upload in the NEURO-VISION Frontend

All `.edf` and `.mat` files in `demo_samples/` are verified (`<= 44.1 MB`, within the `64 MB` backend limit) and upload directly through any of these routes:

- **EEG Prediction & Persistent History Dashboard (`/prediction-dashboard`):**
  Upload here to inspect the `4–40 Hz` filtered microvolt waveforms (`FZ`, `C3`, `CZ`, `C4`), whole-recording class & confidence, 7-class probability bars, per-trial table (`T0` rest excluded), persistent SQLite history across reloads, and side-by-side comparison.
- **General Upload -> Results Flow (`/upload/prediction`, `/upload/avatar`, `/upload/visual`, `/upload/voice`, `/upload/wheelchair`):**
  Upload any sample here to view `/results` first and then click `"Launch 3D Avatar"`, `"View Visual Output"`, `"Launch Voice Communication"`, `"Launch Wheelchair Simulation"`, or `"Open Prediction Dashboard & History"`.
- **Direct Novelty Upload Controls:**
  `/avatar` (click Browse -> **Launch**), `/voice` (**Classify & Speak Command**), `/visual` (**Upload EDF / EEG for Real Prediction**), and `/wheelchair` (**Select EDF / EEG file -> Run Real EEG**).

---

## 3. Best Samples for Each Novelty (Recommended Demo Flow)

1. **Novelty 5 — EEG Prediction Dashboard (`/prediction-dashboard`):**
   - Upload `physionet/S033R14.edf` (`Both Feet`, `57.52%`, `15` trials — scroll the Per-Trial table to highlight Trial #15 `83.22%`) and `physionet/S015R12.edf` (`Right Fist`, `48.33%`).
   - Refresh the browser to demonstrate database persistence, then click **Compare** to compare `S033R14.edf` vs `S015R12.edf` side by side.
2. **Novelty 1 — 3D Anime Avatar (`/avatar`):**
   - Demonstrate distinct body animations cleanly across all posture categories using:
     - **Fist close (arm down):** `physionet/S021R08.edf` (`Left Fist`), `physionet/S015R12.edf` (`Right Fist`), `physionet/S024R10.edf` (`Both Fists`)
     - **Outward open-hand gesture:** `bci_iv_2a/A02T.mat` (`Left Hand`), `bci_iv_2a/A02E.mat` (`Right Hand`)
     - **Leg/foot stepping motion:** `physionet/S033R14.edf` (`Both Feet`)
     - **Facial articulation cue (`aa`/`oh` expressions):** `bci_iv_2a/A03E.mat` (`Tongue`)
3. **Novelty 2 — Voice Communication (`/voice`):**
   - Upload `physionet/S015R12.edf` (`Right Fist` -> `"Right fist imagined. Turning wheelchair right."`) and `physionet/S033R14.edf` (`Both Feet` -> `"Both feet imagined. Moving forward."`). Note honestly that Voice maps the classified motor class to predefined command phrases (not imagined speech decoding).
4. **Novelty 3 — Visual Output (`/visual`):**
   - Upload `physionet/S024R10.edf` (`Both Fists`) or `bci_iv_2a/A02E.mat` (`Right Hand`) via `/upload/visual` -> `/results` -> **View Visual Output** to show the SVG biomechanical illustration and softmax distribution.
5. **Novelty 4 — Wheelchair Assistance Simulation (`/wheelchair`):**
   - **Step A (Real EEG + 75% Safety Gate):** Upload `physionet/S033R14.edf` via top-right **Run Real EEG**. Explain that although `Both Feet` maps to `FORWARD`, the averaged multi-trial recording confidence (`57.52%`) is below the `75%` clinical safety threshold, so the Safety Guard intentionally holds the virtual wheelchair safely at **`STOP`** (`LIVE EEG MODE`).
   - **Step B (Simulator Movement Demo):** Next, click **`Both Feet (88%)`**, **`Left Fist (87%)`**, **`Right Fist (91%)`**, and **`Tongue (90%)`** under **Feed EEG Motor-Imagery Epoch into Wheelchair** (or click **Stream EEG Sequence**) to show accepted commands (`>= 75%`) moving the wheelchair forward, turning left/right, avoiding obstacles, and stopping safely (`DEMO MODE` — virtual simulation only, zero real hardware).

---

## 4. Why Mixed Recordings Produce Aggregate Confidences

Neither PhysioNet `.edf` runs nor BCI Competition IV-2a `.mat` files contain only a single isolated class:
- Each PhysioNet `.edf` run (`14–15` motor-imagery trials, `T0` rest excluded) alternates **`T1`** and **`T2`** tasks (e.g. `S033R06.edf` mixes `7` Both Fists + `8` Both Feet trials).
- Each BCI Competition IV-2a `.mat` file (`288` trials) contains **`72`** trials each of Left Hand, Right Hand, Feet, and Tongue.

When `POST /predict/file` runs, the backend classifies every extracted 4-second trial individually (`trial_results` — where individual trials reach `82–91%` confidence, such as `S033R06.edf` Trial `#6` at `85.92%` and `A08E.mat` Trial `#45` at `91.40%`) and reports the **mean softmax probability** across all trials in the file (`probs_batch.mean(axis=0)`). Averaging across multiple competing classes in a single recording naturally keeps whole-file confidence around `30–58%`.

### Real EEG Predictions vs. Simulator Inputs

| Mode | Triggered By | Banner Shown | Wheelchair Threshold Behavior |
| --- | --- | --- | --- |
| **Real EEG Conformer Inference** | Top upload / `/upload/*` / `/prediction-dashboard` -> `POST /predict/file` | `REAL EEG CONFORMER PREDICTION` / `LIVE EEG MODE` | Evaluates genuine checkpoint output (`models/eeg_conformer_7class.pt`); rejects `< 75%` to `STOP` |
| **Simulator Replay & Manual Override** | `/wheelchair` `Saved EEG Trial Epochs`, `Stream EEG Sequence`, or `Manual Override` buttons | `DEMO MODE` / `Manual Control` | High-confidence (`84–94%`) epoch presets or manual buttons specifically for demonstrating virtual arena navigation & obstacle avoidance |

---

## 5. GitHub Safety, Licensing & Reproduction Sources

Because [`../.gitignore`](../.gitignore) ignores `*.edf` and `*.mat`, the raw binary recordings in `physionet/` (`~29.3 MB`) and `bci_iv_2a/` (`~293 MB`) stay out of GitHub while `demo_samples/README.md` and `demo_samples/demo_samples_manifest.csv` document the exact provenance:

1. **PhysioNet EEG Motor Movement/Imagery Dataset (`eegmmidb v1.0.0`, ODC-By 1.0):**
   Schalk, G. et al., PhysioNet (`https://physionet.org/content/eegmmidb/1.0.0/`). Re-download selected demo runs in Python via MNE:
   ```powershell
   .\backend\.venv\Scripts\python.exe -c "import mne; [mne.datasets.eegbci.load_data(s, r) for s, r in [(15,[8,12]),(21,[8]),(24,[6,10,14]),(33,[6,14]),(37,[12]),(43,[10]),(44,[8]),(47,[8])]]"
   ```
2. **BCI Competition IV Dataset 2a (`BNCI Horizon 2020 001-2014`):**
   Brunner, C., Leeb, R., Müller-Putz, G., Schlögl, A., & Pfurtscheller, G. (`https://bnci-horizon-2020.eu/database/data-sets`, Dataset `001-2014`: files `A02T.mat`, `A02E.mat`, `A03T.mat`, `A03E.mat`, `A05E.mat`, `A07T.mat`, `A08E.mat`).
