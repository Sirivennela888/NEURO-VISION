# EEG Conformer-style + μ/β comparison + fixed-position avatar

## Important scientific limitation
BCI Competition IV-2a contains four *motor-imagery* classes: left hand, right hand, feet, and tongue. It does not label arbitrary imagined objects, and this project does **not** decode a continuous joint angle. The avatar's angle is a visualization parameter. Call the network "EEG Conformer-style" or "compact Conformer-inspired model", not an exact reproduction of a published EEG Conformer implementation.

## 1. Install
Use Python 3.11 if possible (3.12 may also work, but if MOABB/MNE installation errors occur, create a 3.11 environment).

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation:
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Train
First run downloads/caches BCI IV-2a through MOABB. Ensure stable internet and enough disk space.
```powershell
python train_eeg_conformer.py
```
Default uses subjects 1–9, up to 30 epochs, and evaluates four configurations: 4–40 Hz, μ (8–14 Hz), β (14–30 Hz), and μ+β channel fusion. CPU training may take hours depending on laptop. To confirm setup quickly:
```powershell
python train_eeg_conformer.py --subjects 1 --epochs 2 --max-trials 40 --configs mu_beta_fusion
```
After the smoke test, run the full experiment. If short on time, use fewer subjects / epochs, but report that honestly.

## 3. Launch avatar
In another terminal, from this folder:
```powershell
streamlit run app.py
```
The avatar is a working CSS animation and does not require a downloaded image. Use the class selector to demonstrate each class. This is a visualization demo; it is not a live EEG classifier until model inference is explicitly wired to a supported input pipeline.

## 4. Outputs
Saved to `results/`:
- `comparison_results.csv` — accuracy / macro-F1 table
- `comparison_plot.png` — comparison bar chart
- `detailed_results.json` — per-class metrics and confusion matrices
- `*_history.csv` — epoch histories
- `*.pt` — trained model weights

## 5. Evaluation caveat
The script uses a stratified random trial-level train/validation/test split across the selected subjects. It is not subject-independent evaluation, and results should not be claimed as cross-subject generalization. For a stronger later experiment, hold out complete subjects or use official train/evaluation sessions with their correct labels.

## 6. Suggested one-day plan
1. Install and run the smoke test first.
2. Start the full training job and keep the laptop plugged in.
3. Start `streamlit run app.py` while training runs; the comparison table appears after results are saved.
4. Prepare slides with dataset details, preprocessing, architecture, μ/β ablation, held-out trial metrics, confusion matrix, and honest limitations.
5. Do not promise an accuracy number before measuring it.
