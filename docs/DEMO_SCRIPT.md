# ToolWearAI — 5-Minute Live Presentation & Plan B Script

Designed for three BEC AI & ML presenters splitting the story cleanly (**Speaker 1: Problem & Data**, **Speaker 2: ML Models & Honesty**, **Speaker 3: Live Demo & ESP32 Rig**).

---

## Pre-Demo Checklist (2 Minutes Before Examiners Arrive)

Run from `c:\Users\Saniya\Desktop\toolwear-ai`:

```powershell
# Terminal 1 (Flask ESP32 ingest server on port 5000):
Remove-Item data\live\rig_log.csv -ErrorAction SilentlyContinue
venv\Scripts\python.exe firmware\ingest_server.py --host 0.0.0.0 --port 5000

# Terminal 2 (Streamlit dashboard):
venv\Scripts\python.exe -m streamlit run app/main.py
```

Have one pre-check terminal ready with:
- `venv\Scripts\python.exe scripts\simulate_esp32_post.py --url http://127.0.0.1:5000/ingest --count 25`
- `venv\Scripts\python.exe -m toolwear.predict data\samples\c6_moderate_cut115_window.csv`

---

## Five-Minute Run of Show

### 0:00 – 1:00 | Speaker 1: Problem, Dataset & Streaming Pipeline
- **Screen:** `Overview` -> `Pipeline Explorer`
- **Talking points:**
  - CNC tool flank wear causes surface defects and broken cutters if changed too late, or wastes carbide inserts if changed on a fixed timer (**SDG 9 & SDG 12**).
  - Using real **PHM2010** CNC milling data (`6` cutters × `315` cuts × `50 kHz`, `7` channels: 3 cutting forces, 3 vibration axes, AE RMS), we stream one CSV at a time (`119 MB` peak RAM), detect the steady cutting plateau with a `10%` safety margin (`0` ramp contamination), and extract **`133` raw features** per `0.1 s` window (`reports/results/feature_qa.json`).

### 1:00 – 2:30 | Speaker 2: Course-List ML, LOCO Results & Honest Limits
- **Screen:** `Model Performance` (stay on `demo_c6`, default held-out test bundle)
- **Talking points:**
  - Every model strictly follows the **course list (Rule R1)** — no external deep-learning frameworks, checked automatically by pytest.
  - We split by **Leave-One-Cutter-Out (LOCO)**: train on 2 physical cutters, tune inside `GroupKFold`, and test on the 3rd unseen cutter (`test_loco_cutters_disjoint...` + 133-feature leakage test).
  - Point to the `60 um` capped regression chart & table (`reports/results/loco_regression_summary.csv`):
    - **Best Regressor:** `KNeighborsRegressor` (`raw`) at **MAE `13.72 ± 1.31 um`**, clearly beating the no-sensor `Baseline_CutNumberLinear` (`19.52 um`).
    - **Best Classifier (Second Opinion):** `SVC` (`raw`) at **Macro F1 `0.865 ± 0.029`**, `88.0%` accuracy, and **`0` two-class `fresh <-> worn` jumps** (`reports/results/loco_classification_summary.csv`).
    - Point to the clipped bars (`180.2 um` `LinearRegression` and `1649.8 um` `MLPRegressor` under `baseline_calibrated`) as proof that we tested per-cutter calibration and **raw features honestly won**.

### 2:30 – 3:45 | Speaker 3: Unified Inference, R4 & Invalid-Input Safety
- **Screen:** `Analyzer` -> `Batch Analysis` -> `Test Lab`
- **Action:**
  1. On `Analyzer`, upload `data/samples/c6_moderate_cut115_window.csv`: show the gauge, **derived status** (`MONITOR`, from `KNN` wear via `config/config.yaml` — Rule R4 guarantees wear value and status never contradict), `SVC` second-opinion probability, and real uploaded **Signals** + **FFT Spectrum** tabs.
  2. Switch briefly to `c6_eol_cut315_window.csv` or mention the **KNN training ceiling** note near `175–176 um`.
  3. On `Test Lab`, show `c2_unlabelled_cut150.csv` tagged `"no ground truth"` and an invalid file (`invalid_wrong_sampling_rate.csv` or `invalid_nan.csv`) rejected with a clear message and zero tracebacks.

### 3:45 – 5:00 | Speaker 3: ESP32 Hardware Rig & Honest Scope (Rule R8)
- **Screen:** `Live Rig` (`Live Ingest Server Feed`, `http://127.0.0.1:5000/latest`)
- **Action:** Trigger live POSTs (from the hardware ESP32 or `scripts/simulate_esp32_post.py`), click **Refresh Feed**, and drag the threshold slider slightly.
- **Talking points:**
  - Hardware is ESP32 + `MPU6050` (`GPIO21/22`) + analog sound sensor on `GPIO34` (`ADC1`, safe with Wi-Fi) + 12V motor via supervisor-approved driver + flyback diode (BOM total **`1,260 INR`**, **no current sensor**).
  - **Honest scope:** Because the rig only measures ~800–1000 Hz vibration and relative sound (`0..1`), it **cannot** feed the 7-channel `50 kHz` PHM2010 models. This page deliberately shows a vibration threshold indicator (`g RMS`), **not** a wear prediction in `um`.
  - Conclude with `pytest`: all unit, leakage, R1, R4, manifest, dashboard, and ingest validation tests pass.

---

## Plan B — Fallback Playbook If Something Fails During Demo

### Plan B1: College Wi-Fi Blocks ESP32 -> Laptop (`POST /ingest` fails)
1. Switch both the laptop and ESP32 `secrets.h` to a **phone 2.4 GHz hotspot** (`docs/ESP32_RIG.md` Section 7).
2. Ensure Windows Firewall allows inbound **TCP port `5000`**.
3. **Instant zero-network backup:** In PowerShell on the same laptop, run `venv\Scripts\python.exe scripts\simulate_esp32_post.py --url http://127.0.0.1:5000/ingest --count 25` to populate the exact same `Live Ingest Server Feed`, OR select **`Simulated Rig Log (SIMULATED)`** right on the `Live Rig` page (`ESP32_SIMULATED_rig_log.csv`).

### Plan B2: Hardware Board / MPU6050 I2C Fails (`WHO_AM_I` error or loose wire)
1. Show Serial Monitor `MODE_RAW` or the `WHO_AM_I` diagnostic message in [esp32_rig.ino](../firmware/esp32_rig/esp32_rig.ino) as an example of fail-safe error handling.
2. Immediately run `scripts/simulate_esp32_post.py` into `ingest_server.py` (showing the live Flask terminal accepting windows + `Live Rig` updating) while walking through the ASCII wiring diagram and 5-step bring-up checklist in [`docs/ESP32_RIG.md`](ESP32_RIG.md).

### Plan B3: Streamlit Browser Crashes or Port Conflict
1. Restart Streamlit on a clean port: `venv\Scripts\python.exe -m streamlit run app/main.py --server.port 8502`.
2. **CLI-only fallback if browser fails completely:** Run live predictions and report proof directly in PowerShell:
   ```powershell
   venv\Scripts\python.exe -m toolwear.predict data\samples\c6_fresh_cut010_window.csv
   venv\Scripts\python.exe -m toolwear.predict data\samples\c6_eol_cut315_window.csv
   venv\Scripts\python.exe -m toolwear.predict data\samples\c2_unlabelled_cut150.csv
   venv\Scripts\python.exe -m toolwear.predict data\samples\invalid_wrong_sampling_rate.csv --sampling-rate 25000
   type reports\RESULTS.md
   ```
   Also point to static pre-rendered plots in `reports/figures/` (`wear_curves.png`, `steady_cut_detection.png`, `parity_plots.png`, `confusion_matrices.png`, `sensor_ablation.png`, `feature_importance.png`).
