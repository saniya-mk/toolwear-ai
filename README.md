# ToolWearAI — ML-Based Tool Wear Prediction in CNC Machines

Final-year mini project at **Basaveshwar Engineering College (BEC), Bagalkot** (Department of AI & ML — Saniya M K, Keertana Kattimani, Shalini Y.).

ToolWearAI processes multi-sensor CNC milling signals from the **PHM2010** run-to-failure dataset (3-axis cutting force, 3-axis vibration, acoustic emission RMS at `50 kHz`), extracts 133 physics-grounded time/frequency features per window, evaluates course-list ML models under strict **Leave-One-Cutter-Out (LOCO)** cross-validation, drives a single-source-of-truth wear alert in Streamlit, and pairs with an **MPU6050 + analog sound sensor** ESP32 indicator rig.

> **Current Stage:** Phases 0–8 completed (Phase 9 hardening/traceability pending). See [PROGRESS.md](PROGRESS.md) and [docs/DATA.md](docs/DATA.md).

---

## Headline Verified Metrics (Real PHM2010, Cut-Level 3-Fold LOCO)

All numbers below are copied directly from [`reports/results/decision_engine.json`](reports/results/decision_engine.json), [`reports/RESULTS.md`](reports/RESULTS.md), [`reports/results/loco_regression_summary.csv`](reports/results/loco_regression_summary.csv), and [`reports/results/loco_classification_summary.csv`](reports/results/loco_classification_summary.csv).

| Metric | Winner (`raw` features) | Score (Mean ± Std) | Reference Baselines (`raw`) | Source File |
|---|---|---|---|---|
| **Wear Regression** | `KNeighborsRegressor` | **MAE = 13.72 ± 1.31 um**, RMSE = 16.02 ± 1.91 um, R² = +0.788 | `Baseline_CutNumberLinear`: 19.52 ± 4.87 um<br>`Baseline_TrainMean`: 31.83 ± 5.45 um | `reports/results/loco_regression_summary.csv` |
| **Wear Classification (Second Opinion)** | `SVC` (`RBF`, calibrated probs) | **Macro F1 = 0.865 ± 0.029**, Acc = 88.0% ± 1.9%, 113 adjacent errors, **0 two-class jumps** | `Baseline_CutNumberLinear`: F1 = 0.645 ± 0.094<br>`Baseline_TrainMean`: F1 = 0.129 ± 0.028 (415 jumps) | `reports/results/loco_classification_summary.csv` |
| **UI Status Rule (R4)** | `KNeighborsRegressor` -> `classify_wear_um` | Macro F1 = 0.8033 ± 0.0312, Acc = 81.6%, 174 adjacent, **0 two-class jumps** | Single source of truth in `config/config.yaml` (`fresh <= 95 um`, `moderate <= 120 um`) | `PROGRESS.md` / `config/config.yaml` |

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Activate environment (Python 3.11, CPU-only)
.\venv\Scripts\Activate.ps1

# 2. Verify PHM2010 raw files and feature cache
venv\Scripts\python.exe scripts\check_data.py

# 3. Run automated test suite (R1 compliance, leakage, R4 consistency, inference, manifest, dashboard, rig)
venv\Scripts\python.exe -m pytest -v

# 4. Run CLI wear prediction on a held-out sample (demo_c6 bundle)
venv\Scripts\python.exe -m toolwear.predict data\samples\c6_moderate_cut115_window.csv

# 5. Launch the 9-page Streamlit dashboard
venv\Scripts\python.exe -m streamlit run app/main.py
```

### Live ESP32 Rig & Simulator Commands

```powershell
# Terminal 1: Start Flask ingest server on port 5000 (listening on all interfaces)
venv\Scripts\python.exe firmware\ingest_server.py --host 0.0.0.0 --port 5000

# Terminal 2 (optional simulator when board is not connected):
venv\Scripts\python.exe scripts\simulate_esp32_post.py --url http://127.0.0.1:5000/ingest --count 30

# Reset concatenated live rig log if needed:
Remove-Item data\live\rig_log.csv -ErrorAction SilentlyContinue
```

See [docs/ESP32_RIG.md](docs/ESP32_RIG.md) for wiring, the 1,260 INR BOM, Arduino IDE setup (`ESP32 Dev Module`, `115200` baud), Windows Firewall rule, and mobile hotspot fallback.

---

## Repository Map

- `config/config.yaml` — Single source of truth (Rule R4) for thresholds (`95.0 um`, `120.0 um`), window size (`5000` samples = `0.1 s`), and evaluation splits.
- `src/toolwear/` — Core ML pipeline: `io_phm2010.py`, `segmentation.py`, `features.py`, `models.py`, `train.py`, `evaluate.py`, `ablation.py`, `validation.py`, `inference.py`, `predict.py`.
- `app/` — Streamlit dashboard (`app/main.py`, `app/theme.py`, `app/charts.py`, `app/data_access.py`, and 9 pages in `app/pages/`).
- `firmware/` — Arduino sketch (`firmware/esp32_rig/esp32_rig.ino`, `secrets.example.h`) and Flask HTTP receiver (`firmware/ingest_server.py`).
- `scripts/` — CLI runners (`check_data.py`, `inspect_wear.py`, `build_features.py`, `run_training.py`, `make_test_samples.py`, `simulate_esp32_post.py`).
- `docs/` — [DATA.md](docs/DATA.md), [METHODOLOGY.md](docs/METHODOLOGY.md), [ALGORITHMS.md](docs/ALGORITHMS.md), [ESP32_RIG.md](docs/ESP32_RIG.md), [VIVA_QA.md](docs/VIVA_QA.md), [DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md), and `docs/screenshots/`.

---

## Claims We Do NOT Make (Honest Project Scope)

1. **The ESP32 rig does NOT predict wear in micrometres (`um`).** It measures 3-axis MPU6050 vibration (~800–1000 Hz effective rate) and relative analog sound only; it lacks cutting forces, high-frequency AE (`50 kHz`), and current sensors, so it shows a vibration trend indicator with a user-set threshold rather than PHM2010 wear predictions.
2. **The `120 um` replacement limit is a demo threshold derived from this dataset, not an industrial ISO standard.** Pooled tertiles (`q33 = 94.76 um`, `q67 = 121.10 um`) were used to pick `fresh <= 95 um` and `moderate <= 120 um` so all 3 labelled cutters (`c1`, `c4`, `c6`) have cuts in all 3 classes.
3. **KNN cannot predict beyond the wear values seen in training.** In `demo_c6` (trained on `c1` and `c4`, whose cut-mean wear tops out near `165.17 um` and `203.08 um` / max flute `172.69 um` and `210.92 um`), predictions on held-out `c6` plateau near `175–176 um` (`c_6_315.csv` predicts `176.39 um` vs. measured `215.94 um`).
4. **With only 3 labelled cutters (`c1`, `c4`, `c6`), small metric gaps are within fold-to-fold spread.** For example, `raw` `KNeighborsRegressor` (`13.72 ± 1.31 um`) and `RandomForestRegressor` (`14.88 ± 6.43 um`) or `SVC` (`0.865 ± 0.029`) and `KNeighborsClassifier` (`0.835 ± 0.046`) overlap within standard deviation across 3 folds.
5. **Model and variant selection used the same 3 LOCO folds that are reported.** Picking `raw` + `KNeighborsRegressor` + `SVC` after inspecting the 3 LOCO folds is a mild selection optimistic bias, even though inner hyperparameters used nested `GroupKFold` strictly inside training cutters.
6. **Class boundaries (`95 um`, `120 um`) were chosen using wear distributions from all 3 labelled cutters.** No sensor values were used for boundary selection, only target wear ranges (`scripts/inspect_wear.py`).
7. **Baseline calibration (per-cutter first-30-cuts scaling), as implemented, hurt performance.** Using the first 30 fresh cuts' MAD amplified noisy low-variance channels at high wear, making `raw` win clearly (e.g., `MLPRegressor` jumped from `24.40 um` raw to `1649.79 um` calibrated).
8. **Cutters `c2`, `c3`, and `c5` have NO ground truth.** PHM2010 includes no wear files for those cutters; the app tags them `"no ground truth"` and uses them strictly for unlabelled demonstration.
9. **The `production` bundle results are NOT a held-out test.** Because `production` trains on all 3 labelled cutters (`c1 + c4 + c6`), only `demo_c6` evaluates an unseen cutter.
10. **The ESP32 firmware has not been compiled or flashed onto physical hardware in this workspace.** Hardware code review and desktop HTTP ingest simulation passed; on-board bring-up follows [docs/ESP32_RIG.md](docs/ESP32_RIG.md).

---

## Dashboard Screenshot Capture Checklist (`docs/screenshots/`)

Capture screenshots manually while running `streamlit run app/main.py` on Chrome/Edge (not invented or mocked). Recommended desktop viewport: **`1440 x 900`**, plus mobile checks at **`390 x 844`**:

| Target File Path | Dashboard Page & View State | Capture Size |
|---|---|---|
| `docs/screenshots/01_overview_desktop.png` | `Overview` (default `demo_c6`, showing LOCO KPI cards & SDG note) | `1440x900` |
| `docs/screenshots/02_analyzer_upload_desktop.png` | `Analyzer` -> `Upload CSV` with `c6_moderate_cut115_window.csv` (gauge + Signals/Spectrum tabs) | `1440x900` |
| `docs/screenshots/03_batch_analysis_desktop.png` | `Batch Analysis` with 15-cut `c6` trajectory + rough remaining-life estimate | `1440x900` |
| `docs/screenshots/04_simulation_desktop.png` | `Tool Life Simulation` progression curve on `c6` | `1440x900` |
| `docs/screenshots/05_pipeline_explorer_desktop.png` | `Pipeline Explorer` showing steady-cut segmentation and top features | `1440x900` |
| `docs/screenshots/06_model_performance_desktop.png` | `Model Performance` showing 60 um capped regression MAE chart & ablation | `1440x900` |
| `docs/screenshots/07_test_lab_desktop.png` | `Test Lab` showing manifest accept + clear invalid-file rejection | `1440x900` |
| `docs/screenshots/08_live_rig_desktop.png` | `Live Rig` (`Live Ingest Server Feed` with threshold & sound subplot) | `1440x900` |
| `docs/screenshots/09_about_desktop.png` | `About` (Architecture, SDG 9/12, team credits) | `1440x900` |
| `docs/screenshots/10_mobile_sidebar_menu.png` | Mobile view showing dark `MENU` toggle button (`<= 768px`) | `390x844` |

---

## SDG Alignment & Academic Rules

- **SDG 9 (Industry, Innovation & Infrastructure):** Condition monitoring reduces unexpected CNC tool breakage and machine downtime.
- **SDG 12 (Responsible Consumption & Production):** Replacing inserts based on measured sensor condition rather than fixed short timers reduces premature carbide insert scrap and damaged workpieces.
- **Course-List Rule (R1):** Enforced automatically by `tests/test_compliance.py` — scikit-learn classical ML + `MLPRegressor`/`MLPClassifier` only.
