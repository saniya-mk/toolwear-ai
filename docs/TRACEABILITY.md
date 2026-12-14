# ToolWearAI — Synopsis Requirements Traceability Matrix (P1–P12 & R1–R10)

Maps every project promise from `.agents/rules/toolwear.md` (**P1–P12**) and standing engineering rule (**R1–R10**) to its source files, automated tests, and verified evidence.

---

## 1. Functional Promises (P1–P12)

| ID | Synopsis Promise | Implementation Files | Automated Tests | Observed Evidence |
|---|---|---|---|---|
| **P1** | Real PHM2010 CNC milling data (force, vibration, AE, measured flank wear) | `docs/DATA.md`, `scripts/check_data.py`, `src/toolwear/io_phm2010.py`, `src/toolwear/labels.py` | `tests/test_check_data.py`, `tests/test_phase1_data.py` | `check_data.py` verified 6 cutters × 315 cuts (`c1`, `c4`, `c6` labelled; `c2`, `c3`, `c5` unlabelled); streaming `c1` benchmark `54.59 s`, `119.49 MB` RAM. |
| **P2** | Pre-processing: input validation and windowing of signals | `src/toolwear/validation.py`, `src/toolwear/segmentation.py`, `scripts/inspect_wear.py` | `tests/test_phase1_data.py`, `tests/test_phase4_inference.py`, `tests/test_phase5_samples.py` | Rolling-RMS steady detection + 10% margins + spike/RMS drop filters; `0` ramp overlaps in `reports/figures/steady_cut_detection.png`; 12 invalid input rejections pass. |
| **P3** | Time-domain and FFT frequency-domain features | `src/toolwear/features.py`, `scripts/build_features.py` | `tests/test_phase2_features.py` | `133` raw features/window (`19 × 7`), cached in `features_labelled_55ecce9c0a5c.parquet` `(7554, 146)` & `features_unlabelled_55ecce9c0a5c.parquet` `(7526, 138)`, `0` NaN/Inf/constant (`reports/results/feature_qa.json`). |
| **P4** | Course-list models predicting wear class & wear value (`um`) | `src/toolwear/models.py`, `src/toolwear/train.py`, `docs/ALGORITHMS.md` | `tests/test_compliance.py`, `tests/test_phase3_models.py` | All 6 regressors + 6 classifiers + 2 NumPy baselines trained and exported to `models/demo_c6/` and `models/production/`. |
| **P5** | Evaluation (Accuracy, Precision, Recall, F1, RMSE, MAE) on held-out cutter | `src/toolwear/evaluate.py`, `scripts/run_training.py` | `tests/test_phase3_models.py` | Cut-level 3-fold LOCO: `KNeighborsRegressor` (`raw`) **MAE `13.72 ± 1.31 um`**, R² `+0.788`; `SVC` (`raw`) **Macro F1 `0.865 ± 0.029`**, Acc `88.0%`, `0` 2-class jumps (`reports/RESULTS.md`, `decision_engine.json`). |
| **P6** | Algorithm comparison, sensor ablation & feature importance | `src/toolwear/ablation.py`, `app/pages/model_performance.py`, `app/charts.py` | `tests/test_phase3_models.py`, `tests/test_phase6_dashboard.py` | 5-group ablation (`reports/results/ablation.csv`), RF & held-out permutation importance (`feature_importance.csv`), parity/confusion/ablation plots in `reports/figures/`. |
| **P7** | Replacement alert driven by predicted wear | `config/config.yaml`, `src/toolwear/config.py`, `src/toolwear/inference.py`, `src/toolwear/predict.py` | `tests/test_phase1_data.py`, `tests/test_phase4_inference.py` | `classify_wear_um` derives both class (`fresh <= 95`, `moderate <= 120`, `worn > 120`) and alert (`healthy`, `monitor`, `replace`) from one predicted wear value; CLI & UI agree 100%. |
| **P8** | Streamlit dashboard showing wear state, alert & analysis | `app/main.py`, `app/theme.py`, `app/charts.py`, `app/data_access.py`, `app/pages/*.py` | `tests/test_phase6_dashboard.py`, `tests/test_playwright_ui.py` | All 9 pages verified via `AppTest`, `/_stcore/health == ok`, and Playwright `1440x900` + `390x844` zero-exception smoke test with saved screenshots in `docs/screenshots/`. |
| **P9** | ESP32 live acquisition rig (final scope: **MPU6050 + sound sensor, NO current sensor**) | `firmware/esp32_rig/esp32_rig.ino`, `secrets.example.h`, `firmware/ingest_server.py`, `scripts/simulate_esp32_post.py`, `app/pages/live_rig.py`, `docs/ESP32_RIG.md` | `tests/test_phase7_rig.py` | Flask `/ingest`, `/latest`, `/health`, multi-session splitting, `Clear log`, and Live Rig UI feed verified via desktop simulation; hardware compile/flash not available in this environment (`arduino-cli` absent). |
| **P10** | Ready-made test files & clear rejection of invalid inputs | `scripts/make_test_samples.py`, `data/samples/manifest.json`, `app/pages/test_lab.py` | `tests/test_phase5_samples.py`, `tests/test_phase6_dashboard.py` | `21` files (`19.72 MB`) covering valid `c6`, unlabelled `c2/c3/c5` (`no ground truth`), simulated ESP32 log, and invalid inputs tested cleanly with zero tracebacks. |
| **P11** | Link to UN SDG 9 & SDG 12 | `README.md`, `docs/VIVA_QA.md`, `app/pages/overview.py`, `app/pages/about.py` | `tests/test_phase6_dashboard.py` | Documented and rendered inside UI pages. |
| **P12** | Viva & handover documentation | `README.md`, `docs/DATA.md`, `docs/METHODOLOGY.md`, `docs/ALGORITHMS.md`, `docs/ESP32_RIG.md`, `docs/VIVA_QA.md`, `docs/DEMO_SCRIPT.md`, `docs/TRACEABILITY.md`, `PROGRESS.md` | `tests/test_compliance.py`, `tests/test_phase7_rig.py` | 42 honest Q&As, 5-min run + Plan B script, "Claims We Do NOT Make", BOM breakdown (`1,260 INR`), verified against `reports/`. |

---

## 2. Standing Engineering Rules (R1–R10)

| Rule | Guarantee | Enforcement / Evidence |
|---|---|---|
| **R1** | Course-list algorithms only | `tests/test_compliance.py` (AST imports + word-boundary scan across `.py`, `.md`, `.ino`, `.ps1`, `.sh`, `.yaml`) |
| **R2** | Honest data source tagging | `data_source` tracked across `feature_qa.json`, `decision_engine.json`, UI badges, and synthetic fallback (`src/toolwear/synthetic.py`) |
| **R3** | Zero data leakage (cutter-wise LOCO) | `tests/test_phase3_models.py` verifies 133-feature isolation, disjoint LOCO cutters, and nested `GroupKFold` |
| **R4** | One source of truth for status/class | `config/config.yaml` + `src/toolwear/config.py::classify_wear_um`; tested in `test_phase1_data.py`, `test_phase4_inference.py`, `test_phase5_samples.py` |
| **R5** | Student laptop ready (Win 11, CPU, `pathlib`) | Pinned `requirements.txt` & `requirements-dev.txt`; one-command `scripts/run_all.ps1` & `scripts/run_all.sh`; relative paths verified |
| **R6** | Streaming big-data + feature caching | Cut-by-cut streaming in `src/toolwear/io_phm2010.py`; Parquet cache keyed by `55ecce9c0a5c` |
| **R7** | Explainable code & plain docs | Docstrings on modules/functions, plain-English feature table, `docs/ALGORITHMS.md`, `docs/VIVA_QA.md` |
| **R8** | Honest hardware claims | Live Rig banner + `docs/ESP32_RIG.md` state MPU6050 + sound sensor only (NO current sensor, NOT wear in `um`) |
| **R9** | Transparent scope changes | `PROGRESS.md` logs nested layout adaptation, MPU6050+sound update, `app/main.py` rename, `data/samples/` move |
| **R10** | Evidence over claims | Full `pytest` logs, LOCO `reports/RESULTS.md`, CLI outputs, Playwright UI screenshots, and uncompiled-hardware disclosures |
