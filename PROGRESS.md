# ToolWearAI Progress Log

## Phase 0 — Plan and Scaffold (Completed & Verified)
- **Done:**
  - Inspected `data/raw/` and documented the nested cut folder layout (`c<id>/c<id>/c_<id>_*.csv` + `c<id>/<id>_wear.csv`) vs. Section 3 in `docs/DATA.md`.
  - Created repository scaffold matching Section 7 (`config/`, `data/`, `src/toolwear/`, `scripts/`, `app/pages/`, `firmware/esp32_rig/`, `tests/`, `docs/`, `reports/`, `models/`; test samples superseded by `data/samples/` in Phase 5).
  - Created `.gitignore`, pinned runtime `requirements.txt`, pinned dev `requirements-dev.txt`, `config/config.yaml`, `scripts/check_data.py`, and `tests/` skeleton.
  - Hardened `tests/test_compliance.py` (AST import check + word-boundary matching so `ColumnTransformer`/`FunctionTransformer` pass; proved it catches a temporary forbidden import and deleted the temp file).
  - Created `venv/` (Python 3.11.9) and installed all pinned packages cleanly.
- **Verified:**
  - `venv\Scripts\python.exe scripts\check_data.py` -> exit code 0, all 6 cutters verified (`layout=nested`, 315 cuts each, 7 columns).
  - `venv\Scripts\python.exe -m pytest -v` -> 6 passed.

## Phase 1 — Data Layer (Completed & Verified)
- **Done:**
  - Centralized nested + flat PHM2010 discovery in `src/toolwear/io_phm2010.py` and refactored `scripts/check_data.py` to import it (single copy of discovery logic).
  - Implemented `src/toolwear/config.py` (Rule R4 single source of truth for thresholds, class boundaries, replacement limit, and status), `src/toolwear/io_phm2010.py` (tolerant streaming loader for headerless/headered cut CSVs and aliased wear CSVs; mean & max flute support), `src/toolwear/segmentation.py` (rolling force RMS steady-cut detection with central-60% fallback and 8 non-overlapping `0.1 s = 5000`-sample windows), `src/toolwear/labels.py`, `src/toolwear/synthetic.py` (clearly tagged `data_source="synthetic"` fallback), and `scripts/inspect_wear.py`.
  - Ran `scripts/inspect_wear.py` on real PHM2010 wear data (`c1`, `c4`, `c6`), selected data-driven thresholds (`fresh <= 95.0 um`, `moderate <= 120.0 um`, `worn > 120.0 um`, `replacement_limit_um = 120.0`) so all 3 classes appear in every cutter (`c1`: 126/85/104, `c4`: 143/99/73, `c6`: 53/116/146; pooled: 322/300/323), recorded them with reasoning in `config/config.yaml`, and saved `reports/figures/wear_curves.png` and `reports/figures/steady_cut_detection.png`.
  - Added Phase 1 tests in `tests/test_phase1_data.py` and `pyproject.toml`.
- **Verified:**
  - `venv\Scripts\python.exe scripts\inspect_wear.py` -> exit code 0; figures saved and `config/config.yaml` updated.
  - Phase 1 fix applied: skipped `10%` steady-segment margin at both ends (`steady_margin_fraction: 0.10`), added window quality filters (`min_window_force_rms_fraction: 0.80`, `max_window_spike_factor: 5.0`), and regenerated `reports/figures/steady_cut_detection.png` (`c_1_001`, `c_4_150`, `c_6_315` verified with zero orange windows touching entry/exit ramps).
  - Full-cutter streaming benchmark on `c1` (315 cuts, 2,520 windows, 0 fallbacks): `54.59s`, peak OS working set `119.49 MB` (well below 2 GB limit).
  - `venv\Scripts\python.exe -m pytest -v` -> all 12 tests passed.

## Phase 2 — Features & QA (Completed & Verified)
- **Done:**
  - Implemented `src/toolwear/features.py`: 19 documented features per channel (9 time-domain + 8 log10 AC FFT band energies + spectral centroid + dominant frequency) across 7 channels = `133` raw features per window (NumPy/SciPy only, NO per-cutter normalisation).
  - Parallelized per-cut extraction with `joblib` (`loky` backend) with deterministic `(cutter, cut_id, window_idx)` sorting.
  - Cached raw feature matrices to disk keyed by `get_feature_config_hash(cfg)` (`55ecce9c0a5c`), separating labelled cutters (`c1, c4, c6` -> `(7554, 146)`) and unlabelled demo cutters (`c2, c3, c5` -> `(7526, 138)`, tagged `labelled=False`, `data_source="phm2010_unlabelled"`).
  - Implemented `scripts/build_features.py` generating `reports/results/feature_qa.json`, `reports/results/feature_qa.md`, per-cutter window drop logs (`c1`: 4, `c4`: 2, `c6`: 0, `c2`: 3, `c3`: 16, `c5`: 15 dropped), first-30-cuts baseline comparison across `c1`/`c4`/`c6`, and 3 feature-vs-wear plots (`features_vs_wear_1_force.png`, `features_vs_wear_2_vibration.png`, `features_vs_wear_3_ae_fft.png`).
  - Added Phase 2 unit tests in `tests/test_phase2_features.py` (133 feature names/units, sine RMS = A/sqrt(2), Gaussian kurtosis ~ 3, pure-tone FFT band, zero NaN/constant, unnormalised raw preservation, cache hit & hash invalidation, parallel determinism).
- **Verified:**
  - `venv\Scripts\python.exe scripts\build_features.py` -> exit code 0, `NaN=0/0`, `Inf=0/0`, `Constant=0/0`.
  - `venv\Scripts\python.exe -m pytest -v` -> all 17 tests passed.

## Phase 3 — Models & Evaluation (Completed & Verified)
- **Done:**
  - Recreated `.agents/rules/toolwear.md` verbatim from Sections 1–2 of `docs/ll.pdf` (`git log --all -- .agents` had no commits) and exempted it in `tests/test_compliance.py`.
  - Implemented `src/toolwear/models.py` (6 regression + 6 classification course-list `Pipeline`s with `StandardScaler` and compact `GroupKFold` grids), `src/toolwear/evaluate.py` (window & cut-level metrics, plain-NumPy `Baseline_TrainMean` and `Baseline_CutNumberLinear`, adjacent vs. 2-class jump confusion breakdown, 5 Matplotlib figures), `src/toolwear/ablation.py` (5-group sensor ablation, RF impurity + held-out `c6` permutation importance), `src/toolwear/train.py` (strict 133-feature isolation, `raw` vs. first-30-cuts `baseline_calibrated` variants, `GroupKFold` inner CV, `models/demo_c6/` + `models/production/`, `reports/RESULTS.md`), and `scripts/run_training.py`.
  - Added Phase 3 tests in `tests/test_phase3_models.py` (strict 133-feature leakage test, disjoint LOCO cutters, isolated per-cutter baseline calibration, adjacent vs. 2-class jumps, NumPy baselines, synthetic end-to-end smoke test).
- **Verified:**
  - `venv\Scripts\python.exe -m pytest -v` -> `22 passed in 255.71s`.
  - `venv\Scripts\python.exe scripts\run_training.py` on real PHM2010 (`runtime = 871.19s` / `14m37s` wall time, `< 15 min`):
    - Winning variant: `raw` (outperformed `baseline_calibrated` across both tasks; small first-30-cuts MAD denominators destabilized linear/MLP models).
    - Best Regressor (`KNeighborsRegressor`, `raw`): cut-level LOCO `MAE = 13.72 +/- 1.31 um`, `RMSE = 16.02 um`, `R^2 = +0.788` (beats `Baseline_CutNumberLinear` `19.52 um` by `5.80 um` and `Baseline_TrainMean` `31.83 um` by `18.11 um`).
    - Best Classifier (`SVC`, `raw`): cut-level LOCO `Macro F1 = 0.865 +/- 0.029`, `Accuracy = 88.0%`, `113` adjacent errors (`12.0%`), **`0` two-class jumps (`0.0%`)** (beats `Baseline_CutNumberLinear` `Macro F1 = 0.645` by `+0.220`).
    - Sensor ablation (`all_channels` F1 `0.865` vs `force_plus_vibration` `0.741`, `force_only` `0.691`, `vibration_only` `0.602`, `ae_only` `0.476`).
    - Saved `reports/RESULTS.md`, `reports/results/*.csv|json`, `reports/figures/*.png`, `models/demo_c6/`, and `models/production/`.
- **Open / Next:**
  - Phase 4 (Inference Layer) — awaiting user approval to start (K-Means bonus skipped for now per user instruction).

## Phase 4 — Inference Layer (Completed & Verified)
- **Done:**
  - Verified Rule R4 status-derivation design before coding: compared `KNeighborsRegressor -> classify_wear_um` (`Macro F1 = 0.8033 +/- 0.0312`, `Acc = 81.6%`, `174` adjacent errors, `0` two-class jumps) against `SVC` (`Macro F1 = 0.8648 +/- 0.0289`, `Acc = 88.0%`, `113` adjacent errors, `0` two-class jumps) on `raw` LOCO. Adopted the default design: predicted wear value drives `wear_class` & `alert_status` via `classify_wear_um` (Rule R4 holds by construction), while `SVC` is reported separately as a second opinion with agreement flag.
  - Implemented `src/toolwear/validation.py` (strictly rejecting wrong column names, wrong channel counts, too-short recordings, NaN/Inf/missing cells, wrong sampling rates, and bad units without silent coercion).
  - Implemented `src/toolwear/inference.py` (single unified `validate -> window -> features -> models -> decision` path, RF tree-spread uncertainty, all-model cross-check & agreement count, per-stage timings, KNN upper-ceiling warning `>= 85%` of `train_max_wear_um`, `"no ground truth"` tagging for `c2`/`c3`/`c5`, and batch CSV support) and `src/toolwear/predict.py` (`python -m toolwear.predict`).
  - Added Phase 4 unit tests in `tests/test_phase4_inference.py`.
- **Verified:**
  - `venv\Scripts\python.exe -m pytest -v` -> all 25 tests passed.
  - `venv\Scripts\python.exe -m toolwear.predict` verified on `c_6_001.csv` (`37.04 um`, `FRESH/HEALTHY`), `c_6_315.csv` (`176.39 um`, `WORN/REPLACE` with KNN ceiling warning), `c_2_150.csv` (`98.37 um`, `MODERATE/MONITOR`, `"no ground truth"`), `--bundle production` (prints training-cutter warning), and invalid sampling rate (`exit code 1`, `[REJECTED]`).
- **Open / Next:**
  - Phase 5 (Test Pack) — awaiting user approval to start.

## Phase 5 — Test Pack (Completed & Verified)
- **Done:**
  - Phase 4 fix: added `second_opinion_top_prob` and `second_opinion_low_confidence` (`< 0.60`) in `src/toolwear/inference.py` and `src/toolwear/predict.py`, plus unit tests in `tests/test_phase4_inference.py`.
  - Hardened `src/toolwear/validation.py` to distinguish below-minimum vs. `< 1 window` lengths, reject non-CSV files (`.bin` / null bytes), and report clear `EmptyDataError` messages on header-only CSVs.
  - Built `scripts/make_test_samples.py` generating 21 files in `data/samples/` (`19.72 MB`, `< 50 MB` limit so not git-ignored): 4 held-out `c6` single windows (fresh, moderate, worn, EOL), `c6` multi-window cut, 15-cut `c6` tool-life batch, unlabelled `c2`/`c3`/`c5` cuts, `ESP32_SIMULATED_rig_log.csv` (valid for Live Rig; rejected by 7-ch ML), 11 invalid input files (12 rejected entries total in `data/samples/manifest.json`), and `data/samples/manifest.json`.
  - Added `tests/test_phase5_samples.py` verifying every manifest entry through real Python inference and CLI subprocesses (R4 class/status agreement, `"no ground truth"` tagging on `c2/c3/c5`, expected rejection messages, non-zero exit codes, and zero tracebacks).
- **Verified:**
  - `venv\Scripts\python.exe scripts\make_test_samples.py` -> 21 files (`19.72 MB`, `data_source = "phm2010"`).
  - `venv\Scripts\python.exe -m pytest -v` -> all 28 tests passed.
- **Open / Next:**
  - Phase 6 (Dashboard) — awaiting user approval to start.

## Hardware Scope Update (MPU6050 + Sound Sensor)
- Replaced ACS712 current sensor with a **sound sensor** alongside the **MPU6050** vibration sensor across the plan, `scripts/make_test_samples.py`, and `data/samples/ESP32_SIMULATED_rig_log.csv` (`sound_rms`).
- The ESP32 rig cannot feed the 7-channel PHM2010 wear models (different channel count and sampling rate); Live Rig shows a live vibration trend with a simple threshold clearly labelled as an indicator and NOT a wear prediction in um.

## Phase 6 — Streamlit Dashboard (Build Only — Completed & Verified via pytest)
- **Done:**
  - Configured `.streamlit/config.toml` (`showSidebarNavigation = false`) and built dark industrial control-room theme in `app/theme.py` (inline SVGs, zero emojis, flattened HTML, animated grid/gear/hero/status/stepper, `@st.cache_resource`).
  - Built `app/charts.py` (Plotly dark charts with `config={'displayModeBar': False}` and `120 um` dataset-derived demo threshold), `app/data_access.py` (shared CLI validation & inference calls, dynamic report loading from `reports/`), `app/main.py` (renamed from `app/app.py` to prevent `app` package shadowing; places repo root and `src/` at `sys.path[0]`, `st.session_state` navigation, `demo_c6` default with held-out badge + `production` warning), and all 9 pages in `app/pages/` (`overview.py`, `analyzer.py`, `batch_analysis.py`, `simulation.py`, `pipeline_explorer.py`, `model_performance.py`, `test_lab.py`, `live_rig.py`, `about.py`).
  - Fixed Phase 6 UI issues: removed `header[data-testid="stHeader"]` and `[data-testid="stToolbar"]` from `display: none` in `app/theme.py` and styled `[data-testid="stExpandSidebarButton"]` / `[data-testid="stSidebarCollapseButton"]` + mobile (`<= 768px`) `MENU` badge so the sidebar reopens cleanly on desktop and mobile; updated `run_unified_uploaded_bytes` to preserve original upload filenames in validation errors and return `(res, validated_signal)` so uploaded files plot real waveforms & spectra in Analyzer; fixed `"1 window"` singular/plural wording; updated `app/pages/batch_analysis.py` with `"Rough linear estimate, not a guarantee"` and training-range cap note.
  - Phase 6 polish: capped Model Performance regression Cut MAE y-axis at `60 um` in `app/charts.py` / `app/pages/model_performance.py` and annotated clipped `baseline_calibrated` bars (`LinearRegression` `180.2 um`, `MLPRegressor` `1649.8 um`) with their actual values so raw `KNeighborsRegressor` (`13.72 um`) vs. `Baseline_CutNumberLinear` (`19.52 um`) is clearly readable while `reg_sum` retains exact values; synced Live Rig slider formatting (`step=0.001`, `format="%.3f"`) in `app/pages/live_rig.py` with the indicator card (`Threshold = ... g`) and moved the `make_esp32_trend_chart` threshold annotation to top-left with `yshift=10` and bottom horizontal legend so it does not overlap the legend or data/threshold lines.
  - Added `tests/test_phase6_dashboard.py` importing all dashboard modules, guarding `THEME_STYLE_BLOCK` against hiding sidebar controls, running all 9 pages via Streamlit `AppTest`, launching real `python -m streamlit run app/main.py` as a subprocess and verifying `/_stcore/health` + HTTP GET `/`, verifying uploaded filename/signal/singular wording, verifying regression y-cap + Live Rig threshold sync, and executing dashboard helpers across all `data/samples/manifest.json` entries.
- **Verified:**
  - `venv\Scripts\python.exe -m pytest -v` -> all 36 tests passed after Phase 6 polish edits.
  - Standalone `streamlit run app/main.py --server.headless true` launch -> `/_stcore/health` returned HTTP 200 `ok`, main page returned HTTP 200, then stopped cleanly.
  - Real-browser sidebar verification attempted on `http://127.0.0.1:8505`, blocked because Chrome remote debugging (`DevToolsActivePort`) was unavailable on the system.
- **Open / Next:**
  - Real-browser sidebar verification once Chrome remote debugging is enabled, or Phase 7 (ESP32 rig) upon user approval.

## Phase 7 — ESP32 Live Rig & Flask Ingest Server (Desktop Simulation & Tests Verified; Hardware Not Compiled/Flashed Here)
- **Done:**
  - Updated `.gitignore` to exclude `data/live/` alongside `firmware/esp32_rig/secrets.h`, and aligned `scripts/make_test_samples.py` (`ESP32_SIMULATED_rig_log.csv` + `manifest.json` rejection expectation `"Wrong column names or order"`) to the exact 7-column schema `timestamp_ms,vib_rms_x,vib_rms_y,vib_rms_z,vib_dom_hz,sound_rms,vib_mag_rms`.
  - Created `firmware/esp32_rig/secrets.example.h` (`WIFI_SSID`, `WIFI_PASSWORD`, `INGEST_URL`) and `firmware/esp32_rig/esp32_rig.ino` (pins `SDA_PIN=21`, `SCL_PIN=22`, `SOUND_ADC_PIN=34` ADC1; raw `Wire` MPU6050 register access with `WHO_AM_I` check, +-2g range, 184 Hz DLPF, measured sample rate printout, 256-sample burst window with mean subtraction, RMS + 256-pt radix-2 FFT dominant frequency limited by Nyquist, relative AC `sound_rms`, `FEATURE`/`RAW` Serial modes at `115200` baud, Wi-Fi JSON POST, zero motor-control code and zero current sensor).
  - Created `firmware/ingest_server.py` (Flask `/ingest`, `/latest`, `/health` endpoints validating every field/type/finiteness/range and appending validated rows to `data/live/rig_log.csv`), updated `app/pages/live_rig.py` to distinguish offline server vs. running empty server + `Refresh Feed`, and created `scripts/simulate_esp32_post.py` to simulate ESP32 burst POSTs.
  - Created `docs/ESP32_RIG.md` with pinout table, ASCII wiring diagram, supervisor-confirmed MOSFET/driver + flyback diode motor safety note, 1,260 INR BOM table, Arduino IDE setup (`ESP32 Dev Module`, `115200` baud), 5-step bring-up checklist, and honest Rule R8 scope/uncompiled hardware disclaimer.
  - Added `tests/test_phase7_rig.py` verifying valid POSTs, `/health`, `/latest`, every missing/out-of-range/non-finite/bad-type field rejection, exact 7-column schema parity across `ingest_server.py` / `ESP32_SIMULATED_rig_log.csv` / `esp32_rig.ino`, firmware/doc checks, and `Live Rig` reading from a live ingest server + warning cleanly when offline.
  - Phase 7 fixes: added `split_rig_sessions` in `app/pages/live_rig.py` (treats backwards `timestamp_ms` as a new session, defaults to plotting only the latest session with a `Session` selector to inspect earlier runs, and adds a `Clear log` button resetting `data/live/rig_log.csv`); added `test_live_rig_splits_concatenated_sessions_and_clears_log` in `tests/test_phase7_rig.py`; updated `docs/ESP32_RIG.md` with exact `0.0.0.0:5000` server/simulator/dashboard/reset commands, Windows Firewall rule, phone-hotspot fallback, port `5000` alignment check, and `sound_rms` `0..1` normalization verification.
- **Verified:**
  - Live demo with `firmware/ingest_server.py`, `scripts/simulate_esp32_post.py` (25 windows HTTP 201), and `Live Rig` `AppTest` reading `Live Ingest Server Feed` (`Indicator State = ELEVATED VIBRATION INDICATOR`, `Threshold = 0.194 g`).
  - `venv\Scripts\python.exe -m pytest tests/test_phase7_rig.py -v` -> 27 passed in 12.29s (including `test_live_rig_splits_concatenated_sessions_and_clears_log`).
  - **Hardware limitation stated plainly:** `firmware/esp32_rig/esp32_rig.ino` has **NOT** been compiled in Arduino IDE or flashed onto physical ESP32 hardware in this environment.
- **Open / Next:**
  - Physical ESP32 bring-up using `docs/ESP32_RIG.md` when hardware is wired.

## Phase 8 — Documentation & Viva Pack (Completed & Verified)
- **Done:**
  - Wrote full project `README.md` with verified PHM2010 LOCO metrics, PowerShell quick-start/ESP32 commands, repository map, "Claims We Do NOT Make" honesty checklist, `docs/screenshots/` capture checklist (`1440x900` & `390x844`), and SDG 9/12 summary.
  - Wrote `docs/METHODOLOGY.md` (streaming pre-processing, 10% steady-cut margin, 133 features, LOCO + nested `GroupKFold`, raw vs. baseline-calibrated findings, ablation, R4 status derivation) and `docs/ALGORITHMS.md` (plain-language explanations, hyperparameters, verified metrics, and failure modes for every course-list algorithm + NumPy baselines).
  - Wrote `docs/VIVA_QA.md` (42 honest Q&As plus explicit "Claims We Do NOT Make" checklist) and `docs/DEMO_SCRIPT.md` (5-minute 3-presenter script + Plan B fallbacks for Wi-Fi, hardware, and browser).
  - Created `docs/screenshots/.gitkeep` and cleaned stale `Phase 0 (Current)` / `test_samples/` plan references in `implementation_plan.md` and `PROGRESS.md`.
- **Verified:**
  - Ran `venv\Scripts\python.exe -m pytest -v` (checking Rule R1 compliance across all `.md`/`.py`/`.ino` files alongside Phases 0–7 checks) -> all 63 tests passed.
- **Open / Next:**
  - Phase 9 (Hardening & Traceability: `scripts/run_all.ps1`, `run_all.sh`, fresh-clone test, P1–P12 traceability matrix) upon user approval.

## Phase 9 — Hardening & Traceability (Completed & Verified)
- **Done:**
  - Created one-command setup/run scripts `scripts/run_all.ps1` (Windows PowerShell, 0 parser errors) and `scripts/run_all.sh` (Mac/Linux bash) with `-SkipTests` / `--skip-tests` and `-SkipTrain` / `--skip-train` flags, registering `src/` via `toolwear_src.pth` inside `venv` and falling back cleanly to `--synthetic` when `data/raw/` is absent.
  - Audited the entire repository for hardcoded absolute paths (`C:\Users`, `C:/Users`, `/Users/`, `/home/`): fixed the two occurrences found in `docs/DEMO_SCRIPT.md` and `scripts/make_test_samples.py` (`data/samples/manifest.json` `"samples_dir": "data/samples"`). Confirmed Python modules use relative config paths resolved via `pathlib.Path`.
  - Pinned `playwright==1.66.0` in `requirements-dev.txt` and added `tests/test_playwright_ui.py`: launches real `streamlit run app/main.py` headless, checks zero `stException` / Python tracebacks / console errors / JS `pageerror` across all 9 dashboard pages at `1440x900` desktop (plus desktop sidebar collapse `<<` and reopen) and `390x844` mobile (`MENU` toggle + all 9 pages), and captures all 10 PNG screenshots into `docs/screenshots/`.
  - Real-browser Playwright verification caught and fixed two real UI bugs: (1) `app/main.py` `st.radio` changed to `key="active_page"` (dropping dynamic `index=` so 2nd+ clicks switch pages cleanly in real browsers), and (2) `app/theme.py` CSS updated to match `button[data-testid="stExpandSidebarButton"]` directly (so dark theme border and mobile `MENU` badge style the `<button>` element in Streamlit 1.55.0).
  - Hardened `tests/test_phase5_samples.py` CLI subprocess calls to include `src/` on `PYTHONPATH` so fresh-clone raw venvs pass `python -m toolwear.predict` without manual `.pth` setup.
  - Built the P1–P12 synopsis and R1–R10 traceability matrix in `docs/TRACEABILITY.md`.
- **Verified:**
  - **Fresh-clone test:** `git clone` into `%TEMP%\toolwear_fresh_clone`, copied updated Phase 9 files + git-ignored `models/`, `reports/`, `data/processed/`, built a brand-new `venv` installing `requirements.txt` + `requirements-dev.txt`, and ran full `.\venv\Scripts\python.exe -m pytest -v` -> **`64 passed in 502.21s (0:08:22)`** (exit code `0`), then deleted `%TEMP%\toolwear_fresh_clone`.
  - **Playwright UI smoke test & screenshots:** `tests/test_playwright_ui.py` passed (`1 passed in 40.62s`), saving `01_overview_desktop.png` through `10_mobile_sidebar_menu.png` in `docs/screenshots/`; screenshots `01`, `02`, `06`, `08`, and `10` visually inspected cleanly.
  - **`arduino-cli` check:** Confirmed `arduino-cli` is **NOT** installed on this system (`Get-Command` and `%LOCALAPPDATA%` / `Program Files` searches returned nothing), so `firmware/esp32_rig/esp32_rig.ino` was not compile-checked or flashed here.
  - **`tests/test_compliance.py`:** Ran after final `PROGRESS.md` edit -> 3 passed.
- **Open / Next:**
  - Compile & flash `firmware/esp32_rig/esp32_rig.ino` in Arduino IDE (`ESP32 Dev Module`, `115200` baud) on physical hardware using `docs/ESP32_RIG.md`.
