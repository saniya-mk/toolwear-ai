# ToolWearAI — Viva Question & Answer Bank (42 Questions)

Plain-language answers designed for third-year BEC AI & ML students presenting to faculty and the HOD. Every quantitative figure is taken directly from [`reports/RESULTS.md`](../reports/RESULTS.md), [`reports/results/decision_engine.json`](../reports/results/decision_engine.json), [`reports/results/feature_qa.json`](../reports/results/feature_qa.json), [`reports/results/loco_regression_summary.csv`](../reports/results/loco_regression_summary.csv), and [`reports/results/loco_classification_summary.csv`](../reports/results/loco_classification_summary.csv).

---

## Claims We Do NOT Make (Summary Checklist)

1. The ESP32 rig **does not** predict flank wear in micrometres (`um`); it is a vibration + relative sound threshold indicator only (**Rule R8**).
2. The `120 um` replacement limit is a **demo threshold** derived from PHM2010 wear tertiles (`config/config.yaml`), not a universal shop-floor ISO tool-life standard.
3. `KNeighborsRegressor` **cannot extrapolate** beyond training wear (on held-out `c6`, predictions plateau near `175–176 um`, e.g., `176.39 um` on `c_6_315.csv` vs. `215.94 um` true mean).
4. With only **3 labelled cutters** (`c1`, `c4`, `c6`), small score gaps between top models fall inside fold-to-fold standard deviation.
5. Choosing the winning variant (`raw`) and decision engines (`KNeighborsRegressor`, `SVC`) across the 3 LOCO folds introduces a mild selection-on-test-folds optimism.
6. The `95 um` and `120 um` class boundaries were picked using wear-target quantiles across all three labelled cutters (`c1`, `c4`, `c6`).
7. First-30-cuts baseline calibration (`baseline_calibrated`), as implemented, **hurt** accuracy compared to `raw` features.
8. Cutters `c2`, `c3`, and `c5` have **no ground-truth wear labels** and are tagged `"no ground truth"`.
9. The `production` bundle trains on all 3 labelled cutters (`c1 + c4 + c6`), so its predictions are **not** a held-out test.

---

## Section A: Course Rules, Problem & Dataset (Q1–Q10)

**Q1. Why didn't you use deep learning (like external neural frameworks or sequence architectures)?**  
**A:** Our HOD's Rule R1 restricts the mini project strictly to the algorithms taught in our coursework: Linear Regression, Logistic Regression, Decision Trees, KNN, SVM (`SVC`/`SVR`), Random Forest (Ensemble Learning), and scikit-learn's `MLPRegressor`/`MLPClassifier` (our ANN). We even wrote an automated pytest (`tests/test_compliance.py`) that fails if any non-syllabus framework or architecture appears anywhere in the codebase.

**Q2. What is ToolWearAI solving in one sentence?**  
**A:** It takes 7-channel CNC milling sensor signals sampled at `50 kHz`, extracts `133` statistical and spectral features per `0.1 s` steady-cut window, predicts flank wear in micrometres (`um`), and triggers a single consistent replacement status (`healthy`, `monitor`, `replace`).

**Q3. Which real dataset did you use, and what is its structure?**  
**A:** We used the **PHM2010 CNC milling dataset** extracted in `data/raw/` (`docs/DATA.md`). There are `6` cutters (`c1`–`c6`), `315` cuts each, stored in nested folders (`c<id>/c<id>/c_<id>_001.csv`), with `127,399` to `252,492` rows per cut CSV and `7` headerless columns (`Fx, Fy, Fz, Vx, Vy, Vz, AE_rms`).

**Q4. Which cutters have labels and which do not?**  
**A:** Only `c1`, `c4`, and `c6` have ground-truth wear CSVs (`cut,flute_1,flute_2,flute_3` in `um`). Cutters `c2`, `c3`, and `c5` have **no ground truth** (`docs/DATA.md`); we cached them separately (`phm2010_unlabelled`) strictly for unlabelled inference demos where every output says `"no ground truth"`.

**Q5. How is the ground-truth target computed from the three flutes?**  
**A:** Configured by `wear_target_mode: "mean"` in `config/config.yaml`, `src/toolwear/labels.py` averages `flute_1`, `flute_2`, and `flute_3` for each cut (while also supporting `"max"`).

**Q6. How did you choose `95 um` (`fresh`) and `120 um` (`moderate`/`replace`) class boundaries?**  
**A:** `scripts/inspect_wear.py` found pooled tertiles at `q33 = 94.76 um` and `q67 = 121.10 um`. Because `c1` stops lower (`165.17 um` cut mean) than `c4` (`203.08 um`) and `c6` (`215.94 um`), rounding to **`fresh <= 95.0 um`** and **`moderate <= 120.0 um`** guarantees all three classes exist in every cutter (`c1`: 126/85/104, `c4`: 143/99/73, `c6`: 53/116/146; pooled: 322/300/323, `PROGRESS.md`).

**Q7. Is `120 um` an industrial standard limit?**  
**A:** No — in industry ISO 3685 commonly cites `300 um` (`0.3 mm`) flank wear criterion. Here `120 um` is honestly labelled everywhere as a **demo threshold derived from this PHM2010 dataset**.

**Q8. How does this project align with UN SDG 9 and SDG 12?**  
**A:** Condition-based monitoring supports **SDG 9** (resilient industrial machinery with fewer surprise tool breakages and scrap runs) and **SDG 12** (responsible consumption — replacing carbide inserts when sensor condition reaches threshold instead of wasting remaining tool life on fixed conservative schedules).

**Q9. How do you handle gigabytes of raw CSVs on a student Windows laptop?**  
**A:** Under **Rule R6**, `src/toolwear/io_phm2010.py` streams **one cut CSV at a time** rather than loading all 1,890 files into memory (`c1` full-cutter benchmark: `54.59 s`, peak OS RAM `119.49 MB`), and saves extracted features to config-hashed Parquet caches (`55ecce9c0a5c`) in `data/processed/`.

**Q10. Why is the feature cache filename keyed by `55ecce9c0a5c`?**  
**A:** `get_feature_config_hash(cfg)` hashes the channel list, sampling rate, segmentation settings, and feature parameters in `config/config.yaml`. If anyone changes window length or FFT bands, the hash changes so stale cached features are never silently reused.

---

## Section B: Signal Processing & Features (Q11–Q18)

**Q11. Why don't you just extract windows from the whole cut file starting at row 0?**  
**A:** Each PHM2010 cut CSV begins with tool air-cutting/entry ramp and ends with tool exit. Including zero-force ramp samples would corrupt RMS and kurtosis. `src/toolwear/segmentation.py` computes rolling force RMS (`2500` samples), finds the steady cutting segment (`>= 40%` of peak rolling force), and skips a **10% margin** at both ends so zero orange windows touch entry or exit ramps (`reports/figures/steady_cut_detection.png`).

**Q12. What if a signal has a dropout or abnormal spike inside the steady zone?**  
**A:** Each candidate `5,000`-sample (`0.1 s`) window must pass two quality checks (`config/config.yaml`): window force RMS `>= 80%` of that cut's steady median, and peak magnitude within `5.0x` median MAD. Across PHM2010 (`feature_qa.json`), `40` low-RMS boundary windows were dropped (`c1`: 4, `c4`: 2, `c6`: 0, `c2`: 3, `c3`: 16, `c5`: 15) and `0` spike drops occurred, leaving `7,554` labelled and `7,526` unlabelled windows with `0` NaNs and `0` constant features.

**Q13. Why subtract the mean before computing FFT features?**  
**A:** The DC component (`0 Hz` mean) is huge on cutting forces and static gravity/sensor bias. Subtracting the window mean isolates dynamic cutting/chatter vibrations across the `8` equal FFT bands (`0` to `25,000 Hz`, each `3,125 Hz` wide) and prevents DC energy from hiding the `dominant_frequency` and `spectral_centroid`.

**Q14. Why take `log10` of FFT band energies?**  
**A:** Raw power spans several orders of magnitude between fresh and worn cuts. `log10(power + eps)` compresses the dynamic range into near-linear steps that KNN, SVC, and linear models handle much more cleanly.

**Q15. How many features do you compute per window, and how did you verify the math?**  
**A:** **`133` features** (`19` per channel × `7` channels: `9` time-domain + `8` FFT bands + spectral centroid + dominant frequency). `tests/test_phase2_features.py` checks analytical ground truth: sine wave RMS = `A / sqrt(2)`, Gaussian noise kurtosis `~ 3.0`, and pure sine wave energy landing in the expected FFT band.

**Q16. Which sensors and features mattered most in PHM2010?**  
**A:** By Random Forest impurity (`reports/RESULTS.md` & `feature_importance.csv`), `#1 Fx_rms` (`0.2288`), `#2 Fx_fft_band_2_log` (`3125–6250 Hz`, `0.2142`), and `#3 Vx_fft_band_8_log` (`21875–25000 Hz`, `0.0895`) led. On held-out permutation importance (`c6`), `Vx_fft_band_8_log` gave the largest MAE increase (`+0.446 um`).

**Q17. What did your 5-group sensor ablation show?**  
**A:** From `reports/results/ablation.csv`:
- `all_channels` (133 feats): Cut MAE `13.72 ± 1.31 um`, Macro F1 **`0.865 ± 0.029`** (`88.0%` acc)
- `force_plus_vibration` (114 feats): MAE `13.56 ± 1.49 um`, F1 `0.741 ± 0.212`
- `vibration_only` (57 feats): MAE `13.32 ± 3.73 um`, F1 `0.602 ± 0.319`
- `force_only` (57 feats): MAE `19.61 ± 7.10 um`, F1 `0.691 ± 0.110`
- `ae_only` (19 feats): MAE `25.30 ± 4.76 um`, F1 `0.476 ± 0.112`
Using all three modalities gives far lower fold-to-fold classification variance (`std 0.029` vs. `0.319` vibration-only).

**Q18. Why aggregate predictions at cut level with the median instead of the mean?**  
**A:** A single cut has up to `8` sequential `0.1 s` windows. Taking the **median** across those windows is immune to 1 or 2 transient chip-breaking spikes, giving stable cut-level wear and F1 headline metrics (`reports/RESULTS.md`).

---

## Section C: Leakage, LOCO Evaluation & Model Tradeoffs (Q19–Q29)

**Q19. What is data leakage in CNC tool wear ML, and how do you test against it?**  
**A:** Leakage occurs if windows from the same cut or cutter appear in both train and test, if target/ID columns (`cut_id`, `cutter`, `wear_um`) sneak into model inputs, or if `StandardScaler` sees test-cutter statistics. In `tests/test_phase3_models.py`:
- `test_model_inputs_exclude_all_metadata_and_targets` asserts only the `133` sensor features reach models.
- `test_loco_cutters_disjoint_and_baseline_calibration_isolated` verifies train and test cutter IDs never overlap and scaling fits strictly on training cutters inside `Pipeline` + `GroupKFold`.

**Q20. Why Leave-One-Cutter-Out (LOCO) instead of a standard 80/20 random split?**  
**A:** A random 80/20 split lets a model memorize cut #142's specific vibration fingerprint from windows 1–6 and test on windows 7–8 of the exact same cut, scoring fake `99%` accuracy. LOCO tests true generalization: train on 2 physical tools and test on a brand-new 3rd tool.

**Q21. Why did `KNeighborsRegressor` win regression, and what is its biggest limitation?**  
**A:** Under raw 3-fold LOCO (`reports/results/loco_regression_summary.csv`), `KNeighborsRegressor` achieved the lowest Cut MAE (**`13.72 ± 1.31 um`**, RMSE `16.02 um`, R² `+0.788`), beating `RandomForestRegressor` (`14.88 ± 6.43 um`), `Baseline_CutNumberLinear` (`19.52 ± 4.87 um`), and `Baseline_TrainMean` (`31.83 ± 5.45 um`). **Its hard limit is extrapolation:** KNN averages neighbor targets, so `demo_c6` (trained on `c1`/`c4`) plateaus near **`175–176 um`** (`c_6_315.csv` predicts `176.39 um` when true wear is `215.94 um`). Our UI/CLI flags predictions at `>= 85%` of `train_max_wear_um`.

**Q22. Why did `LinearRegression` and `MLPRegressor` perform poorly (`23.94 um` and `24.40 um` raw, worse on calibrated)?**  
**A:** With `133` strongly collinear features and only `2` training cutters per fold, `LinearRegression` overfits cross-feature correlations (`c1` fold R² `-6.937`) and `MLPRegressor` overfits cutter-specific curvature (`c6` fold R² `-0.607`). Both fail to beat the plain-NumPy `Baseline_CutNumberLinear` (`19.52 um`), which we state honestly in the Model Performance page and `RESULTS.md`.

**Q23. What did `Baseline_CutNumberLinear` and `Baseline_TrainMean` prove?**  
**A:** `Baseline_TrainMean` (`31.83 um` MAE, `415` two-class jumps) proves models outperform guessing the average. `Baseline_CutNumberLinear` (`19.52 um` MAE, Macro F1 `0.645`) fits wear linearly from cut number alone with **zero sensors**; `KNeighborsRegressor` (`13.72 um`) beats it by `5.80 um` MAE and `SVC` (`0.865` F1) beats it by `+0.220` F1, proving real sensor value — while exposing weak models like `LinearRegression` that failed to beat a simple cut counter.

**Q24. What happened when you tried per-cutter first-30-cuts baseline calibration (`baseline_calibrated`)?**  
**A:** First-30-cuts inspection (`feature_qa.json`) showed fresh cutters shift by `0.50 SD` median (`0.687 SD` mean, `35/133` features `> 1 SD`). We tested dividing each cutter's features by its first 30 cuts' MAD. Because some features have tiny spread when fresh and huge amplitude when worn, dividing produced extreme z-scores on held-out cuts — `KNeighborsRegressor` worsened (`13.72 -> 18.69 um`), `LinearRegression` exploded (`180.16 um`), and `MLPRegressor` exploded (`1649.79 um`, `loco_regression_summary.csv`). So `raw` won cleanly.

**Q25. Why report adjacent errors separately from two-class jumps (`fresh <-> worn`)?**  
**A:** Misclassifying a cut right near `95 um` or `120 um` (`fresh <-> moderate` or `moderate <-> worn`) is a mild boundary error (`113` or `12.0%` for `SVC`), whereas predicting `fresh` on a `worn` tool (`fresh <-> worn` jump) is a dangerous failure that risks tool breakage. `SVC`, `KNeighborsClassifier`, `MLPClassifier`, and `LogisticRegression` (`raw`) all achieved **`0` two-class jumps (`0.0%`)**, vs. `415` (`43.9%`) for `Baseline_TrainMean` (`loco_classification_summary.csv`).

**Q26. Why does the UI alert come from the KNN regressor instead of `SVC`, even though `SVC` has higher classification F1 (`0.865` vs `0.803`)?**  
**A:** **Rule R4 (One Source of Truth):** if `SVC` drove the status while `KNN` displayed `wear_um`, `KNN` could say `116 um` (below `120 um`) while `SVC` flashed `REPLACE` — a direct contradiction! Passing `KNN`'s predicted wear through `classify_wear_um()` guarantees class and status can never contradict (`test_inference_status_and_class_never_disagree`), while `SVC` is shown separately as a calibrated **second opinion** (`low confidence` flagged below `0.60`).

**Q27. What happens in `demo_c6` vs. the `production` bundle?**  
**A:** `demo_c6` (default in UI and CLI) trains only on `c1 + c4`, holding out `c6` as a genuine unseen test. `production` trains on all 3 labelled cutters (`c1 + c4 + c6`) for maximum coverage, so the UI warns clearly that `production` metrics are **not** a held-out test.

**Q28. Look at the ablation table: `vibration_only` got `13.32 um` MAE vs `13.72 um` for `all_channels`. Does that mean vibration alone is better?**  
**A:** Look at the standard deviations in `reports/results/ablation.csv`: `vibration_only` has `13.32 ± 3.73 um` MAE and `0.602 ± 0.319` F1 (`62.4%` acc), whereas `all_channels` has **`13.72 ± 1.31 um`** MAE and **`0.865 ± 0.029`** F1 (`88.0%` acc). With only 3 folds, a `0.40 um` mean difference is well inside fold spread, while `all_channels` cuts classification variance by `10x`.

**Q29. Why were `GroupKFold` splits used inside each LOCO fold?**  
**A:** Inside each training fold (2 cutters, e.g., `c1 + c4`), `GroupKFold(groups=cutter, n_splits=2)` validates candidate hyperparameters (`n_neighbors`, `C`, `max_depth`) on one full cutter after fitting on the other, preventing window-level overfitting during grid search.

---

## Section D: Validation, Inference & Dashboard (Q30–Q35)

**Q30. What happens if a sensor channel is missing or a wrong CSV is uploaded?**  
**A:** `src/toolwear/validation.py` **rejects it immediately before inference** with a clear `ValueError` and non-zero CLI exit code (zero Python tracebacks in the UI or CLI). In `tests/test_phase4_inference.py` and `tests/test_phase5_samples.py`, we test `12` rejection cases: wrong column names, wrong channel count (e.g., 6-col or ESP32 CSV), below minimum length, too short for 1 window (`< 5000` rows), `NaN`, `Inf`, wrong sampling rate (`!= 50000 Hz`), bad units (`kN`/`mm/s`/`out-of-range`), empty file, header-only CSV, and `.bin` non-CSV.

**Q31. Why did uploaded files in `Batch Analysis` show a warning on remaining-life estimates?**  
**A:** Remaining cuts to `120 um` is a linear slope fit from the batch trend — we explicitly label it *"rough linear estimate, not a guarantee"* and note that late-life predictions plateau at the training wear ceiling.

**Q32. Why did you rename `app/app.py` to `app/main.py`?**  
**A:** Streamlit puts the entry script's directory first on `sys.path`, so naming the entry file `app/app.py` caused `from app.data_access import ...` to resolve `app` to the script module instead of the `app/` package. Renaming to `app/main.py` with `app/__init__.py` and testing real `subprocess` `/_stcore/health` startup resolved it permanently.

**Q33. Why use `@st.cache_resource` in the dashboard?**  
**A:** Model bundles and cached Parquet feature matrices (`data/processed/`) load once per Streamlit server process, so single-cut predictions in `Analyzer` complete in roughly ~1 second.

**Q34. What does `Test Lab` demonstrate to examiners?**  
**A:** Without editing code, examiners can click through all `21` files in `data/samples/manifest.json` (`19.72 MB`) — seeing held-out `c6` cuts progress from `fresh` to `worn`, unlabelled `c2`/`c3`/`c5` cuts tagged `"no ground truth"`, and every malformed input rejected cleanly with no traceback.

**Q35. How did you verify the dashboard automatically?**  
**A:** `tests/test_phase6_dashboard.py` tests CSS rules (confirming sidebar expand/collapse and `<= 768px` mobile `MENU` buttons are never hidden), runs all 9 pages via Streamlit `AppTest`, checks `60 um` regression chart capping + Live Rig threshold formatting sync, executes manifest samples end-to-end, and launches a real `streamlit run app/main.py` subprocess checking `/_stcore/health == "ok"`.

---

## Section E: ESP32 Hardware Rig & Scope (Q36–Q42)

**Q36. What hardware components are in your ESP32 rig, and what is the total cost?**  
**A:** As documented in [`docs/ESP32_RIG.md`](ESP32_RIG.md), the complete 9-item BOM totals **1,260 INR**:
- ESP32 Dev Module (`450` INR) + ESP32 USB cable (`70` INR)
- MPU6050 3-axis accelerometer (`150` INR) + Analog sound sensor module (`120` INR)
- 12V DC motor (`200` INR) + 12V 2A DC supply (`160` INR)
- Mounting plank (`30` INR) + mounting box (`30` INR) + jumper wires (`50` INR)
Note: **There is NO current sensor (`ACS712`)** anywhere in the design.

**Q37. Why can't the ESP32 rig feed the trained PHM2010 ML wear models?**  
**A:** Two fundamental reasons (**Rule R8**):
1. **Channel mismatch:** PHM2010 models require `7` specific channels (`Fx, Fy, Fz` forces + `Vx, Vy, Vz` vibration + `AE_rms`). The ESP32 rig only has 3-axis accelerometer + 1 sound sensor (even uploading `ESP32_SIMULATED_rig_log.csv` to the ML analyzer triggers `"Wrong column names or order"`).
2. **Sampling rate / bandwidth:** PHM2010 runs at `50,000 Hz` (`25 kHz` Nyquist). Our MPU6050 burst loop runs near `~800–1000 Hz` (`~400–500 Hz` Nyquist). Therefore, Live Rig plots a vibration threshold indicator (`g RMS`) + relative `sound_rms` trend, never `um` wear.

**Q38. Why is the sound sensor wired to `GPIO34` (`ADC1`) instead of an `ADC2` pin?**  
**A:** On ESP32, **ADC2 is shared with the Wi-Fi hardware driver** and fails to read reliably whenever Wi-Fi is active. `GPIO34` is an `ADC1_CH6` input-only pin, so sound sampling keeps working while `HTTPClient` POSTs JSON over Wi-Fi (`firmware/esp32_rig/esp32_rig.ino`).

**Q39. Why do you subtract the window mean from each MPU6050 axis and from the sound ADC?**  
**A:** An accelerometer at rest reads `+1 g` along whichever axis points down due to Earth's gravity, and the sound sensor module sits around a mid-rail DC bias. Subtracting the `256`-sample window mean removes gravity and DC offset so RMS measures **dynamic AC vibration/acoustic energy only**.

**Q40. Why does `firmware/esp32_rig/esp32_rig.ino` normalize `sound_rms` to `0..1` instead of decibels (dB)?**  
**A:** An uncalibrated analog sound module lacks an SPL microphone calibration curve (`94 dB` reference). Dividing 12-bit `analogRead(34)` counts by `4095.0` outputs a transparent, unitless relative AC amplitude in `[0.0, 1.0]` (`<= 0.5` AC RMS), which `ingest_server.py` enforces (`0.0 <= sound_rms <= 1.0`).

**Q41. Why should a DC motor NEVER be connected directly to an ESP32 pin?**  
**A:** An ESP32 GPIO sources at most a few tens of milliamps at `3.3 V`, whereas a `12 V` DC motor draws high current and creates destructive inductive back-EMF spikes when switched off. It must use an external driver module or logic-level MOSFET with a **flyback diode** across the motor terminals, confirmed with the project supervisor before powering on (`docs/ESP32_RIG.md`).

**Q42. How did you handle concatenated runs in `data/live/rig_log.csv`, and was the `.ino` tested on hardware?**  
**A:** Whenever the ESP32 reboots or the simulator restarts, `timestamp_ms` resets to `0`. `app/pages/live_rig.py::split_rig_sessions()` detects any backwards jump (`ts[i] < ts[i-1]`), splits runs into numbered sessions, plots only the **latest session** by default (with a `Session` selector and a `Clear log` button), avoiding overlapping traces (`test_live_rig_splits_concatenated_sessions_and_clears_log`). Honestly: `esp32_rig.ino` was **not** compiled or flashed on physical ESP32 hardware in this environment; all desktop tests used `ingest_server.py` + `scripts/simulate_esp32_post.py`.
