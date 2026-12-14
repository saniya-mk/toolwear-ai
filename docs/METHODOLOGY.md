# ToolWearAI — Methodology & Experimental Protocol

Every design choice, threshold, and metric in this document comes directly from [`config/config.yaml`](../config/config.yaml), [`reports/results/feature_qa.json`](../reports/results/feature_qa.json), [`reports/results/decision_engine.json`](../reports/results/decision_engine.json), and [`reports/RESULTS.md`](../reports/RESULTS.md).

---

## 1. Problem Formulation

During high-speed CNC face milling, flank wear (`VB`, measured in micrometres `um` across three flutes) grows gradually from an initial break-in stage through steady wear to accelerated failure. ToolWearAI solves two coupled tasks from 7-channel sensor windows (`50 kHz`):
1. **Regression:** Predict continuous flank wear (`wear_um`), defined in `config/config.yaml` as the arithmetic mean of `flute_1`, `flute_2`, and `flute_3`.
2. **Classification & Alerting:** Map wear to one of three ordered states (`fresh`, `moderate`, `worn`) and operational alerts (`healthy`, `monitor`, `replace`).

---

## 2. Dataset & Honest Partitioning (PHM2010)

As verified in [`docs/DATA.md`](DATA.md):
- **Raw files:** `6` cutters (`c1`–`c6`), `315` cuts per cutter, `7` headerless numeric channels (`Fx`, `Fy`, `Fz`, `Vx`, `Vy`, `Vz`, `AE_rms`), sampled at `50,000 Hz`, ranging from `127,399` to `252,492` rows per cut CSV.
- **Labelled cutters (`c1`, `c4`, `c6`):** `945` cuts total (`315 x 3`) with ground-truth wear CSVs (`cut,flute_1,flute_2,flute_3`).
- **Unlabelled cutters (`c2`, `c3`, `c5`):** `945` cuts total with no ground-truth CSVs; cached separately (`phm2010_unlabelled`) and strictly excluded from training and LOCO metrics.

### Class Boundaries & Rule R4 (One Source of Truth)
From `config/config.yaml` and `scripts/inspect_wear.py`:
- Pooled tertiles across `c1`, `c4`, `c6` were `q33 = 94.76 um` and `q67 = 121.10 um`, while `c1` reached a lower final mean wear (`165.17 um`) than `c4` (`203.08 um`) and `c6` (`215.94 um`).
- Choosing **`fresh <= 95.0 um`**, **`moderate <= 120.0 um`**, and **`worn > 120.0 um`** (`replacement_limit_um = 120.0`) guarantees all 3 classes appear in every LOCO fold:
  - `c1`: `126` fresh, `85` moderate, `104` worn
  - `c4`: `143` fresh, `99` moderate, `73` worn
  - `c6`: `53` fresh, `116` moderate, `146` worn
  - Pooled: `322` fresh, `300` moderate, `323` worn
- Under **Rule R4**, `src/toolwear/config.py::classify_wear_um()` is the sole authority: the displayed dashboard/CLI status (`healthy`, `monitor`, `replace`) and class (`fresh`, `moderate`, `worn`) are both derived from the single predicted wear value (`KNeighborsRegressor`), making contradictions impossible (`test_inference_status_and_class_never_disagree`). `SVC` is displayed alongside as an independent **second opinion** with its top predicted probability and a `"low confidence"` flag whenever `< 0.60`.

---

## 3. Streaming Pre-Processing & Segmentation (Rule R6)

To avoid loading gigabytes of raw CSVs into RAM (benchmark on `c1`: `54.59 s`, peak OS working set `119.49 MB` vs. `2 GB` target):
1. Each cut CSV is streamed one file at a time (`src/toolwear/io_phm2010.py`).
2. **Steady-cut segmentation (`src/toolwear/segmentation.py`):**
   - Computes rolling force magnitude RMS (`window = 2500` samples = `0.05 s`) over `[Fx, Fy, Fz]`.
   - Identifies active steady cutting above `40%` (`steady_force_fraction: 0.4`) of peak rolling force (with a central-`60%` fallback if needed).
   - Skips a `10%` safety margin (`steady_margin_fraction: 0.10`) at both entry and exit ends so ramp transients never enter extracted windows (`0` fallback cuts across all `1,890` PHM2010 cuts in `feature_qa.json`).
3. **Non-overlapping windowing & QA gates:**
   - Extracts up to `K = 8` windows per cut, each `5,000` samples (`0.1 s` at `50 kHz`).
   - Drops windows whose force RMS falls below `80%` of the cut's steady median or whose peak exceeds `5.0x` median MAD (`min_window_force_rms_fraction: 0.80`, `max_window_spike_factor: 5.0`).
   - Per `reports/results/feature_qa.json`, `7,554` of `7,560` labelled windows were kept (`c1` dropped `4`, `c4` dropped `2`, `c6` dropped `0`) and `7,526` of `7,560` unlabelled windows were kept (`c2`: `3`, `c3`: `16`, `c5`: `15`), with `0` spike drops.

---

## 4. Feature Engineering & Caching

Each `5,000 x 7` window yields **`133` raw features** (`19` per channel × `7` channels, computed with NumPy/SciPy in `src/toolwear/features.py`):
- **9 Time-domain features per channel:** `rms`, `mean`, `std`, `peak`, `peak_to_peak`, `crest_factor`, `kurtosis`, `skewness`, `zero_crossing_rate`.
- **10 Frequency-domain features per channel (mean-subtracted AC signal):**
  - `8` log10-scaled equal-width FFT band energies spanning `0 Hz` to Nyquist (`25,000 Hz`, i.e., `3,125 Hz` per band)
  - `spectral_centroid` (`Hz`)
  - `dominant_frequency` (`Hz`)
- Matrices are saved raw (`normalised=False`) to `data/processed/features_labelled_55ecce9c0a5c.parquet` (`(7554, 146)`) and `features_unlabelled_55ecce9c0a5c.parquet` (`(7526, 138)`), with `0` NaNs, `0` Infs, and `0` constant features (`reports/results/feature_qa.json`).

---

## 5. Leave-One-Cutter-Out (LOCO) Protocol & Leakage Prevention (Rule R3)

- **Why LOCO instead of random window split:** Windows from the same cut (and cuts from the same tool run) are temporally correlated. Randomly splitting windows leaks adjacent `0.1 s` snapshots of the same cut into train and test, inflating accuracy artificially while failing on a brand-new cutter. LOCO holds out **an entire physical cutter** (`c1`, `c4`, or `c6`) for testing while training on the remaining two.
- **Nested hyperparameter tuning:** Inside each LOCO fold, grids were tuned using 2-fold `GroupKFold(groups=cutter)` strictly on the two training cutters. `StandardScaler` was wrapped inside scikit-learn `Pipeline`s so test statistics were never touched.
- **Strict feature isolation:** An explicit unit test (`test_model_inputs_exclude_all_metadata_and_targets`) asserts that `cutter`, `cut_id`, `window_idx`, `wear_um`, `wear_class`, and every metadata column are stripped before passing `(n, 133)` arrays to any estimator.
- **Cut-level aggregation (headline metric):** Models score each `0.1 s` window individually, and cut-level wear is aggregated via the **median** across that cut's valid windows (robust to transient chip-impact outliers). Classification aggregates probabilities or votes to cut level.

---

## 6. Key Findings: Raw vs. Baseline-Calibrated, Baselines & Ablation

1. **Raw won over `baseline_calibrated` (`reports/RESULTS.md`):**
   - First-30-cuts comparison (`feature_qa.json`) showed fresh cutters differ (`median shift = 0.50 SD`, `mean = 0.687 SD`, `35/133` features `> 1 SD`). We tested per-cutter standardization using only each cutter's first 30 unlabelled cuts' median and `1.4826 * MAD`.
   - Dividing late-wear signals by tiny fresh MAD values produced extreme feature outliers on the held-out cutter, hurting every model (`KNeighborsRegressor` MAE degraded from `13.72 um` raw to `18.69 um`; `LinearRegression` blew up to `180.16 um`; `MLPRegressor` blew up to `1649.79 um`). Therefore `raw` was selected cleanly.
2. **Comparison vs. Plain-NumPy Baselines (`reports/RESULTS.md`):**
   - `KNeighborsRegressor` (`13.72 ± 1.31 um`) beat both `Baseline_CutNumberLinear` (`19.52 ± 4.87 um`, `-5.80 um` error) and `Baseline_TrainMean` (`31.83 ± 5.45 um`).
   - `LinearRegression` (`23.94 ± 9.01 um`) and `MLPRegressor` (`24.40 ± 16.72 um`) failed to beat `Baseline_CutNumberLinear` across raw LOCO folds because 133 collinear spectral/amplitude features overfit cross-cutter shifts with only 2 training cutters.
   - All top classifiers had **0 two-class jumps (`fresh <-> worn`)**, whereas `Baseline_TrainMean` committed `415` two-class jumps (`43.9%`).
3. **Sensor-Group Ablation (`reports/results/ablation.csv`):**
   - `all_channels` (133 features): `KNeighborsRegressor` MAE = `13.72 ± 1.31 um`, `SVC` Macro F1 = **`0.865 ± 0.029`** (`88.0%` acc)
   - `force_plus_vibration` (114): MAE = `13.56 ± 1.49 um`, F1 = `0.741 ± 0.212`
   - `vibration_only` (57): MAE = `13.32 ± 3.73 um`, F1 = `0.602 ± 0.319` (wide variance without force/AE)
   - `force_only` (57): MAE = `19.61 ± 7.10 um`, F1 = `0.691 ± 0.110`
   - `ae_only` (19): MAE = `25.30 ± 4.76 um`, F1 = `0.476 ± 0.112`
   - **Takeaway:** Cutting force (`Fx`) provides low-variance physical separation (`Fx_rms` RF impurity `0.2288`, `Fx_fft_band_2_log` `0.2142`), while combining Force + Vibration + AE stabilizes classification across unseen cutters (`F1 std` drops from `0.319` vibration-only to `0.029` all-channels).
