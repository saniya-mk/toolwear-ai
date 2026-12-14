# ToolWearAI

Predicting CNC cutting-tool wear from sensor signals using machine learning, with a dashboard to explore it and a small ESP32 rig for live vibration monitoring.

By **Saniya M K**

---

## What it does

- Reads the 7-channel milling signals from the PHM 2010 dataset one cut at a time, so large files don't eat all the memory.
- Finds the steady-cutting part of each cut and splits it into small windows.
- Extracts 133 time- and frequency-domain features per window.
- Compares 7 classic ML models: Linear Regression, Logistic Regression, Decision Tree, KNN, SVM, Random Forest and an MLP.
- Labels tool condition as **fresh**, **moderate** or **worn** (cut-offs at 95 µm and 120 µm in `config/config.yaml`) and gives a status: healthy, monitor or replace.
- Streamlit dashboard with 9 pages: Overview, Analyzer, Batch Analysis, Tool Life Simulation, Pipeline Explorer, Model Performance, Test Lab, Live Rig and About.

## Evaluation

- Cutters c1, c4 and c6 have wear labels. c2, c3 and c5 don't.
- Leave-one-cutter-out: the model is always tested on a cutter it never saw during training. Scaling and tuning use training cutters only, and a test checks the splits never overlap.
- Classic ML only. There are no deep learning libraries, and a test enforces that.

## Results

> Paste your numbers from `reports/RESULTS.md` here (per-fold results and mean ± std).

## Run it (Windows 10/11, Python 3.11)

```powershell
git clone https://github.com/saniya-mk/toolwear-ai.git
cd toolwear-ai
.\scripts\run_all.ps1
```

This sets up a virtual environment, installs the requirements, builds features, trains the models, runs the tests and starts the dashboard.

- Put the PHM2010 data in `data/raw/` first (layout in `docs/DATA.md`). Without it, the script falls back to clearly tagged synthetic data.
- Flags: `-SkipTrain`, `-SkipTests`
- `scripts/run_all.sh` exists for Linux/macOS but is untested.

Predict from one file:

```powershell
python -m toolwear.predict data\samples\c6_worn_cut230_window.csv
```

Run the tests:

```powershell
python -m pytest -v
```

## ESP32 rig

An **MPU6050** (vibration) and a **sound sensor** on an ESP32 send readings over Wi-Fi to a local server. The Live Rig page shows a live vibration trend with a simple threshold indicator.

- Wiring and setup: `docs/ESP32_RIG.md`
- Copy `firmware/esp32_rig/secrets.example.h` to `secrets.h` and add your Wi-Fi details. `secrets.h` is git-ignored, so don't commit it.

## Limitations

- The rig does **not** predict wear in µm. With only vibration and sound sensors, it shows a trend and a threshold indicator.
- Wear predictions come from models trained on PHM2010, not from the rig.
- Results on the unlabelled cutters (c2, c3, c5) are extrapolation with no ground truth.
- The rig has been tested with a simulator so far. Real-hardware results will be added after testing.

## Folders

| Folder | What's in it |
|---|---|
| `src/toolwear/` | Data loading, segmentation, features, models, inference |
| `app/` | Streamlit dashboard |
| `firmware/` | ESP32 sketch and ingest server |
| `config/` | Thresholds and settings |
| `scripts/` | Run scripts, data checks, sample generation |
| `tests/` | Automated tests |
| `docs/` | Methodology, algorithm notes, screenshots |
| `data/samples/` | Small test files |

## Dataset

PHM Society 2010 Data Challenge (high-speed CNC milling tool wear). The full raw data isn't included here, and `data/samples/` only has short excerpts for testing.