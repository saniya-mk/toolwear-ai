# ToolWearAI Progress Log

## Phase 0 — Plan and Scaffold (Completed & Verified)
- **Done:**
  - Inspected `data/raw/` and documented the nested cut folder layout (`c<id>/c<id>/c_<id>_*.csv` + `c<id>/<id>_wear.csv`) vs. Section 3 in `docs/DATA.md`.
  - Created repository scaffold matching Section 7 (`config/`, `data/`, `src/toolwear/`, `scripts/`, `app/pages/`, `firmware/esp32_rig/`, `tests/`, `docs/`, `reports/`, `models/`, `test_samples/`).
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
  - Full-cutter streaming benchmark on `c1` (315 cuts, 2,520 windows, 0 fallbacks): `54.59s`, peak OS working set `119.49 MB` (well below 2 GB limit).
  - `venv\Scripts\python.exe -m pytest -v` -> all 12 tests passed.
- **Open / Next:**
  - Phase 2 (Features & QA) — awaiting user approval to start.
