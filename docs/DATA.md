# PHM2010 Dataset Specification & Inspected Layout

## 1. Source
- **Dataset:** 2010 PHM Society Conference Data Challenge (high-speed CNC milling run-to-failure)
- **Origin:** PHM Society (`phmsociety.org/competition/phm/10`) / IEEE DataPort (`DOI: 10.21227/jdxd-yy51`)
- **Sampling Rate:** 50 kHz per channel
- **Local Directory:** `data/raw/` (git-ignored, manually extracted)

---

## 2. Inspected Folder Layout vs. Section 3

Section 3 originally expected cut CSVs directly under `data/raw/c<id>/`. Inspection of the actual extracted files in `data/raw/` revealed an extra nested `c<id>/` subfolder for the cut CSVs, while the wear label file stays in the outer `c<id>/` folder:

```text
data/raw/
├─ c1/
│  ├─ c1_wear.csv                 (316 lines: 1 header + 315 rows)
│  └─ c1/
│     └─ c_1_001.csv .. c_1_315.csv   (315 files)
├─ c2/
│  └─ c2/
│     └─ c_2_001.csv .. c_2_315.csv   (315 files, unlabelled)
├─ c3/
│  └─ c3/
│     └─ c_3_001.csv .. c_3_315.csv   (315 files, unlabelled)
├─ c4/
│  ├─ c4_wear.csv                 (316 lines: 1 header + 315 rows)
│  └─ c4/
│     └─ c_4_001.csv .. c_4_315.csv   (315 files)
├─ c5/
│  └─ c5/
│     └─ c_5_001.csv .. c_5_315.csv   (315 files, unlabelled)
└─ c6/
   ├─ c6_wear.csv                 (316 lines: 1 header + 315 rows)
   └─ c6/
      └─ c_6_001.csv .. c_6_315.csv   (315 files)
```

Both `scripts/check_data.py` (Phase 0) and `src/toolwear/io_phm2010.py` (Phase 1) support **both** this nested layout (`c<id>/c<id>/`) and the flat layout (`c<id>/`).

---

## 3. Cut CSV Format & Verified Sample Sizes
- **Header:** None (raw numeric CSV rows)
- **Columns (7 channels, in order):**
  1. `Fx` — cutting force X
  2. `Fy` — cutting force Y
  3. `Fz` — cutting force Z
  4. `Vx` — vibration X
  5. `Vy` — vibration Y
  6. `Vz` — vibration Z
  7. `AE_rms` — acoustic emission RMS
- **Cuts per cutter:** 315 files (`001` to `315`) for every cutter `c1` through `c6`.
- **Verified sample row counts:** `127,399` to `252,492` rows per cut file (for example: `c_1_001.csv` has `127,399` rows; `c_1_315.csv` has `252,492` rows; `c_2_001.csv` has `189,965` rows; `c_4_001.csv` has `165,597` rows; `c_6_001.csv` has `192,315` rows).

---

## 4. Wear Label Files (`c1`, `c4`, `c6`)
- **Unlabelled cutters:** `c2`, `c3`, `c5` have no wear files and are reserved strictly for unlabelled prediction demos.
- **Labelled cutters:** `c1`, `c4`, `c6` each have `<cutter>_wear.csv` with **315 data rows** (plus 1 header row).
- **Exact CSV header:** `cut,flute_1,flute_2,flute_3`
- **Units:** Micrometres (`µm`)
- **Observed final-cut (`cut=315`) wear values:**
  - `c1`: `172.69`, `164.64`, `158.19` µm
  - `c4`: `196.16`, `210.92`, `202.15` µm
  - `c6`: `179.44`, `233.67`, `234.72` µm
