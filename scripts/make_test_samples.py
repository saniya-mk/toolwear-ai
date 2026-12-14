"""Generate the Phase 5 test pack and manifest in `data/samples/`.

Builds from real PHM2010 cuts (when `data/raw/` is available; otherwise tagged
synthetic fallback):
- Held-out `c6` fresh, moderate, worn, and end-of-life single windows
- Held-out `c6` multi-window recording and full tool-life batch CSV
- Unlabelled `c2`, `c3`, `c5` cut samples (for "no ground truth" demos)
- Simulated ESP32 rig log (`ESP32_SIMULATED_rig_log.csv`, rejected by 7-ch models)
- 11 invalid input files covering every validation rejection path
- `data/samples/manifest.json` documenting expected outcome, message, and class
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from toolwear.config import REPO_ROOT, classify_wear_um, load_config, resolve_path  # noqa: E402
from toolwear.io_phm2010 import discover_cutter_files, load_cut_csv, load_wear_table  # noqa: E402
from toolwear.segmentation import segment_and_window_cut  # noqa: E402
from toolwear.synthetic import generate_synthetic_cut_signal  # noqa: E402
from toolwear.validation import EXPECTED_CHANNELS  # noqa: E402

HEADER_STR = ",".join(EXPECTED_CHANNELS)


def _write_signal_csv(path: Path, arr: np.ndarray, header: str | None = HEADER_STR) -> None:
    """Write a `(N, C)` array to CSV with optional header."""
    df = pd.DataFrame(arr)
    if header is not None:
        cols = [c.strip() for c in header.split(",")]
        df.columns = cols
        df.to_csv(path, index=False, float_format="%.5f")
    else:
        df.to_csv(path, index=False, header=False, float_format="%.5f")


def _extract_real_or_synthetic_cut(
    raw_dir: Path,
    cutter: str,
    cut_num: int,
    fallback_wear_um: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, float | None, str]:
    """Load one real PHM2010 cut if present, else generate clearly tagged synthetic cut."""
    disc = discover_cutter_files(raw_dir, cutter, require_wear_for_labelled=False)
    if not disc.errors and len(disc.cut_files) >= cut_num:
        sig = load_cut_csv(disc.cut_files[cut_num - 1])
        true_w: float | None = None
        if disc.wear_file is not None and cutter in cfg["data"]["labelled_cutters"]:
            wdf = load_wear_table(disc.wear_file, mode=str(cfg["data"]["wear_target_mode"])).set_index("cut")
            true_w = float(wdf.loc[cut_num, "wear_um"])
        return sig, true_w, "phm2010"

    sig = generate_synthetic_cut_signal(wear_um=fallback_wear_um, n_samples=80000, seed=cut_num)
    return sig, (fallback_wear_um if cutter in cfg["data"]["labelled_cutters"] else None), "synthetic"


def _middle_steady_window(sig: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Return one clean 5,000-sample steady window from the middle of a cut."""
    windows, _, _ = segment_and_window_cut(sig, cfg)
    return windows[len(windows) // 2]


def _steady_slice(sig: np.ndarray, length: int, cfg: dict[str, Any]) -> np.ndarray:
    """Extract a contiguous slice of `length` samples inside the steady region."""
    windows, seg, _ = segment_and_window_cut(sig, cfg)
    if (seg.inner_end_idx - seg.inner_start_idx) >= length:
        mid = (seg.inner_start_idx + seg.inner_end_idx) // 2
        start = max(seg.inner_start_idx, mid - length // 2)
        return sig[start : start + length]
    return sig[: min(len(sig), length)]


def _build_esp32_simulated_csv(path: Path) -> None:
    """Create a simulated 7-column ESP32 FEATURE log (MPU6050 + sound sensor, never feeds 7-ch PHM2010 models)."""
    rng = np.random.default_rng(77)
    n = 120
    rows = []
    for i in range(n):
        t_ms = i * 200
        drift = 1.0 + 0.35 * (i / float(n))
        vx = round(float(0.08 * drift + rng.normal(0, 0.005)), 5)
        vy = round(float(0.09 * drift + rng.normal(0, 0.005)), 5)
        vz = round(float(0.07 * drift + rng.normal(0, 0.005)), 5)
        vmag = round(float(np.sqrt(vx * vx + vy * vy + vz * vz)), 5)
        rows.append(
            {
                "timestamp_ms": t_ms,
                "vib_rms_x": vx,
                "vib_rms_y": vy,
                "vib_rms_z": vz,
                "vib_dom_hz": round(float(172.0 + rng.normal(0, 3.0)), 2),
                "sound_rms": round(float(0.18 * drift + rng.normal(0, 0.01)), 5),
                "vib_mag_rms": vmag,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def build_test_pack(out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Generate all Phase 5 sample files and `manifest.json` inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    manifest_entries: list[dict[str, Any]] = []
    sources_seen: set[str] = set()

    # 1. Held-out c6 single-window examples (fresh, moderate, worn, end-of-life)
    c6_single_specs = [
        ("c6_fresh_cut010_window.csv", 10, 66.18, "fresh", "healthy", "Single steady 5,000-sample window from held-out c6 cut 10 (fresh)."),
        ("c6_moderate_cut115_window.csv", 115, 113.83, "moderate", "monitor", "Single steady 5,000-sample window from held-out c6 cut 115 (moderate)."),
        ("c6_worn_cut230_window.csv", 230, 152.26, "worn", "replace", "Single steady 5,000-sample window from held-out c6 cut 230 (worn)."),
        ("c6_eol_cut315_window.csv", 315, 215.94, "worn", "replace", "Single steady 5,000-sample window from held-out c6 cut 315 (end-of-life)."),
    ]
    for fname, cut_num, fb_wear, exp_cls, exp_status, desc in c6_single_specs:
        sig, true_w, src = _extract_real_or_synthetic_cut(raw_dir, "c6", cut_num, fb_wear, cfg)
        sources_seen.add(src)
        win = _middle_steady_window(sig, cfg)
        _write_signal_csv(out_dir / fname, win)
        manifest_entries.append(
            {
                "filename": fname,
                "kind": "single_cut",
                "category": "valid_heldout",
                "cutter": "c6",
                "cli_args": ["--cutter", "c6"] + (["--true-wear", f"{true_w:.2f}"] if true_w is not None else []),
                "expected_outcome": "accept",
                "expected_message": exp_status,
                "expected_class": exp_cls,
                "expected_status": exp_status,
                "true_wear_um": round(float(true_w), 2) if true_w is not None else None,
                "data_source": src,
                "description": desc,
            }
        )

    # 2. Held-out c6 multi-window recording (60,000 steady samples -> multiple windows)
    sig150, true150, src150 = _extract_real_or_synthetic_cut(raw_dir, "c6", 150, 117.64, cfg)
    sources_seen.add(src150)
    multi_slice = _steady_slice(sig150, 60000, cfg)
    multi_fname = "c6_multiwindow_cut150.csv"
    _write_signal_csv(out_dir / multi_fname, multi_slice)
    manifest_entries.append(
        {
            "filename": multi_fname,
            "kind": "single_cut",
            "category": "valid_heldout",
            "cutter": "c6",
            "cli_args": ["--cutter", "c6"] + (["--true-wear", f"{true150:.2f}"] if true150 is not None else []),
            "expected_outcome": "accept",
            "expected_message": "monitor",
            "expected_class": "moderate",
            "expected_status": "monitor",
            "true_wear_um": round(float(true150), 2) if true150 is not None else None,
            "data_source": src150,
            "description": "Multi-window (60,000 samples / 1.2 s) steady recording from held-out c6 cut 150.",
        }
    )

    # 3. Held-out c6 full tool-life batch file (15 cuts across life, 5,000 steady samples per cut)
    batch_cuts = [1, 22, 45, 68, 90, 115, 138, 160, 185, 208, 230, 252, 275, 295, 315]
    batch_frames: list[pd.DataFrame] = []
    for c_num in batch_cuts:
        b_sig, b_wear, b_src = _extract_real_or_synthetic_cut(raw_dir, "c6", c_num, 30.0 + c_num * 0.55, cfg)
        sources_seen.add(b_src)
        b_win = _middle_steady_window(b_sig, cfg)
        b_df = pd.DataFrame(b_win, columns=list(EXPECTED_CHANNELS))
        b_df.insert(0, "cut_id", c_num)
        b_df["true_wear_um"] = round(float(b_wear), 3) if b_wear is not None else np.nan
        batch_frames.append(b_df)
    batch_fname = "c6_tool_life_batch.csv"
    pd.concat(batch_frames, ignore_index=True).to_csv(out_dir / batch_fname, index=False, float_format="%.5f")
    manifest_entries.append(
        {
            "filename": batch_fname,
            "kind": "batch",
            "category": "valid_batch",
            "cutter": "c6",
            "cli_args": [],
            "expected_outcome": "accept",
            "expected_message": "replace",
            "expected_class": "worn",
            "expected_status": "replace",
            "true_wear_um": 215.94,
            "data_source": sources_seen.copy().pop() if len(sources_seen) == 1 else "mixed",
            "description": "15-cut held-out c6 full tool-life batch CSV (cut_id, 7 channels, true_wear_um) reaching worn/replace.",
        }
    )

    # 4. Unlabelled cutters c2, c3, c5 (tagged "no ground truth")
    for u_cutter, u_cut in (("c2", 150), ("c3", 200), ("c5", 280)):
        u_sig, _, u_src = _extract_real_or_synthetic_cut(raw_dir, u_cutter, u_cut, 105.0, cfg)
        sources_seen.add(u_src)
        u_slice = _steady_slice(u_sig, 50000, cfg)
        u_fname = f"{u_cutter}_unlabelled_cut{u_cut}.csv"
        _write_signal_csv(out_dir / u_fname, u_slice)
        manifest_entries.append(
            {
                "filename": u_fname,
                "kind": "single_cut",
                "category": "valid_unlabelled",
                "cutter": u_cutter,
                "cli_args": ["--cutter", u_cutter],
                "expected_outcome": "accept",
                "expected_message": "no ground truth",
                "expected_class": None,
                "expected_status": None,
                "true_wear_um": None,
                "data_source": u_src,
                "description": f"Unlabelled demo recording from {u_cutter} cut {u_cut} (50,000 steady samples; no ground truth).",
            }
        )

    # 5. Simulated ESP32 log (must contain SIMULATED; valid for Live Rig, rejected by 7-ch models)
    esp32_fname = "ESP32_SIMULATED_rig_log.csv"
    _build_esp32_simulated_csv(out_dir / esp32_fname)
    manifest_entries.append(
        {
            "filename": esp32_fname,
            "kind": "single_cut",
            "category": "esp32_simulated",
            "cutter": None,
            "cli_args": [],
            "expected_outcome": "reject",
            "expected_message": "Wrong column names or order",
            "expected_class": None,
            "expected_status": None,
            "true_wear_um": None,
            "data_source": "synthetic",
            "description": "Simulated 6-col ESP32 FEATURE log (MPU6050 + sound sensor) for Live Rig indicator; rejected by 7-channel wear inference (Rule R8).",
        }
    )

    # 6. All 11 invalid files covering every rejection rule
    base_win = _middle_steady_window(sig150, cfg)

    invalid_specs: list[tuple[str, list[str], str, str]] = [
        ("invalid_wrong_columns.csv", [], "Wrong column names", "7 columns with wrong header order (Fy,Fx,Fz,Vx,Vy,Vz,AE_rms)."),
        ("invalid_wrong_channels.csv", [], "Wrong channel count", "Only 5 numeric sensor columns instead of 7."),
        ("invalid_too_short_below_min.csv", [], "below minimum", "Only 50 rows (0.001 s at 50 kHz), below minimum signal length."),
        ("invalid_too_short_for_window.csv", [], "too short for 1 window", "2,000 rows (0.040 s at 50 kHz), above minimum but < 5,000 samples."),
        ("invalid_nan.csv", [], "Invalid or missing value", "5,000-row CSV containing a NaN cell."),
        ("invalid_inf.csv", [], "Invalid or missing value", "5,000-row CSV containing an inf cell."),
        ("invalid_wrong_sampling_rate.csv", ["--sampling-rate", "1000"], "Wrong sampling rate", "Valid 7-channel CSV evaluated with mismatched sampling rate 1000 Hz."),
        ("invalid_bad_units.csv", [], "Invalid units", "CSV header specifies wrong units Fx (lbf)."),
        ("invalid_empty.csv", [], "Empty CSV", "0-byte empty file."),
        ("invalid_header_only.csv", [], "no signal data rows", "Header row only with zero data rows."),
        ("invalid_non_csv.bin", [], "Non-CSV file rejected", "Binary .bin file instead of a .csv recording."),
    ]

    _write_signal_csv(out_dir / "invalid_wrong_columns.csv", base_win[:100], header="Fy,Fx,Fz,Vx,Vy,Vz,AE_rms")
    _write_signal_csv(out_dir / "invalid_wrong_channels.csv", base_win[:100, :5], header=None)
    _write_signal_csv(out_dir / "invalid_too_short_below_min.csv", base_win[:50])
    _write_signal_csv(out_dir / "invalid_too_short_for_window.csv", base_win[:2000])

    nan_df = pd.DataFrame(base_win, columns=list(EXPECTED_CHANNELS))
    nan_df.to_csv(out_dir / "invalid_nan.csv", index=False, float_format="%.5f")
    nan_lines = (out_dir / "invalid_nan.csv").read_text(encoding="utf-8").splitlines()
    nan_lines[10] = "0.1,0.2,NaN,0.01,0.02,0.03,0.004"
    (out_dir / "invalid_nan.csv").write_text("\n".join(nan_lines) + "\n", encoding="utf-8")

    inf_lines = list(nan_lines)
    inf_lines[10] = "0.1,0.2,inf,0.01,0.02,0.03,0.004"
    (out_dir / "invalid_inf.csv").write_text("\n".join(inf_lines) + "\n", encoding="utf-8")

    _write_signal_csv(out_dir / "invalid_wrong_sampling_rate.csv", base_win)
    _write_signal_csv(out_dir / "invalid_bad_units.csv", base_win[:100], header="Fx (lbf),Fy,Fz,Vx,Vy,Vz,AE_rms")
    (out_dir / "invalid_empty.csv").write_text("", encoding="utf-8")
    (out_dir / "invalid_header_only.csv").write_text(HEADER_STR + "\n", encoding="utf-8")
    (out_dir / "invalid_non_csv.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRNOTACSV")

    for fname, cli_args, exp_msg, desc in invalid_specs:
        manifest_entries.append(
            {
                "filename": fname,
                "kind": "single_cut",
                "category": "invalid",
                "cutter": None,
                "cli_args": cli_args,
                "expected_outcome": "reject",
                "expected_message": exp_msg,
                "expected_class": None,
                "expected_status": None,
                "true_wear_um": None,
                "data_source": "synthetic",
                "description": desc,
            }
        )

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file() and p.name != "manifest.json")
    try:
        rel_samples_dir = out_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_samples_dir = out_dir.name
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "samples_dir": rel_samples_dir,
        "data_source": "phm2010" if sources_seen == {"phm2010"} else "mixed_or_synthetic",
        "total_files": len(manifest_entries),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "entries": manifest_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Recompute exact size including manifest.json.
    final_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    manifest["total_size_mb"] = round(final_bytes / (1024 * 1024), 2)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _ensure_gitignore_if_large(total_size_mb: float) -> bool:
    """Add `data/samples/` to .gitignore if total pack size exceeds 50 MB."""
    if total_size_mb <= 50.0:
        return False
    gitignore_path = REPO_ROOT / ".gitignore"
    text = gitignore_path.read_text(encoding="utf-8") if gitignore_path.is_file() else ""
    if "data/samples/" not in text:
        gitignore_path.write_text(text.rstrip() + "\n\n# Large generated test pack (>50 MB)\ndata/samples/\n", encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to build `data/samples/` and print its manifest summary."""
    parser = argparse.ArgumentParser(description="Build Phase 5 test pack in data/samples/.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config.yaml")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "samples")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    manifest = build_test_pack(args.out_dir, cfg)
    added_ignore = _ensure_gitignore_if_large(float(manifest["total_size_mb"]))

    print(f"Test pack built in: {args.out_dir}")
    print(f"Data source       : {manifest['data_source']}")
    print(f"Total files       : {manifest['total_files']}")
    print(f"Total size        : {manifest['total_size_mb']:.2f} MB (added to .gitignore: {added_ignore})")
    print("-" * 92)
    print(f"{'Filename':36s} | {'Outcome':6s} | {'Exp Class':8s} | Expected Message")
    print("-" * 92)
    for e in manifest["entries"]:
        print(
            f"{e['filename']:36s} | {e['expected_outcome']:6s} | "
            f"{str(e['expected_class'] or '-'):8s} | {e['expected_message']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
