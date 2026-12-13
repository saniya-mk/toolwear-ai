"""Inspect PHM2010 flank wear curves, set class boundaries, and verify steady-cut detection.

Implements Section 4.1 and Section 4.4:
1. Prints per-cutter min, median, max wear (mean and max across flutes) for c1, c4, c6.
2. Evaluates pooled wear quantiles and selects class boundaries (`fresh`, `moderate`,
   `worn`) so that:
   - Thresholds come from the real pooled distribution (never hardcoded 300 um).
   - Every class represents >= 15% of pooled cuts.
   - Every labelled cutter (c1, c4, c6) contains cuts in ALL three classes so no
     leave-one-cutter-out (LOCO) fold is missing a class.
3. Updates `config/config.yaml` with `fresh_max`, `moderate_max`, and
   `replacement_limit_um` (Rule R4: replacement_limit_um == moderate_max).
4. Saves `reports/figures/wear_curves.png` and `reports/figures/steady_cut_detection.png`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from toolwear.config import REPO_ROOT, load_config, resolve_path, validate_config_consistency  # noqa: E402
from toolwear.io_phm2010 import discover_cutter_files, load_cut_csv, load_wear_table  # noqa: E402
from toolwear.labels import summarize_class_counts  # noqa: E402
from toolwear.segmentation import segment_and_window_cut  # noqa: E402
from toolwear.synthetic import generate_synthetic_wear_table  # noqa: E402


def recommend_thresholds(
    wear_by_cutter: dict[str, pd.DataFrame],
    min_pooled_fraction: float = 0.15,
) -> tuple[float, float, str]:
    """Recommend clean thresholds from pooled wear that keep all 3 classes in every cutter.

    Searches clean 5-um-step thresholds near the pooled 33rd and 67th percentiles,
    preferring boundaries that keep every cutter populated in all 3 classes and
    maximize class balance across cutters.
    """
    pooled = pd.concat([df["wear_um"] for df in wear_by_cutter.values()], ignore_index=True)
    q33 = float(pooled.quantile(1.0 / 3.0))
    q67 = float(pooled.quantile(2.0 / 3.0))

    # Bound moderate_max below the lowest cutter maximum so even c1 (~165 um) has worn cuts.
    min_cutter_max = min(float(df["wear_um"].max()) for df in wear_by_cutter.values())
    max_cutter_min = max(float(df["wear_um"].min()) for df in wear_by_cutter.values())

    low_grid = np.arange(max(40.0, np.floor(max_cutter_min / 5.0) * 5.0 + 10.0), np.ceil(q67 / 5.0) * 5.0, 5.0)
    high_grid = np.arange(np.floor(q33 / 5.0) * 5.0 + 15.0, np.floor(min_cutter_max / 5.0) * 5.0, 5.0)

    best_score = -1.0
    best_pair: tuple[float, float] | None = None

    for fresh_max in low_grid:
        for moderate_max in high_grid:
            if moderate_max - fresh_max < 20.0:
                continue
            pf = float((pooled <= fresh_max).mean())
            pm = float(((pooled > fresh_max) & (pooled <= moderate_max)).mean())
            pw = float((pooled > moderate_max).mean())
            if min(pf, pm, pw) < min_pooled_fraction:
                continue

            per_cutter_min_frac = 1.0
            for df in wear_by_cutter.values():
                vals = df["wear_um"]
                cf = float((vals <= fresh_max).mean())
                cm = float(((vals > fresh_max) & (vals <= moderate_max)).mean())
                cw = float((vals > moderate_max).mean())
                per_cutter_min_frac = min(per_cutter_min_frac, cf, cm, cw)

            if per_cutter_min_frac <= 0.0:
                continue

            # Favor balanced pooled tertiles plus strong worst-case cutter representation.
            balance_penalty = abs(pf - 1.0 / 3.0) + abs(pm - 1.0 / 3.0) + abs(pw - 1.0 / 3.0)
            score = per_cutter_min_frac - 0.35 * balance_penalty
            if score > best_score:
                best_score = score
                best_pair = (float(fresh_max), float(moderate_max))

    if best_pair is None:
        fresh_max = round(q33, 1)
        moderate_max = round(min(q67, min_cutter_max - 10.0), 1)
        reason = (
            f"Fallback pooled quantiles q33={q33:.2f}, q67={q67:.2f} capped below "
            f"lowest cutter max ({min_cutter_max:.2f} um)."
        )
        return fresh_max, moderate_max, reason

    fresh_max, moderate_max = best_pair
    reason = (
        f"Pooled tertiles are q33={q33:.2f} um and q67={q67:.2f} um (lowest cutter max is "
        f"{min_cutter_max:.2f} um for c1). Choosing fresh<={fresh_max:.1f} um and "
        f"moderate<={moderate_max:.1f} um gives >=15% pooled per class and guarantees all 3 "
        f"classes appear in every cutter (c1, c4, c6) for LOCO folds."
    )
    return fresh_max, moderate_max, reason


def update_config_thresholds(
    config_path: Path,
    fresh_max: float,
    moderate_max: float,
    reason: str,
) -> None:
    """Write selected thresholds and explanatory comment into config/config.yaml."""
    text = config_path.read_text(encoding="utf-8")
    new_labels_block = (
        "labels:\n"
        '  classes: ["fresh", "moderate", "worn"]\n'
        f"  # Data-driven boundaries chosen by scripts/inspect_wear.py: {reason}\n"
        "  thresholds_um:\n"
        f"    fresh_max: {fresh_max:.1f}\n"
        f"    moderate_max: {moderate_max:.1f}\n"
        "  # Rule R4: replacement_limit_um must always equal moderate_max (start of worn class).\n"
        f"  replacement_limit_um: {moderate_max:.1f}"
    )
    pattern = re.compile(
        r"labels:\n(?:  .*\n)*?  replacement_limit_um: .*",
        flags=re.MULTILINE,
    )
    if not pattern.search(text):
        raise ValueError(f"Could not locate labels block inside {config_path}")
    updated = pattern.sub(new_labels_block, text, count=1)
    config_path.write_text(updated, encoding="utf-8")


def plot_wear_curves(
    wear_by_cutter: dict[str, pd.DataFrame],
    fresh_max: float,
    moderate_max: float,
    out_path: Path,
    data_source: str,
) -> None:
    """Save per-cutter flank wear curves with fresh/moderate/worn threshold bands."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)

    max_y = max(float(df["wear_um"].max()) for df in wear_by_cutter.values()) * 1.08
    ax.axhspan(0, fresh_max, color="#34d399", alpha=0.10, label=f"Fresh (<= {fresh_max:.0f} um)")
    ax.axhspan(fresh_max, moderate_max, color="#ffb224", alpha=0.10, label=f"Moderate ({fresh_max:.0f}-{moderate_max:.0f} um)")
    ax.axhspan(moderate_max, max_y, color="#ff4d5e", alpha=0.10, label=f"Worn / Replace (> {moderate_max:.0f} um)")

    colors = {"c1": "#22d3c5", "c4": "#ffb224", "c6": "#ff7a1a"}
    for cutter, df in wear_by_cutter.items():
        ax.plot(
            df["cut"],
            df["wear_um"],
            linewidth=2.0,
            color=colors.get(cutter, "#e8edf5"),
            label=f"{cutter} (max={df['wear_um'].max():.1f} um)",
        )

    ax.axhline(fresh_max, color="#10b981", linestyle="--", linewidth=1.2)
    ax.axhline(moderate_max, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Replacement limit = {moderate_max:.0f} um")

    ax.set_title(f"PHM2010 Flank Wear Curves & Class Boundaries (source: {data_source})")
    ax.set_xlabel("Cut Number (1 to 315)")
    ax.set_ylabel("Mean Flute Wear (um)")
    ax.set_xlim(1, max(int(df["cut"].max()) for df in wear_by_cutter.values()))
    ax.set_ylim(0, max_y)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_steady_cut_detections(
    raw_dir: Path,
    cfg: dict,
    out_path: Path,
) -> None:
    """Plot 3 sample real cuts showing rolling force RMS, steady span, and 8 windows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = [("c1", 0), ("c4", 149), ("c6", 314)]  # cuts 1, 150, 315
    fig, axes = plt.subplots(len(samples), 1, figsize=(11, 8.5), dpi=150, sharex=False)

    sr = float(cfg["data"]["sampling_rate_hz"])
    roll_win = int(cfg["segmentation"]["rolling_rms_window_samples"])

    for ax, (cutter, cut_idx) in zip(axes, samples):
        discovery = discover_cutter_files(raw_dir, cutter)
        cut_path = discovery.cut_files[cut_idx]
        signal = load_cut_csv(cut_path)
        _, seg, spans = segment_and_window_cut(signal, cfg)

        force_mag = np.sqrt(np.sum(signal[:, :3].astype(np.float64) ** 2, axis=1))
        step = max(1, len(force_mag) // 4000)
        t_sig = np.arange(0, len(force_mag), step) / sr
        ax.plot(t_sig, force_mag[::step], color="#64748b", alpha=0.45, linewidth=0.7, label="Force magnitude |F| (N)")

        rms_step = max(1, len(seg.rolling_rms) // 4000)
        t_rms = (np.arange(0, len(seg.rolling_rms), rms_step) + roll_win // 2) / sr
        ax.plot(t_rms, seg.rolling_rms[::rms_step], color="#22d3c5", linewidth=1.4, label="Rolling force RMS")
        ax.axhline(seg.threshold, color="#ffb224", linestyle="--", linewidth=1.1, label=f"Threshold ({seg.threshold:.2f})")

        ax.axvspan(seg.start_idx / sr, seg.end_idx / sr, color="#34d399", alpha=0.08, label="Detected steady cut")
        ax.axvspan(seg.inner_start_idx / sr, seg.inner_end_idx / sr, color="#34d399", alpha=0.16, label="Inner steady (10% margins skipped)")
        for idx, (w_s, w_e) in enumerate(spans):
            ax.axvspan(w_s / sr, w_e / sr, color="#ff7a1a", alpha=0.40, label="Kept windows" if idx == 0 else None)

        fb_note = " [FALLBACK]" if seg.used_fallback else ""
        ax.set_title(
            f"{cut_path.name} — steady [{seg.start_idx/sr:.2f}s, {seg.end_idx/sr:.2f}s], "
            f"inner [{seg.inner_start_idx/sr:.2f}s, {seg.inner_end_idx/sr:.2f}s], kept={len(spans)}{fb_note}"
        )
        ax.set_ylabel("Force (N)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=7.5, ncol=3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Steady-Cutting Detection & Window Extraction on PHM2010 Cuts", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Inspect wear curves, choose boundaries, update config.yaml, and save figures."""
    parser = argparse.ArgumentParser(description="Inspect PHM2010 wear and set class thresholds.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic fallback inspection.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    wear_mode = str(cfg["data"]["wear_target_mode"])
    labelled_cutters = list(cfg["data"]["labelled_cutters"])

    wear_by_cutter: dict[str, pd.DataFrame] = {}
    data_source = "phm2010"

    if not args.synthetic:
        for cutter in labelled_cutters:
            disc = discover_cutter_files(raw_dir, cutter)
            if disc.wear_file is not None and not disc.errors:
                wear_by_cutter[cutter] = load_wear_table(disc.wear_file, mode=wear_mode)

    if len(wear_by_cutter) != len(labelled_cutters):
        data_source = "synthetic"
        print("[WARNING] Real PHM2010 wear files incomplete/missing; using SYNTHETIC fallback (Rule R2).")
        wear_by_cutter = {
            cutter: generate_synthetic_wear_table(cutter, n_cuts=315, mode=wear_mode, seed=42 + idx)
            for idx, cutter in enumerate(labelled_cutters)
        }

    print(f"Wear Inspection (data_source={data_source}, wear_target_mode={wear_mode})")
    print("-" * 76)
    for cutter, df in wear_by_cutter.items():
        print(
            f"{cutter}: mean_flute min={df['wear_mean_um'].min():6.2f}, "
            f"median={df['wear_mean_um'].median():6.2f}, max={df['wear_mean_um'].max():6.2f} um | "
            f"max_flute max={df['wear_max_um'].max():6.2f} um"
        )

    fresh_max, moderate_max, reason = recommend_thresholds(wear_by_cutter)
    print("-" * 76)
    print(f"Recommended thresholds: fresh <= {fresh_max:.1f} um | moderate <= {moderate_max:.1f} um | worn > {moderate_max:.1f} um")
    print(f"Reasoning: {reason}")

    if not args.synthetic:
        update_config_thresholds(args.config, fresh_max, moderate_max, reason)
        cfg = load_config(args.config)
    else:
        cfg["labels"]["thresholds_um"]["fresh_max"] = fresh_max
        cfg["labels"]["thresholds_um"]["moderate_max"] = moderate_max
        cfg["labels"]["replacement_limit_um"] = moderate_max

    validate_config_consistency(cfg)
    summary_df = summarize_class_counts(wear_by_cutter, cfg)
    print("\nPer-cutter class distribution:")
    print(summary_df.to_string(index=False))

    wear_fig_path = reports_dir / "figures" / "wear_curves.png"
    plot_wear_curves(wear_by_cutter, fresh_max, moderate_max, wear_fig_path, data_source)
    print(f"\nSaved wear curves figure: {wear_fig_path}")

    if data_source == "phm2010":
        det_fig_path = reports_dir / "figures" / "steady_cut_detection.png"
        plot_steady_cut_detections(raw_dir, cfg, det_fig_path)
        print(f"Saved steady-cut detection figure: {det_fig_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
