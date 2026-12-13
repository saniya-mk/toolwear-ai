"""Extract raw PHM2010 features for all 6 cutters and generate the Phase 2 QA report.

Outputs:
- Config-hashed raw Parquet caches in `data/processed/` (labelled and unlabelled separate)
- `reports/results/feature_qa.json` and `reports/results/feature_qa.md`
- Three feature-vs-wear plots in `reports/figures/`:
  - `features_vs_wear_1_force.png`
  - `features_vs_wear_2_vibration.png`
  - `features_vs_wear_3_ae_fft.png`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from toolwear.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from toolwear.features import build_or_load_feature_caches, get_feature_names  # noqa: E402


def compute_baseline_shift_first30(
    labelled_df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare feature baselines across c1, c4, c6 using only each cutter's first 30 cuts."""
    first30 = labelled_df[labelled_df["cut_id"] <= 30].copy()
    cutters = sorted(first30["cutter"].unique().tolist())

    per_cutter_means = first30.groupby("cutter")[feature_names].mean()
    pooled_std = first30[feature_names].std().replace(0.0, np.nan)

    rows: list[dict[str, Any]] = []
    for fname in feature_names:
        means_by_c = {c: float(per_cutter_means.loc[c, fname]) for c in cutters}
        vals = np.array(list(means_by_c.values()), dtype=np.float64)
        span = float(np.max(vals) - np.min(vals))
        pstd = float(pooled_std[fname]) if pd.notna(pooled_std[fname]) else 0.0
        grand_abs_mean = float(np.mean(np.abs(vals)))
        shift_in_sd = (span / pstd) if pstd > 1e-12 else 0.0
        rel_diff_pct = (100.0 * span / grand_abs_mean) if grand_abs_mean > 1e-12 else 0.0
        rows.append(
            {
                "feature": fname,
                **{f"{c}_first30_mean": round(means_by_c[c], 6) for c in cutters},
                "span_across_cutters": round(span, 6),
                "pooled_first30_std": round(pstd, 6),
                "baseline_shift_sd": round(shift_in_sd, 3),
                "relative_span_pct": round(rel_diff_pct, 2),
            }
        )

    shift_df = pd.DataFrame(rows).sort_values("baseline_shift_sd", ascending=False).reset_index(drop=True)
    summary = {
        "cut_range": "1..30",
        "cutters_compared": cutters,
        "rows_in_first30": int(len(first30)),
        "median_baseline_shift_sd": round(float(shift_df["baseline_shift_sd"].median()), 3),
        "mean_baseline_shift_sd": round(float(shift_df["baseline_shift_sd"].mean()), 3),
        "max_baseline_shift_sd": round(float(shift_df["baseline_shift_sd"].max()), 3),
        "features_above_1_sd": int((shift_df["baseline_shift_sd"] > 1.0).sum()),
        "features_above_2_sd": int((shift_df["baseline_shift_sd"] > 2.0).sum()),
    }
    return summary, shift_df


def _plot_two_features_vs_wear(
    cut_df: pd.DataFrame,
    feat_pairs: list[tuple[str, str]],
    title: str,
    out_path: Path,
    data_source: str,
) -> None:
    """Plot two cut-median features against ground-truth flank wear across c1, c4, c6."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    colors = {"c1": "#22d3c5", "c4": "#ffb224", "c6": "#ff7a1a"}

    for ax, (fname, ylabel) in zip(axes, feat_pairs):
        for cutter in sorted(cut_df["cutter"].unique()):
            sub = cut_df[cut_df["cutter"] == cutter].sort_values("wear_um")
            ax.scatter(
                sub["wear_um"],
                sub[fname],
                s=14,
                alpha=0.72,
                color=colors.get(cutter, "#e8edf5"),
                label=cutter,
            )
        corr_r = float(cut_df["wear_um"].corr(cut_df[fname]))
        ax.set_title(f"{fname} (Pearson r = {corr_r:+.3f})")
        ax.set_xlabel("Measured Mean Flank Wear (um)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(f"{title} (source: {data_source})", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_feature_qa(
    cfg: dict[str, Any],
    force_recompute: bool = False,
    force_synthetic: bool = False,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run extraction/cache load, compute QA metrics, and save reports + 3 plots."""
    t0 = time.perf_counter()
    cache = build_or_load_feature_caches(
        cfg,
        force_recompute=force_recompute,
        force_synthetic=force_synthetic,
        n_jobs=n_jobs,
        include_unlabelled=True,
    )
    elapsed_s = time.perf_counter() - t0

    labelled_df: pd.DataFrame = cache["labelled_df"]
    unlabelled_df: pd.DataFrame | None = cache["unlabelled_df"]
    meta: dict[str, Any] = cache["meta"]
    feature_names = get_feature_names(cfg)
    data_source = str(meta["data_source"])

    # NaN / Inf / constant checks on raw features (never normalised).
    lbl_x = labelled_df[feature_names]
    lbl_nan = int(lbl_x.isna().sum().sum())
    lbl_inf = int(np.isinf(lbl_x.to_numpy(dtype=np.float64)).sum())
    lbl_std = lbl_x.std()
    lbl_const = sorted(lbl_std[lbl_std <= 1e-12].index.tolist())

    unl_nan = unl_inf = 0
    unl_const: list[str] = []
    if unlabelled_df is not None and not unlabelled_df.empty:
        unl_x = unlabelled_df[feature_names]
        unl_nan = int(unl_x.isna().sum().sum())
        unl_inf = int(np.isinf(unl_x.to_numpy(dtype=np.float64)).sum())
        unl_std = unl_x.std()
        unl_const = sorted(unl_std[unl_std <= 1e-12].index.tolist())

    # Per-channel RMS distributions (mean & std across labelled windows).
    channel_dist: dict[str, dict[str, float]] = {}
    for ch in cfg["data"]["channels"]:
        col = f"{ch}_rms"
        vals = labelled_df[col]
        channel_dist[ch] = {
            "rms_mean": round(float(vals.mean()), 5),
            "rms_std": round(float(vals.std()), 5),
            "rms_min": round(float(vals.min()), 5),
            "rms_max": round(float(vals.max()), 5),
        }

    # Top correlations with wear_um across labelled windows.
    corr_rows = []
    for fname in feature_names:
        pearson_r = float(labelled_df["wear_um"].corr(labelled_df[fname], method="pearson"))
        spearman_rho = float(labelled_df["wear_um"].corr(labelled_df[fname], method="spearman"))
        corr_rows.append(
            {
                "feature": fname,
                "pearson_r": round(pearson_r, 4),
                "spearman_rho": round(spearman_rho, 4),
                "abs_spearman": round(abs(spearman_rho), 4),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values("abs_spearman", ascending=False).reset_index(drop=True)

    # First-30-cuts baseline comparison across c1, c4, c6.
    baseline_summary, baseline_df = compute_baseline_shift_first30(labelled_df, feature_names)

    # Cut-level medians for clean visualization across c1, c4, c6.
    cut_medians = (
        labelled_df[["cutter", "cut_id", "wear_um"] + feature_names]
        .copy()
        .groupby(["cutter", "cut_id"], as_index=False)
        .median()
    )
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    fig_dir = reports_dir / "figures"
    res_dir = reports_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    def _best_for_prefix(prefixes: tuple[str, ...], fallback_list: list[str]) -> list[str]:
        picked: list[str] = []
        for pref in prefixes:
            cand = corr_df[corr_df["feature"].str.startswith(pref)]
            if not cand.empty:
                picked.append(str(cand.iloc[0]["feature"]))
        return picked[:2] if len(picked) >= 2 else fallback_list[:2]

    force_pair = _best_for_prefix(("Fx_", "Fy_", "Fz_"), ["Fx_rms", "Fz_rms"])
    vib_pair = _best_for_prefix(("Vx_", "Vy_", "Vz_"), ["Vx_rms", "Vy_rms"])
    ae_best = _best_for_prefix(("AE_rms_rms", "AE_rms_mean", "AE_rms_"), ["AE_rms_rms"])
    fft_cand = corr_df[corr_df["feature"].str.contains("_fft_band_|_spectral_centroid")]
    fft_best = [str(fft_cand.iloc[0]["feature"])] if not fft_cand.empty else ["Fx_fft_band_1_log"]
    if fft_best[0] == ae_best[0] and len(fft_cand) > 1:
        fft_best = [str(fft_cand.iloc[1]["feature"])]
    ae_fft_pair = [ae_best[0], fft_best[0]]

    plot_paths = [
        fig_dir / "features_vs_wear_1_force.png",
        fig_dir / "features_vs_wear_2_vibration.png",
        fig_dir / "features_vs_wear_3_ae_fft.png",
    ]
    _plot_two_features_vs_wear(
        cut_medians,
        [(f, f"{f} (cut median)") for f in force_pair],
        "Force Features vs. Flank Wear",
        plot_paths[0],
        data_source,
    )
    _plot_two_features_vs_wear(
        cut_medians,
        [(f, f"{f} (cut median)") for f in vib_pair],
        "Vibration Features vs. Flank Wear",
        plot_paths[1],
        data_source,
    )
    _plot_two_features_vs_wear(
        cut_medians,
        [(f, f"{f} (cut median)") for f in ae_fft_pair],
        "Acoustic Emission & FFT Features vs. Flank Wear",
        plot_paths[2],
        data_source,
    )

    qa_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "feature_hash": cache["feature_hash"],
        "cache_hit": bool(cache["cache_hit"]),
        "elapsed_s": round(elapsed_s, 2),
        "normalised": False,
        "feature_count_per_window": len(feature_names),
        "labelled_cache": str(cache["labelled_path"]),
        "unlabelled_cache": str(cache["unlabelled_path"]),
        "labelled_shape": list(labelled_df.shape),
        "unlabelled_shape": list(unlabelled_df.shape) if unlabelled_df is not None else None,
        "nan_count_labelled": lbl_nan,
        "inf_count_labelled": lbl_inf,
        "constant_features_labelled": lbl_const,
        "nan_count_unlabelled": unl_nan,
        "inf_count_unlabelled": unl_inf,
        "constant_features_unlabelled": unl_const,
        "cutter_window_stats": meta["cutter_window_stats"],
        "channel_rms_distributions": channel_dist,
        "top_15_wear_correlations": corr_df.head(15).to_dict(orient="records"),
        "first_30_cuts_baseline_summary": baseline_summary,
        "top_10_first30_baseline_shifts": baseline_df.head(10).to_dict(orient="records"),
        "key_sensor_first30_baselines": baseline_df[
            baseline_df["feature"].isin(["Fx_rms", "Fy_rms", "Fz_rms", "Vx_rms", "Vy_rms", "Vz_rms", "AE_rms_rms"])
        ].to_dict(orient="records"),
        "plots": [str(p) for p in plot_paths],
    }
    qa_json_path = res_dir / "feature_qa.json"
    qa_json_path.write_text(json.dumps(qa_payload, indent=2), encoding="utf-8")

    # Save readable markdown QA summary.
    lines = [
        "# Feature Extraction & QA Report",
        "",
        f"- **Data source:** `{data_source}`",
        f"- **Feature config hash:** `{cache['feature_hash']}` (`cache_hit={cache['cache_hit']}`, elapsed `{elapsed_s:.2f}s`)",
        f"- **Raw features only (normalised=False):** `{len(feature_names)}` features per window",
        f"- **Labelled cache (`c1`, `c4`, `c6`):** `{labelled_df.shape}` -> `{cache['labelled_path']}`",
        f"- **Unlabelled demo cache (`c2`, `c3`, `c5`):** `{unlabelled_df.shape if unlabelled_df is not None else None}` -> `{cache['unlabelled_path']}`",
        f"- **Quality checks:** NaN=`{lbl_nan}/{unl_nan}`, Inf=`{lbl_inf}/{unl_inf}`, Constant features=`{len(lbl_const)}/{len(unl_const)}`",
        "",
        "## Per-Cutter Window Extraction & Drop Log",
        "",
        "| Cutter | Labelled | Source | Cuts | Fallbacks | Candidate | Kept | Dropped (Low RMS) | Dropped (Spike) | Dropped Total |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in meta["cutter_window_stats"]:
        lines.append(
            f"| {s['cutter']} | {s['labelled']} | {s['data_source']} | {s['cuts_processed']} | "
            f"{s['fallback_cuts']} | {s['candidate_windows']} | {s['kept_windows']} | "
            f"{s['dropped_low_rms']} | {s['dropped_spike']} | {s['dropped_total']} |"
        )

    lines.extend(
        [
            "",
            "## Cutter-to-Cutter Baseline Difference (First 30 Cuts Only: `c1`, `c4`, `c6`)",
            "",
            f"- Median across-cutter shift across all {len(feature_names)} features: **`{baseline_summary['median_baseline_shift_sd']} SD`**",
            f"- Mean across-cutter shift: **`{baseline_summary['mean_baseline_shift_sd']} SD`** (max **`{baseline_summary['max_baseline_shift_sd']} SD`**)",
            f"- Features shifting by > 1 SD across fresh cutters: **`{baseline_summary['features_above_1_sd']}/{len(feature_names)}`** (> 2 SD: **`{baseline_summary['features_above_2_sd']}/{len(feature_names)}`**)",
            "",
            "| Feature | c1 (1..30) | c4 (1..30) | c6 (1..30) | Pooled SD | Shift (SD) | Span (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in qa_payload["key_sensor_first30_baselines"]:
        lines.append(
            f"| {row['feature']} | {row['c1_first30_mean']:.4f} | {row['c4_first30_mean']:.4f} | "
            f"{row['c6_first30_mean']:.4f} | {row['pooled_first30_std']:.4f} | "
            f"{row['baseline_shift_sd']:.3f} | {row['relative_span_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Top 15 Features Correlated With Flank Wear",
            "",
            "| Feature | Pearson r | Spearman rho |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in qa_payload["top_15_wear_correlations"]:
        lines.append(f"| {row['feature']} | {row['pearson_r']:+.4f} | {row['spearman_rho']:+.4f} |")

    qa_md_path = res_dir / "feature_qa.md"
    qa_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    qa_payload["qa_json_path"] = str(qa_json_path)
    qa_payload["qa_md_path"] = str(qa_md_path)
    return qa_payload


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Phase 2 feature extraction and QA."""
    parser = argparse.ArgumentParser(description="Extract raw features and run QA report.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config.yaml")
    parser.add_argument("--force", action="store_true", help="Recompute even if cache exists.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic fallback.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="joblib parallel workers.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    qa = run_feature_qa(
        cfg,
        force_recompute=args.force,
        force_synthetic=args.synthetic,
        n_jobs=args.n_jobs,
    )

    print(f"Feature extraction complete (source={qa['data_source']}, hash={qa['feature_hash']}, cache_hit={qa['cache_hit']}, elapsed={qa['elapsed_s']}s)")
    print(f"Features per window: {qa['feature_count_per_window']} (normalised={qa['normalised']})")
    print(f"Labelled shape   : {qa['labelled_shape']} -> {qa['labelled_cache']}")
    print(f"Unlabelled shape : {qa['unlabelled_shape']} -> {qa['unlabelled_cache']}")
    print(f"NaN/Inf/Const    : labelled=({qa['nan_count_labelled']},{qa['inf_count_labelled']},{len(qa['constant_features_labelled'])}), unlabelled=({qa['nan_count_unlabelled']},{qa['inf_count_unlabelled']},{len(qa['constant_features_unlabelled'])})")
    print("\nPer-cutter window drops:")
    for s in qa["cutter_window_stats"]:
        print(
            f"  {s['cutter']} ({s['data_source']}): cuts={s['cuts_processed']}, fallbacks={s['fallback_cuts']}, "
            f"kept={s['kept_windows']}/{s['candidate_windows']}, dropped_total={s['dropped_total']} "
            f"(low_rms={s['dropped_low_rms']}, spike={s['dropped_spike']})"
        )
    print("\nFirst-30-cuts baseline comparison (c1, c4, c6):")
    print(" ", qa["first_30_cuts_baseline_summary"])
    for row in qa["key_sensor_first30_baselines"]:
        print(
            f"  {row['feature']:12s}: c1={row['c1_first30_mean']:8.4f}, c4={row['c4_first30_mean']:8.4f}, "
            f"c6={row['c6_first30_mean']:8.4f} | shift={row['baseline_shift_sd']:.2f} SD ({row['relative_span_pct']:.1f}% span)"
        )
    print("\nTop 10 wear-correlated features:")
    for row in qa["top_15_wear_correlations"][:10]:
        print(f"  {row['feature']:28s}: r={row['pearson_r']:+.4f}, rho={row['spearman_rho']:+.4f}")
    print(f"\nSaved QA JSON: {qa['qa_json_path']}")
    print(f"Saved QA MD  : {qa['qa_md_path']}")
    for p in qa["plots"]:
        print(f"Saved plot   : {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
