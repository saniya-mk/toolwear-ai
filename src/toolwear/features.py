"""Time-domain and FFT frequency-domain feature extraction with disk caching.

Computes 19 documented features per sensor channel (7 channels -> 133 features
per window) using NumPy and SciPy only. Extracts features per cut in parallel
using joblib with deterministic ordering, stores raw (unnormalised) features,
and caches labelled (`c1`, `c4`, `c6`) and unlabelled (`c2`, `c3`, `c5`)
matrices separately in `data/processed/` keyed by a hash of the feature config.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from toolwear.config import classify_wear_um, get_feature_config_hash, resolve_path
from toolwear.io_phm2010 import (
    CHANNEL_NAMES,
    discover_cutter_files,
    extract_cut_id,
    load_cut_csv,
    load_wear_table,
)
from toolwear.segmentation import segment_and_window_cut
from toolwear.synthetic import generate_synthetic_cutter

CHANNEL_UNITS = {
    "Fx": "N",
    "Fy": "N",
    "Fz": "N",
    "Vx": "g",
    "Vy": "g",
    "Vz": "g",
    "AE_rms": "V",
}

TIME_FEATURE_NAMES = (
    "rms",
    "mean",
    "std",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "zero_crossing_rate",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing one engineered feature column."""

    name: str
    channel: str
    domain: str
    unit: str
    description: str


def get_feature_specs(cfg: dict[str, Any]) -> list[FeatureSpec]:
    """Return ordered feature specifications and units matching `extract_window_features`."""
    channels = list(cfg["data"]["channels"])
    n_bands = int(cfg["features"]["fft_bands"])
    nyquist = float(cfg["data"]["sampling_rate_hz"]) / 2.0
    band_width = nyquist / float(n_bands)

    specs: list[FeatureSpec] = []
    for ch in channels:
        unit = CHANNEL_UNITS.get(ch, "unit")
        specs.extend(
            [
                FeatureSpec(f"{ch}_rms", ch, "time", unit, f"{ch} root mean square"),
                FeatureSpec(f"{ch}_mean", ch, "time", unit, f"{ch} arithmetic mean"),
                FeatureSpec(f"{ch}_std", ch, "time", unit, f"{ch} standard deviation"),
                FeatureSpec(f"{ch}_peak", ch, "time", unit, f"{ch} maximum absolute amplitude"),
                FeatureSpec(f"{ch}_peak_to_peak", ch, "time", unit, f"{ch} max minus min amplitude"),
                FeatureSpec(f"{ch}_crest_factor", ch, "time", "ratio", f"{ch} peak divided by RMS"),
                FeatureSpec(f"{ch}_kurtosis", ch, "time", "dimensionless", f"{ch} Pearson kurtosis (Gaussian = 3.0)"),
                FeatureSpec(f"{ch}_skewness", ch, "time", "dimensionless", f"{ch} sample skewness"),
                FeatureSpec(
                    f"{ch}_zero_crossing_rate",
                    ch,
                    "time",
                    "ratio",
                    f"{ch} mean-centered sign-change rate per sample pair",
                ),
            ]
        )
        for b in range(n_bands):
            lo_hz = b * band_width
            hi_hz = (b + 1) * band_width
            specs.append(
                FeatureSpec(
                    f"{ch}_fft_band_{b + 1}_log",
                    ch,
                    "frequency",
                    "log10(power)",
                    f"{ch} log10 AC FFT band energy [{lo_hz:.0f}-{hi_hz:.0f} Hz]",
                )
            )
        specs.extend(
            [
                FeatureSpec(f"{ch}_spectral_centroid", ch, "frequency", "Hz", f"{ch} AC spectral centroid"),
                FeatureSpec(f"{ch}_dominant_frequency", ch, "frequency", "Hz", f"{ch} AC dominant FFT frequency"),
            ]
        )
    return specs


def get_feature_names(cfg: dict[str, Any]) -> list[str]:
    """Return ordered list of engineered feature column names."""
    return [spec.name for spec in get_feature_specs(cfg)]


def extract_channel_features(
    signal_1d: np.ndarray,
    sampling_rate_hz: float,
    fft_bands: int = 8,
) -> np.ndarray:
    """Compute 9 time-domain and (fft_bands + 2) frequency-domain features for 1 channel."""
    x = np.asarray(signal_1d, dtype=np.float64)
    n = x.size
    if n < 2:
        raise ValueError(f"Window length must be >= 2 samples, got {n}")

    rms = float(np.sqrt(np.mean(x ** 2)))
    mean = float(np.mean(x))
    std = float(np.std(x))
    peak = float(np.max(np.abs(x)))
    p2p = float(np.max(x) - np.min(x))
    crest = float(peak / rms) if rms > 1e-12 else 0.0

    # Guard strictly constant signals so kurtosis/skewness never emit NaN.
    if std > 1e-12:
        kurt = float(stats.kurtosis(x, fisher=False, bias=True))
        skew = float(stats.skew(x, bias=True))
    else:
        kurt = 3.0
        skew = 0.0

    # Demean before ZCR and FFT so DC offsets (e.g., AE_rms > 0) do not mask AC content.
    x_ac = x - mean
    zcr = float(np.mean((x_ac[:-1] * x_ac[1:]) < 0.0)) if std > 1e-12 else 0.0

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sampling_rate_hz))
    fft_mag = np.abs(np.fft.rfft(x_ac))
    # Drop DC bin (index 0) for AC spectral features.
    ac_freqs = freqs[1:]
    ac_power = (fft_mag[1:] ** 2) / float(n ** 2)

    nyquist = float(sampling_rate_hz) / 2.0
    band_edges = np.linspace(0.0, nyquist, num=fft_bands + 1)
    band_energies_log = np.empty(fft_bands, dtype=np.float64)
    for b in range(fft_bands):
        lo, hi = band_edges[b], band_edges[b + 1]
        if b == 0:
            mask = (ac_freqs > lo) & (ac_freqs <= hi)
        else:
            mask = (ac_freqs > lo) & (ac_freqs <= hi)
        energy = float(np.sum(ac_power[mask]))
        band_energies_log[b] = float(np.log10(energy + 1e-12))

    total_ac_power = float(np.sum(ac_power))
    if total_ac_power > 1e-24 and ac_freqs.size > 0:
        spectral_centroid = float(np.sum(ac_freqs * ac_power) / total_ac_power)
        dominant_frequency = float(ac_freqs[int(np.argmax(ac_power))])
    else:
        spectral_centroid = 0.0
        dominant_frequency = 0.0

    return np.concatenate(
        (
            np.array([rms, mean, std, peak, p2p, crest, kurt, skew, zcr], dtype=np.float64),
            band_energies_log,
            np.array([spectral_centroid, dominant_frequency], dtype=np.float64),
        )
    )


def extract_window_features(window: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute concatenated raw features across all channels for one `(samples, channels)` window."""
    sr = float(cfg["data"]["sampling_rate_hz"])
    n_bands = int(cfg["features"]["fft_bands"])
    expected_ch = len(cfg["data"]["channels"])
    if window.ndim != 2 or window.shape[1] != expected_ch:
        raise ValueError(f"Expected window shape (N, {expected_ch}), got {window.shape}")

    per_channel = [
        extract_channel_features(window[:, ch_idx], sampling_rate_hz=sr, fft_bands=n_bands)
        for ch_idx in range(expected_ch)
    ]
    return np.concatenate(per_channel)


def extract_windows_batch(windows: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Extract raw feature matrix `(n_windows, n_features)` for a 3D window batch."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows array, got shape {windows.shape}")
    if windows.shape[0] == 0:
        return np.empty((0, len(get_feature_names(cfg))), dtype=np.float64)
    return np.vstack([extract_window_features(windows[i], cfg) for i in range(windows.shape[0])])


def _process_single_cut_file(
    cutter: str,
    cut_path: Path,
    wear_entry: dict[str, float] | None,
    cfg: dict[str, Any],
    data_source: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, segment, filter, and featurize one cut CSV (safe for joblib workers)."""
    cut_id = extract_cut_id(cut_path)
    signal = load_cut_csv(cut_path, expected_channels=len(cfg["data"]["channels"]))
    windows, seg, _, stats = segment_and_window_cut(signal, cfg, return_stats=True)
    feat_names = get_feature_names(cfg)
    feat_matrix = extract_windows_batch(windows, cfg)

    rows: list[dict[str, Any]] = []
    for win_idx in range(feat_matrix.shape[0]):
        row: dict[str, Any] = {
            "cutter": cutter,
            "cut_id": cut_id,
            "window_idx": win_idx,
            "labelled": wear_entry is not None,
            "data_source": data_source,
        }
        if wear_entry is not None:
            decision = classify_wear_um(wear_entry["wear_um"], cfg)
            row.update(
                {
                    "wear_um": wear_entry["wear_um"],
                    "wear_mean_um": wear_entry["wear_mean_um"],
                    "wear_max_um": wear_entry["wear_max_um"],
                    "flute_1": wear_entry["flute_1"],
                    "flute_2": wear_entry["flute_2"],
                    "flute_3": wear_entry["flute_3"],
                    "wear_class": decision.wear_class,
                    "alert_status": decision.alert_status,
                }
            )
        for col_i, fname in enumerate(feat_names):
            row[fname] = float(feat_matrix[win_idx, col_i])
        rows.append(row)

    cut_log = {
        "cutter": cutter,
        "cut_id": cut_id,
        "used_fallback": bool(seg.used_fallback),
        "candidate_windows": int(stats.candidate_windows),
        "kept_windows": int(stats.kept_windows),
        "dropped_low_rms": int(stats.dropped_low_rms),
        "dropped_spike": int(stats.dropped_spike),
        "dropped_total": int(stats.dropped_total),
    }
    return rows, cut_log


def _extract_cutter_dataframe(
    raw_dir: Path,
    cutter: str,
    labelled: bool,
    cfg: dict[str, Any],
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract raw feature DataFrame and drop statistics for one real PHM2010 cutter."""
    discovery = discover_cutter_files(
        raw_dir, cutter, require_wear_for_labelled=labelled
    )
    if discovery.errors:
        raise ValueError(f"Discovery failed for {cutter}: " + "; ".join(discovery.errors))

    wear_lookup: dict[int, dict[str, float]] = {}
    if labelled and discovery.wear_file is not None:
        wear_df = load_wear_table(
            discovery.wear_file, mode=str(cfg["data"]["wear_target_mode"])
        )
        for row in wear_df.itertuples(index=False):
            wear_lookup[int(row.cut)] = {
                "wear_um": float(row.wear_um),
                "wear_mean_um": float(row.wear_mean_um),
                "wear_max_um": float(row.wear_max_um),
                "flute_1": float(row.flute_1),
                "flute_2": float(row.flute_2),
                "flute_3": float(row.flute_3),
            }

    data_source = "phm2010" if labelled else "phm2010_unlabelled"
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_process_single_cut_file)(
            cutter,
            cut_path,
            wear_lookup.get(extract_cut_id(cut_path)) if labelled else None,
            cfg,
            data_source,
        )
        for cut_path in discovery.cut_files
    )

    all_rows: list[dict[str, Any]] = []
    cut_logs: list[dict[str, Any]] = []
    for rows, cut_log in results:
        all_rows.extend(rows)
        cut_logs.append(cut_log)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(["cutter", "cut_id", "window_idx"]).reset_index(drop=True)

    cutter_stats = {
        "cutter": cutter,
        "labelled": labelled,
        "data_source": data_source,
        "cuts_processed": len(cut_logs),
        "fallback_cuts": int(sum(1 for c in cut_logs if c["used_fallback"])),
        "candidate_windows": int(sum(c["candidate_windows"] for c in cut_logs)),
        "kept_windows": int(sum(c["kept_windows"] for c in cut_logs)),
        "dropped_low_rms": int(sum(c["dropped_low_rms"] for c in cut_logs)),
        "dropped_spike": int(sum(c["dropped_spike"] for c in cut_logs)),
        "dropped_total": int(sum(c["dropped_total"] for c in cut_logs)),
    }
    return df, cutter_stats


def _extract_synthetic_dataframe(
    cutters: list[str],
    labelled: bool,
    cfg: dict[str, Any],
    n_cuts: int = 45,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate clearly tagged synthetic feature DataFrames when real data is absent."""
    all_rows: list[dict[str, Any]] = []
    cutter_stats: list[dict[str, Any]] = []
    feat_names = get_feature_names(cfg)
    sr = int(cfg["data"]["sampling_rate_hz"])
    wear_mode = str(cfg["data"]["wear_target_mode"])

    for idx, cutter in enumerate(cutters):
        syn = generate_synthetic_cutter(
            cutter=cutter,
            n_cuts=n_cuts,
            n_samples=60000,
            sampling_rate_hz=sr,
            labelled=labelled,
            mode=wear_mode,
            seed=int(cfg["project"]["random_state"]) + idx * 1000,
        )
        wear_map = {}
        if syn.wear_df is not None:
            for wrow in syn.wear_df.itertuples(index=False):
                wear_map[int(wrow.cut)] = {
                    "wear_um": float(wrow.wear_um),
                    "wear_mean_um": float(wrow.wear_mean_um),
                    "wear_max_um": float(wrow.wear_max_um),
                    "flute_1": float(wrow.flute_1),
                    "flute_2": float(wrow.flute_2),
                    "flute_3": float(wrow.flute_3),
                }

        cand_tot = kept_tot = drop_rms = drop_spk = fb_cuts = 0
        for cut_id, sig in sorted(syn.signals_by_cut.items()):
            windows, seg, _, stats = segment_and_window_cut(sig, cfg, return_stats=True)
            cand_tot += stats.candidate_windows
            kept_tot += stats.kept_windows
            drop_rms += stats.dropped_low_rms
            drop_spk += stats.dropped_spike
            fb_cuts += int(seg.used_fallback)

            feat_mat = extract_windows_batch(windows, cfg)
            wear_entry = wear_map.get(cut_id)
            for win_idx in range(feat_mat.shape[0]):
                row: dict[str, Any] = {
                    "cutter": cutter,
                    "cut_id": cut_id,
                    "window_idx": win_idx,
                    "labelled": labelled,
                    "data_source": "synthetic",
                }
                if wear_entry is not None:
                    dec = classify_wear_um(wear_entry["wear_um"], cfg)
                    row.update(
                        {
                            "wear_um": wear_entry["wear_um"],
                            "wear_mean_um": wear_entry["wear_mean_um"],
                            "wear_max_um": wear_entry["wear_max_um"],
                            "flute_1": wear_entry["flute_1"],
                            "flute_2": wear_entry["flute_2"],
                            "flute_3": wear_entry["flute_3"],
                            "wear_class": dec.wear_class,
                            "alert_status": dec.alert_status,
                        }
                    )
                for col_i, fname in enumerate(feat_names):
                    row[fname] = float(feat_mat[win_idx, col_i])
                all_rows.append(row)

        cutter_stats.append(
            {
                "cutter": cutter,
                "labelled": labelled,
                "data_source": "synthetic",
                "cuts_processed": n_cuts,
                "fallback_cuts": fb_cuts,
                "candidate_windows": cand_tot,
                "kept_windows": kept_tot,
                "dropped_low_rms": drop_rms,
                "dropped_spike": drop_spk,
                "dropped_total": drop_rms + drop_spk,
            }
        )

    df = pd.DataFrame(all_rows).sort_values(["cutter", "cut_id", "window_idx"]).reset_index(drop=True)
    return df, cutter_stats


def build_or_load_feature_caches(
    cfg: dict[str, Any],
    force_recompute: bool = False,
    force_synthetic: bool = False,
    n_jobs: int = -1,
    include_unlabelled: bool = True,
) -> dict[str, Any]:
    """Compute or load config-hashed raw feature caches for labelled and unlabelled cutters."""
    feat_hash = get_feature_config_hash(cfg)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])

    labelled_path = processed_dir / f"features_labelled_{feat_hash}.parquet"
    unlabelled_path = processed_dir / f"features_unlabelled_{feat_hash}.parquet"
    meta_path = processed_dir / f"feature_extraction_meta_{feat_hash}.json"

    cache_ready = (
        labelled_path.is_file()
        and meta_path.is_file()
        and (not include_unlabelled or unlabelled_path.is_file())
    )
    if cache_ready and not force_recompute and not force_synthetic:
        labelled_df = pd.read_parquet(labelled_path)
        unlabelled_df = pd.read_parquet(unlabelled_path) if include_unlabelled else None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "cache_hit": True,
            "feature_hash": feat_hash,
            "labelled_path": labelled_path,
            "unlabelled_path": unlabelled_path if include_unlabelled else None,
            "meta_path": meta_path,
            "labelled_df": labelled_df,
            "unlabelled_df": unlabelled_df,
            "meta": meta,
        }

    labelled_cutters = list(cfg["data"]["labelled_cutters"])
    unlabelled_cutters = list(cfg["data"]["unlabelled_cutters"])
    use_extra = bool(cfg["data"].get("use_extra_labelled_cutters", False))
    if use_extra:
        for c in list(unlabelled_cutters):
            disc = discover_cutter_files(raw_dir, c, require_wear_for_labelled=False)
            if disc.wear_file is not None:
                labelled_cutters.append(c)
                unlabelled_cutters.remove(c)

    real_ok = not force_synthetic and all(
        not discover_cutter_files(raw_dir, c, require_wear_for_labelled=True).errors
        for c in labelled_cutters
    )

    drop_logs: list[dict[str, Any]] = []
    if real_ok:
        data_source = "phm2010"
        labelled_parts = []
        for cutter in labelled_cutters:
            part_df, c_stats = _extract_cutter_dataframe(
                raw_dir, cutter, labelled=True, cfg=cfg, n_jobs=n_jobs
            )
            labelled_parts.append(part_df)
            drop_logs.append(c_stats)
        labelled_df = pd.concat(labelled_parts, ignore_index=True)

        unlabelled_df = None
        if include_unlabelled and unlabelled_cutters:
            unlabelled_parts = []
            for cutter in unlabelled_cutters:
                part_df, c_stats = _extract_cutter_dataframe(
                    raw_dir, cutter, labelled=False, cfg=cfg, n_jobs=n_jobs
                )
                unlabelled_parts.append(part_df)
                drop_logs.append(c_stats)
            unlabelled_df = pd.concat(unlabelled_parts, ignore_index=True)
    else:
        data_source = "synthetic"
        labelled_df, lbl_stats = _extract_synthetic_dataframe(
            labelled_cutters, labelled=True, cfg=cfg
        )
        drop_logs.extend(lbl_stats)
        unlabelled_df = None
        if include_unlabelled and unlabelled_cutters:
            unlabelled_df, unl_stats = _extract_synthetic_dataframe(
                unlabelled_cutters, labelled=False, cfg=cfg
            )
            drop_logs.extend(unl_stats)

    labelled_df.to_parquet(labelled_path, index=False)
    if unlabelled_df is not None:
        unlabelled_df.to_parquet(unlabelled_path, index=False)

    specs = get_feature_specs(cfg)
    meta = {
        "feature_hash": feat_hash,
        "data_source": data_source,
        "normalised": False,
        "feature_count": len(specs),
        "feature_names": [s.name for s in specs],
        "feature_units": {s.name: s.unit for s in specs},
        "labelled_shape": list(labelled_df.shape),
        "unlabelled_shape": list(unlabelled_df.shape) if unlabelled_df is not None else None,
        "cutter_window_stats": drop_logs,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "cache_hit": False,
        "feature_hash": feat_hash,
        "labelled_path": labelled_path,
        "unlabelled_path": unlabelled_path if unlabelled_df is not None else None,
        "meta_path": meta_path,
        "labelled_df": labelled_df,
        "unlabelled_df": unlabelled_df,
        "meta": meta,
    }
