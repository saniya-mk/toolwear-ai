"""Phase 2 tests: feature names/units, analytical known-signal checks, determinism, and caching."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from joblib import Parallel, delayed
import pandas as pd

from toolwear.config import get_feature_config_hash, load_config
from toolwear.features import (
    _process_single_cut_file,
    build_or_load_feature_caches,
    extract_channel_features,
    extract_window_features,
    get_feature_names,
    get_feature_specs,
)
from toolwear.synthetic import generate_synthetic_cut_signal


def test_feature_names_units_and_count() -> None:
    """Each of 7 channels has 9 time + 8 FFT band + 2 spectral features = 133 total."""
    cfg = load_config()
    specs = get_feature_specs(cfg)
    names = get_feature_names(cfg)
    assert len(specs) == len(names) == 133
    assert len(set(names)) == 133
    assert all(spec.unit for spec in specs)
    assert specs[0].name == "Fx_rms" and specs[0].unit == "N"
    assert any(s.name == "AE_rms_spectral_centroid" and s.unit == "Hz" for s in specs)


def test_known_signal_analytical_values() -> None:
    """Verify RMS of sine wave, kurtosis of Gaussian noise (~3), and pure-tone FFT band."""
    sr = 50000.0
    n = 5000
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Pure sine wave at 4000 Hz (amplitude 3.0) -> band 2 ([3125, 6250] Hz).
    amp = 3.0
    freq_hz = 4000.0
    sine = amp * np.sin(2.0 * np.pi * freq_hz * t)
    feats = extract_channel_features(sine, sampling_rate_hz=sr, fft_bands=8)

    rms, mean, std, peak, p2p, crest, kurt, skew, zcr = feats[:9]
    bands_log = feats[9:17]
    centroid, dom_freq = feats[17:19]

    assert np.isclose(rms, amp / np.sqrt(2.0), rtol=1e-3)
    assert np.isclose(peak, np.max(np.abs(sine)), rtol=1e-6)
    assert np.isclose(peak, amp, rtol=5e-3)
    assert np.isclose(crest, np.sqrt(2.0), rtol=1e-2)
    assert abs(mean) < 1e-6
    assert np.isclose(dom_freq, freq_hz, atol=15.0)
    assert np.isclose(centroid, freq_hz, atol=50.0)
    # 4000 Hz sits inside band 2 (index 1: 3125..6250 Hz).
    assert int(np.argmax(bands_log)) == 1

    # 2. Gaussian noise -> Pearson kurtosis ~ 3.0.
    rng = np.random.default_rng(12345)
    gauss = rng.normal(0.0, 1.0, size=50000)
    g_feats = extract_channel_features(gauss, sampling_rate_hz=sr, fft_bands=8)
    g_kurt, g_skew = g_feats[6], g_feats[7]
    assert 2.85 <= g_kurt <= 3.15
    assert abs(g_skew) < 0.1


def test_window_features_no_nan_and_raw_not_normalised() -> None:
    """Window features have shape (133,), zero NaNs, and preserve raw amplitude differences."""
    cfg = load_config()
    low_sig = generate_synthetic_cut_signal(wear_um=40.0, n_samples=5000, include_air_gaps=False, seed=1)
    high_sig = generate_synthetic_cut_signal(wear_um=200.0, n_samples=5000, include_air_gaps=False, seed=2)

    f_low = extract_window_features(low_sig, cfg)
    f_high = extract_window_features(high_sig, cfg)
    assert f_low.shape == (133,)
    assert np.isfinite(f_low).all()
    assert np.isfinite(f_high).all()
    # Raw Fx_rms (index 0) must stay unnormalised and larger for higher load/wear.
    assert f_high[0] > f_low[0] * 2.0


def test_parallel_extraction_determinism_and_config_hash_cache(tmp_path: Path) -> None:
    """Caching separates labelled/unlabelled files, hits on repeat, and reacts to config changes."""
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    cfg["paths"]["raw_dir"] = str(tmp_path / "missing_raw")

    res1 = build_or_load_feature_caches(
        cfg, force_recompute=False, force_synthetic=True, n_jobs=1, include_unlabelled=True
    )
    assert not res1["cache_hit"]
    assert res1["labelled_path"].is_file()
    assert res1["unlabelled_path"].is_file()
    assert res1["labelled_df"]["labelled"].all()
    assert not res1["unlabelled_df"]["labelled"].any()
    assert (res1["labelled_df"]["data_source"] == "synthetic").all()
    assert (res1["unlabelled_df"]["data_source"] == "synthetic").all()

    # Second call without force_recompute must hit disk cache cleanly.
    res2 = build_or_load_feature_caches(
        cfg, force_recompute=False, force_synthetic=False, n_jobs=2, include_unlabelled=True
    )
    assert res2["cache_hit"]
    assert res2["feature_hash"] == res1["feature_hash"]
    assert res2["labelled_df"].equals(res1["labelled_df"])

    # Changing a feature/segmentation setting must change the hash.
    cfg_changed = copy.deepcopy(cfg)
    cfg_changed["features"]["fft_bands"] = 6
    assert get_feature_config_hash(cfg_changed) != get_feature_config_hash(cfg)


def test_joblib_parallel_matches_serial_deterministically(tmp_path: Path) -> None:
    """Parallel extraction (n_jobs=2) must match serial (n_jobs=1) identically."""
    cfg = load_config()
    files: list[Path] = []
    wear_entries: list[dict[str, float]] = []
    for idx in range(1, 5):
        sig = generate_synthetic_cut_signal(wear_um=50.0 + idx * 15.0, n_samples=60000, seed=idx)
        csv_path = tmp_path / f"c_1_{idx:03d}.csv"
        np.savetxt(csv_path, sig, delimiter=",", fmt="%.4f")
        files.append(csv_path)
        w = 50.0 + idx * 15.0
        wear_entries.append(
            {"wear_um": w, "wear_mean_um": w, "wear_max_um": w + 2.0, "flute_1": w, "flute_2": w + 2.0, "flute_3": w - 2.0}
        )

    serial_res = Parallel(n_jobs=1, backend="loky")(
        delayed(_process_single_cut_file)("c1", p, w, cfg, "synthetic")
        for p, w in zip(files, wear_entries)
    )
    par_res = Parallel(n_jobs=2, backend="loky")(
        delayed(_process_single_cut_file)("c1", p, w, cfg, "synthetic")
        for p, w in zip(files, wear_entries)
    )

    df_serial = pd.DataFrame([r for rows, _ in serial_res for r in rows]).sort_values(["cut_id", "window_idx"]).reset_index(drop=True)
    df_par = pd.DataFrame([r for rows, _ in par_res for r in rows]).sort_values(["cut_id", "window_idx"]).reset_index(drop=True)
    assert df_serial.equals(df_par)
