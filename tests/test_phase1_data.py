"""Phase 1 tests: config consistency (R4), tolerant loader, segmentation, labels, and synthetic fallback."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from toolwear.config import classify_wear_um, load_config, validate_config_consistency
from toolwear.io_phm2010 import iter_cutter_cuts, load_cut_csv, load_wear_table
from toolwear.labels import assign_wear_labels, summarize_class_counts
from toolwear.segmentation import (
    detect_steady_segment,
    extract_windows,
    filter_quality_windows,
    segment_and_window_cut,
)
from toolwear.synthetic import DATA_SOURCE, generate_synthetic_cut_signal, generate_synthetic_cutter


def test_config_consistency_and_status_agreement() -> None:
    """Rule R4: replacement_limit_um, boundaries, and alert status must agree."""
    cfg = load_config()
    fresh_max, moderate_max = validate_config_consistency(cfg)
    assert cfg["labels"]["replacement_limit_um"] == moderate_max

    d_fresh = classify_wear_um(fresh_max - 1.0, cfg)
    assert (d_fresh.wear_class, d_fresh.alert_status, d_fresh.exceeds_replacement_limit) == ("fresh", "healthy", False)

    d_mod = classify_wear_um(moderate_max, cfg)
    assert (d_mod.wear_class, d_mod.alert_status, d_mod.exceeds_replacement_limit) == ("moderate", "monitor", False)

    d_worn = classify_wear_um(moderate_max + 0.5, cfg)
    assert (d_worn.wear_class, d_worn.alert_status, d_worn.exceeds_replacement_limit) == ("worn", "replace", True)

    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["labels"]["replacement_limit_um"] = moderate_max + 10.0
    with pytest.raises(ValueError, match="Rule R4 violation"):
        validate_config_consistency(bad_cfg)


def test_tolerant_cut_loader_with_and_without_header(tmp_path: Path) -> None:
    """Loader accepts headerless and headered 7-column cut CSVs and whitespace."""
    no_header = tmp_path / "c_1_001.csv"
    no_header.write_text(" 0.5, -0.2, 1.1, 0.01, 0.02, -0.01, 0.003 \n1.0, 0.2, 0.9, 0.0, 0.0, 0.0, 0.002\n", encoding="utf-8")
    arr1 = load_cut_csv(no_header)
    assert arr1.shape == (2, 7)
    assert np.isclose(arr1[0, 0], 0.5)

    with_header = tmp_path / "c_1_002.csv"
    with_header.write_text("Fx, Fy, Fz, Vx, Vy, Vz, AE_rms\n0.5, -0.2, 1.1, 0.01, 0.02, -0.01, 0.003\n", encoding="utf-8")
    arr2 = load_cut_csv(with_header)
    assert arr2.shape == (1, 7)
    assert np.isclose(arr2[0, 2], 1.1)


def test_tolerant_loader_clear_errors_for_bad_files(tmp_path: Path) -> None:
    """Bad cut and wear CSVs fail with messages naming the file and exact problem."""
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("1,2,3,4,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad_cols.csv"):
        load_cut_csv(bad_cols)

    bad_val = tmp_path / "bad_val.csv"
    bad_val.write_text("1,2,3,4,5,6,7\n1,2,oops,4,5,6,7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad_val.csv"):
        load_cut_csv(bad_val)

    alias_wear = tmp_path / "c1_wear.csv"
    alias_wear.write_text(" Cut_ID , Flute1 , f2 , flute_3 \n1, 30.0, 40.0, 50.0\n", encoding="utf-8")
    wear_df = load_wear_table(alias_wear, mode="mean")
    assert np.isclose(wear_df.loc[0, "wear_mean_um"], 40.0)
    assert np.isclose(wear_df.loc[0, "wear_max_um"], 50.0)
    assert np.isclose(wear_df.loc[0, "wear_um"], 40.0)

    wear_max_df = load_wear_table(alias_wear, mode="max")
    assert np.isclose(wear_max_df.loc[0, "wear_um"], 50.0)

    bad_wear = tmp_path / "broken_wear.csv"
    bad_wear.write_text("cut,flute_1,flute_2\n1,10,20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken_wear.csv"):
        load_wear_table(bad_wear)


def test_segmentation_detection_fallback_and_window_shapes() -> None:
    """Steady-cut detection skips 10% margins, filters bad windows, and falls back cleanly."""
    cfg = load_config()
    sig = generate_synthetic_cut_signal(wear_um=110.0, n_samples=80000, include_air_gaps=True, seed=7)
    windows, seg, spans, stats = segment_and_window_cut(sig, cfg, return_stats=True)
    assert windows.shape == (8, 5000, 7)
    assert len(spans) == 8
    assert stats.dropped_total == 0
    assert not seg.used_fallback
    assert seg.inner_start_idx > seg.start_idx and seg.inner_end_idx < seg.end_idx
    # Non-overlapping windows strictly inside the 10%-trimmed inner steady span.
    for i, (s, e) in enumerate(spans):
        assert e - s == 5000
        assert s >= seg.inner_start_idx and e <= seg.inner_end_idx
        if i > 0:
            assert s >= spans[i - 1][1]

    # Verify quality filter drops a low-RMS window and a spike window.
    bad_windows = windows.copy()
    bad_windows[0, :, :3] *= 0.2  # force RMS well below 80% of steady median
    bad_windows[1, 100, 0] = seg.steady_median_rms * 8.0  # spike above 5x limit
    kept_w, kept_spans, q_stats = filter_quality_windows(
        bad_windows,
        spans,
        steady_median_rms=seg.steady_median_rms,
        min_force_rms_fraction=0.80,
        max_spike_factor=5.0,
    )
    assert q_stats.dropped_low_rms == 1
    assert q_stats.dropped_spike == 1
    assert q_stats.kept_windows == 6
    assert kept_w.shape == (6, 5000, 7)
    assert len(kept_spans) == 6

    # Constant zero signal must trigger central 60% fallback.
    zeros = np.zeros((60000, 7), dtype=np.float32)
    fb_seg = detect_steady_segment(zeros, rolling_window=2500, force_fraction=0.4, fallback_central_fraction=0.6, min_length=40000)
    assert fb_seg.used_fallback
    assert (fb_seg.end_idx - fb_seg.start_idx) >= 36000

    # Short segment raises clear ValueError.
    with pytest.raises(ValueError, match="too short"):
        extract_windows(zeros, 0, 10000, window_samples=5000, windows_per_cut=8)


def test_labels_and_synthetic_fallback_tagging() -> None:
    """Synthetic data carries data_source='synthetic' and labels agree with config."""
    cfg = load_config()
    syn = generate_synthetic_cutter("c1", n_cuts=15, n_samples=60000, labelled=True, seed=99)
    assert syn.data_source == DATA_SOURCE == "synthetic"
    assert syn.wear_df is not None
    assert (syn.wear_df["data_source"] == "synthetic").all()

    labelled = assign_wear_labels(syn.wear_df, cfg)
    assert set(labelled["wear_class"]).issubset({"fresh", "moderate", "worn"})
    summary = summarize_class_counts({"c1": syn.wear_df}, cfg)
    assert summary.loc[summary["cutter"] == "c1", "total"].iloc[0] == 15


def test_streaming_unlabelled_vs_labelled_flag(tmp_path: Path) -> None:
    """Unlabelled cutter yields wear=None unless use_extra_labelled_cutters=True."""
    c2_dir = tmp_path / "c2" / "c2"
    c2_dir.mkdir(parents=True)
    for idx in range(1, 316):
        (c2_dir / f"c_2_{idx:03d}.csv").write_text("1,2,3,4,5,6,7\n", encoding="utf-8")
    # Provide an optional wear file for c2; must be ignored unless explicitly enabled.
    wear_rows = ["cut,flute_1,flute_2,flute_3"] + [f"{i},50,51,52" for i in range(1, 316)]
    (tmp_path / "c2" / "c2_wear.csv").write_text("\n".join(wear_rows) + "\n", encoding="utf-8")

    first_default = next(iter_cutter_cuts(tmp_path, "c2", use_extra_labelled_cutters=False))
    assert first_default[3] is None

    first_enabled = next(iter_cutter_cuts(tmp_path, "c2", use_extra_labelled_cutters=True))
    assert first_enabled[3] is not None
    assert np.isclose(first_enabled[3]["wear_um"], 51.0)
