"""Phase 3 tests: strict zero-leakage (R3), baseline isolation, error breakdown, and smoke run."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toolwear.config import load_config
from toolwear.evaluate import compute_classification_metrics, evaluate_numpy_reference_baselines
from toolwear.features import build_or_load_feature_caches, get_feature_names
from toolwear.train import (
    FORBIDDEN_INPUT_COLUMNS,
    apply_first30_baseline_calibration,
    run_phase3_pipeline,
    select_model_inputs,
)


def _make_tiny_feature_df(n_cuts_per_cutter: int = 35, windows_per_cut: int = 2) -> tuple[pd.DataFrame, list[str]]:
    """Build a small deterministic feature DataFrame with all metadata + 133 feature cols."""
    cfg = load_config()
    feat_names = get_feature_names(cfg)
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for c_idx, cutter in enumerate(["c1", "c4", "c6"]):
        offset = c_idx * 5.0
        for cut_id in range(1, n_cuts_per_cutter + 1):
            wear = 35.0 + cut_id * 3.5
            cls = "fresh" if wear <= 95.0 else ("moderate" if wear <= 120.0 else "worn")
            status = {"fresh": "healthy", "moderate": "monitor", "worn": "replace"}[cls]
            for w_idx in range(windows_per_cut):
                row: dict[str, object] = {
                    "cutter": cutter,
                    "cut_id": cut_id,
                    "window_idx": w_idx,
                    "labelled": True,
                    "data_source": "synthetic",
                    "wear_um": wear,
                    "wear_mean_um": wear,
                    "wear_max_um": wear + 3.0,
                    "flute_1": wear,
                    "flute_2": wear + 3.0,
                    "flute_3": wear - 3.0,
                    "wear_class": cls,
                    "alert_status": status,
                }
                vals = offset + 0.05 * cut_id + rng.normal(0.0, 0.2, size=len(feat_names))
                for fname, val in zip(feat_names, vals):
                    row[fname] = float(val)
                rows.append(row)
    return pd.DataFrame(rows), feat_names


def test_model_inputs_exclude_all_metadata_and_targets() -> None:
    """Leakage test: only the 133 feature columns reach the models."""
    df, feat_names = _make_tiny_feature_df()
    assert len(feat_names) == 133

    X = select_model_inputs(df, feat_names)
    assert X.shape == (len(df), 133)

    # Corrupting metadata/target columns must have zero effect on X.
    df_poisoned = df.copy()
    df_poisoned["cut_id"] = 999999
    df_poisoned["wear_um"] = -12345.0
    df_poisoned["cutter"] = "poison"
    X_poisoned = select_model_inputs(df_poisoned, feat_names)
    assert np.array_equal(X, X_poisoned)

    # Attempting to pass any forbidden column into model inputs must raise ValueError.
    for col in sorted(FORBIDDEN_INPUT_COLUMNS):
        with pytest.raises(ValueError, match="Leakage detected"):
            select_model_inputs(df, feat_names[:-1] + [col])


def test_loco_cutters_disjoint_and_baseline_calibration_isolated() -> None:
    """Test cutters are strictly disjoint from train, and calibration is isolated per cutter."""
    df, feat_names = _make_tiny_feature_df()
    for test_cutter in ["c1", "c4", "c6"]:
        train_cutters = set(df[df["cutter"] != test_cutter]["cutter"].unique())
        test_cutters = set(df[df["cutter"] == test_cutter]["cutter"].unique())
        assert train_cutters.isdisjoint(test_cutters)
        assert test_cutters == {test_cutter}

    cal_full, _ = apply_first30_baseline_calibration(df, feat_names, baseline_max_cut=30)

    # Alter c6 wildly and wipe wear labels on c6; c1 and c4 calibrated features must be unchanged.
    df_mod = df.copy()
    c6_mask = df_mod["cutter"] == "c6"
    df_mod.loc[c6_mask, feat_names] += 500.0
    df_mod.loc[c6_mask, "wear_um"] = 0.0
    cal_mod, _ = apply_first30_baseline_calibration(df_mod, feat_names, baseline_max_cut=30)

    c1_c4_mask = df["cutter"].isin(["c1", "c4"])
    assert np.allclose(
        cal_full.loc[c1_c4_mask, feat_names].to_numpy(),
        cal_mod.loc[c1_c4_mask, feat_names].to_numpy(),
        atol=1e-12,
    )


def test_adjacent_vs_two_class_jump_breakdown() -> None:
    """Verify 1-step adjacent errors are separated from 2-class fresh<->worn jumps."""
    y_true = ["fresh", "fresh", "moderate", "worn", "worn"]
    y_pred = ["fresh", "moderate", "worn", "fresh", "worn"]
    m = compute_classification_metrics(y_true, y_pred)
    # 1+1 adjacent (fresh->moderate, moderate->worn); 1 two-class jump (worn->fresh).
    assert m["adjacent_errors"] == 2
    assert m["two_class_jumps"] == 1
    assert m["total_errors"] == 3


def test_numpy_reference_baselines() -> None:
    """Verify plain-NumPy train-mean and cut-number linear baselines."""
    cfg = load_config()
    df, _ = _make_tiny_feature_df()
    train_df = df[df["cutter"] != "c6"].copy()
    test_df = df[df["cutter"] == "c6"].copy()
    res = evaluate_numpy_reference_baselines(train_df, test_df, cfg)
    assert "Baseline_TrainMean" in res
    assert "Baseline_CutNumberLinear" in res
    # Since wear = 35 + 3.5 * cut_id across all cutters in this synthetic fixture,
    # cut-number linear baseline should fit near-exact slope 3.5.
    assert np.isclose(res["Baseline_CutNumberLinear"]["slope"], 3.5, atol=1e-6)
    assert res["Baseline_CutNumberLinear"]["regression_cut"]["mae"] < 1e-4


def test_end_to_end_phase3_synthetic_smoke(tmp_path: Path) -> None:
    """End-to-end Phase 3 smoke test on synthetic cache produces all outputs cleanly."""
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["raw_dir"] = str(tmp_path / "missing_raw")
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    cfg["paths"]["reports_dir"] = str(tmp_path / "reports")

    # Pre-build synthetic cache once for fast Phase 3 run.
    build_or_load_feature_caches(cfg, force_recompute=True, force_synthetic=True, n_jobs=1, include_unlabelled=False)
    out = run_phase3_pipeline(cfg, force_synthetic=True, n_jobs=1)

    dec = out["decision_info"]
    assert dec["data_source"] == "synthetic"
    assert dec["winning_variant"] in {"raw", "baseline_calibrated"}
    assert (tmp_path / "reports" / "RESULTS.md").is_file()
    assert (tmp_path / "reports" / "results" / "decision_engine.json").is_file()
    assert (tmp_path / "reports" / "results" / "ablation.csv").is_file()
    assert (tmp_path / "reports" / "results" / "feature_importance.csv").is_file()
    for fig_name in (
        "model_comparison.png",
        "parity_plots.png",
        "confusion_matrices.png",
        "sensor_ablation.png",
        "feature_importance.png",
    ):
        assert (tmp_path / "reports" / "figures" / fig_name).is_file()
    assert (tmp_path / "models" / "demo_c6" / "models_bundle.pkl").is_file()
    assert (tmp_path / "models" / "production" / "models_bundle.pkl").is_file()
