"""LOCO model training, baseline calibration, tuning, model persistence, and RESULTS.md.

Implements Phase 3 strictly following Rules R1–R10:
- Uses ONLY the 133 engineered feature columns (strictly excludes cutter, cut_id,
  window_idx, wear values, and all metadata columns).
- Splits strictly by cutter (LOCO across c1, c4, c6); tunes with GroupKFold by
  cutter inside each training fold only (never touching the test cutter).
- Evaluates BOTH `raw` and `baseline_calibrated` (median & robust spread of
  each cutter's own first 30 cuts, zero wear labels used) alongside plain-NumPy
  training-mean and cut-number linear reference baselines.
- Saves held-out demo models (trained on c1+c4) and production models (trained
  on c1+c4+c6, flagged `is_production=True`), all metrics CSV/JSONs, figures,
  and `reports/RESULTS.md`.
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from toolwear.ablation import compute_feature_importance_analysis, run_sensor_ablation
from toolwear.config import get_config_hash, get_feature_config_hash, resolve_path
from toolwear.evaluate import (
    aggregate_classification_by_cut,
    aggregate_regression_by_cut,
    align_proba_columns,
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_numpy_reference_baselines,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_model_comparison,
    plot_parity_and_wear_curve,
    plot_sensor_ablation,
)
from toolwear.features import build_or_load_feature_caches, get_feature_names
from toolwear.models import (
    CLASS_ORDER,
    CLASS_TO_ID,
    ID_TO_CLASS,
    build_classification_specs,
    build_regression_specs,
)

FORBIDDEN_INPUT_COLUMNS = frozenset(
    {
        "cutter",
        "cut_id",
        "window_idx",
        "wear_um",
        "wear_mean_um",
        "wear_max_um",
        "flute_1",
        "flute_2",
        "flute_3",
        "wear_class",
        "alert_status",
        "labelled",
        "data_source",
    }
)

DEPLOYMENT_ASSUMPTION_NOTE = (
    "Baseline calibration standardises each cutter's 133 sensor features using only "
    "the median and robust spread (1.4826 * MAD, std/1e-6 fallback) of that cutter's "
    "own first 30 cuts. No wear labels are used. Deployment assumption: when a new tool "
    "is installed, its initial 30 cuts establish its baseline signature."
)


def select_model_inputs(df: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    """Extract strictly the engineered feature matrix X, asserting zero metadata leakage."""
    overlap = set(feature_names).intersection(FORBIDDEN_INPUT_COLUMNS)
    if overlap:
        raise ValueError(f"Leakage detected: forbidden columns in feature_names: {sorted(overlap)}")
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in DataFrame: {missing[:5]}")
    return df[feature_names].to_numpy(dtype=np.float64)


def apply_first30_baseline_calibration(
    df: pd.DataFrame,
    feature_names: list[str],
    baseline_max_cut: int = 30,
) -> tuple[pd.DataFrame, dict[str, dict[str, list[float]]]]:
    """Standardise each cutter using median & robust spread of its own first 30 cuts only.

    Uses zero wear labels and operates independently per cutter so test cutters
    never leak information into training cutters or vice versa.
    """
    out = df.copy()
    stats_by_cutter: dict[str, dict[str, list[float]]] = {}

    for cutter, idx in out.groupby("cutter").groups.items():
        cutter_df = out.loc[idx]
        base_mask = cutter_df["cut_id"] <= baseline_max_cut
        if not bool(base_mask.any()):
            raise ValueError(f"Cutter {cutter} has no cuts with cut_id <= {baseline_max_cut} for calibration")

        base_vals = select_model_inputs(cutter_df.loc[base_mask], feature_names)
        all_vals = select_model_inputs(cutter_df, feature_names)

        med = np.median(base_vals, axis=0)
        mad_scaled = 1.4826 * np.median(np.abs(base_vals - med), axis=0)
        std_vals = np.std(base_vals, axis=0)
        spread = np.where(mad_scaled > 1e-6, mad_scaled, np.where(std_vals > 1e-6, std_vals, 1.0))

        calibrated = (all_vals - med) / spread
        out.loc[idx, feature_names] = calibrated
        stats_by_cutter[str(cutter)] = {
            "median": med.tolist(),
            "spread": spread.tolist(),
        }
    return out, stats_by_cutter


def _fit_with_group_cv(
    pipe: Any,
    grid: dict[str, list[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    scoring: str,
    n_jobs: int,
) -> tuple[Any, dict[str, Any]]:
    """Fit a Pipeline directly or tune via GroupKFold by cutter inside training data only."""
    if not grid:
        pipe.fit(X_train, y_train)
        return pipe, {}

    n_splits = len(np.unique(groups_train))
    gkf = GroupKFold(n_splits=n_splits)
    cv_splits = list(gkf.split(X_train, y_train, groups_train))
    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, dict(search.best_params_)


def _evaluate_variant_loco(
    df: pd.DataFrame,
    variant_name: str,
    feature_names: list[str],
    cfg: dict[str, Any],
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run full 3-fold LOCO (both regression and classification + baselines) on one variant."""
    random_state = int(cfg["project"]["random_state"])
    cutters = sorted(df["cutter"].unique().tolist())

    reg_fold_rows: list[dict[str, Any]] = []
    cls_fold_rows: list[dict[str, Any]] = []
    cut_reg_preds: dict[str, dict[str, pd.DataFrame]] = {}
    cut_cls_cms: dict[str, dict[str, np.ndarray]] = {}

    for test_cutter in cutters:
        train_df = df[df["cutter"] != test_cutter].reset_index(drop=True)
        test_df = df[df["cutter"] == test_cutter].reset_index(drop=True)
        assert set(train_df["cutter"]).isdisjoint(set(test_df["cutter"])), "Rule R3 leakage violation"

        X_tr = select_model_inputs(train_df, feature_names)
        X_te = select_model_inputs(test_df, feature_names)
        y_tr_reg = train_df["wear_um"].to_numpy(dtype=np.float64)
        y_te_reg = test_df["wear_um"].to_numpy(dtype=np.float64)
        y_tr_cls = train_df["wear_class"].to_numpy(dtype=str)
        y_te_cls = test_df["wear_class"].to_numpy(dtype=str)
        groups_tr = train_df["cutter"].to_numpy()

        print(f"\n[{variant_name}] Fold test={test_cutter} | train={sorted(train_df['cutter'].unique().tolist())} (n_tr={len(train_df)}, n_te={len(test_df)})", flush=True)

        # Plain-NumPy reference baselines (recorded once per fold).
        ref_baselines = evaluate_numpy_reference_baselines(train_df, test_df, cfg)
        for b_name, b_res in ref_baselines.items():
            rw = b_res["regression_window"]
            rc = b_res["regression_cut"]
            cw = b_res["classification_window"]
            cc = b_res["classification_cut"]
            reg_fold_rows.append(
                {
                    "variant": variant_name,
                    "test_cutter": test_cutter,
                    "model": b_name,
                    "is_reference_baseline": True,
                    "win_rmse": rw["rmse"],
                    "win_mae": rw["mae"],
                    "win_r2": rw["r2"],
                    "cut_rmse": rc["rmse"],
                    "cut_mae": rc["mae"],
                    "cut_r2": rc["r2"],
                    "latency_ms_per_window": 0.0,
                    "best_params": "{}",
                }
            )
            cls_fold_rows.append(
                {
                    "variant": variant_name,
                    "test_cutter": test_cutter,
                    "model": b_name,
                    "is_reference_baseline": True,
                    "win_accuracy": cw["accuracy"],
                    "win_macro_f1": cw["macro_f1"],
                    "cut_accuracy": cc["accuracy"],
                    "cut_macro_precision": cc["macro_precision"],
                    "cut_macro_recall": cc["macro_recall"],
                    "cut_macro_f1": cc["macro_f1"],
                    "cut_adjacent_errors": cc["adjacent_errors"],
                    "cut_two_class_jumps": cc["two_class_jumps"],
                    "cut_adjacent_error_rate": cc["adjacent_error_rate"],
                    "cut_two_class_jump_rate": cc["two_class_jump_rate"],
                    "latency_ms_per_window": 0.0,
                    "best_params": "{}",
                }
            )

        # 6 Regression models (course list)
        reg_specs = build_regression_specs(random_state=random_state, n_jobs=1)
        for m_name, (pipe, grid) in reg_specs.items():
            t0 = time.perf_counter()
            est, best_params = _fit_with_group_cv(
                pipe, grid, X_tr, y_tr_reg, groups_tr, scoring="neg_mean_absolute_error", n_jobs=n_jobs
            )
            t_pred0 = time.perf_counter()
            y_pred_win = est.predict(X_te)
            pred_ms = ((time.perf_counter() - t_pred0) * 1000.0) / max(1, len(X_te))

            win_m = compute_regression_metrics(y_te_reg, y_pred_win)
            cut_df, cut_m = aggregate_regression_by_cut(test_df, y_pred_win)
            cut_reg_preds.setdefault(m_name, {})[test_cutter] = cut_df

            reg_fold_rows.append(
                {
                    "variant": variant_name,
                    "test_cutter": test_cutter,
                    "model": m_name,
                    "is_reference_baseline": False,
                    "win_rmse": win_m["rmse"],
                    "win_mae": win_m["mae"],
                    "win_r2": win_m["r2"],
                    "cut_rmse": cut_m["rmse"],
                    "cut_mae": cut_m["mae"],
                    "cut_r2": cut_m["r2"],
                    "latency_ms_per_window": float(pred_ms),
                    "best_params": json.dumps(best_params, sort_keys=True),
                }
            )
            print(
                f"  Reg {m_name:22s}: cut_MAE={cut_m['mae']:6.2f} um, cut_RMSE={cut_m['rmse']:6.2f}, "
                f"cut_R2={cut_m['r2']:+.3f} (win_MAE={win_m['mae']:6.2f}) [{time.perf_counter()-t0:.1f}s]",
                flush=True,
            )

        # 6 Classification models (course list)
        cls_specs = build_classification_specs(random_state=random_state, n_jobs=1)
        y_tr_cls_id = np.array([CLASS_TO_ID[str(c)] for c in y_tr_cls], dtype=np.int64)
        target_ids = [CLASS_TO_ID[c] for c in CLASS_ORDER]
        for m_name, (pipe, grid) in cls_specs.items():
            t0 = time.perf_counter()
            est, best_params = _fit_with_group_cv(
                pipe, grid, X_tr, y_tr_cls_id, groups_tr, scoring="f1_macro", n_jobs=n_jobs
            )
            t_pred0 = time.perf_counter()
            y_pred_win_id = est.predict(X_te)
            y_pred_win = np.array([ID_TO_CLASS[int(i)] for i in y_pred_win_id], dtype=object)
            proba_win = align_proba_columns(est.predict_proba(X_te), est.classes_, target_ids)
            pred_ms = ((time.perf_counter() - t_pred0) * 1000.0) / max(1, len(X_te))

            win_m = compute_classification_metrics(y_te_cls, y_pred_win)
            _, cut_m = aggregate_classification_by_cut(test_df, proba_win, CLASS_ORDER)
            cut_cls_cms.setdefault(m_name, {})[test_cutter] = np.array(cut_m["confusion_matrix"], dtype=int)

            cls_fold_rows.append(
                {
                    "variant": variant_name,
                    "test_cutter": test_cutter,
                    "model": m_name,
                    "is_reference_baseline": False,
                    "win_accuracy": win_m["accuracy"],
                    "win_macro_f1": win_m["macro_f1"],
                    "cut_accuracy": cut_m["accuracy"],
                    "cut_macro_precision": cut_m["macro_precision"],
                    "cut_macro_recall": cut_m["macro_recall"],
                    "cut_macro_f1": cut_m["macro_f1"],
                    "cut_adjacent_errors": cut_m["adjacent_errors"],
                    "cut_two_class_jumps": cut_m["two_class_jumps"],
                    "cut_adjacent_error_rate": cut_m["adjacent_error_rate"],
                    "cut_two_class_jump_rate": cut_m["two_class_jump_rate"],
                    "latency_ms_per_window": float(pred_ms),
                    "best_params": json.dumps(best_params, sort_keys=True),
                }
            )
            print(
                f"  Cls {m_name:22s}: cut_F1={cut_m['macro_f1']:.3f}, cut_Acc={cut_m['accuracy']:.3f}, "
                f"adj_err={cut_m['adjacent_errors']}, 2cls_jump={cut_m['two_class_jumps']} [{time.perf_counter()-t0:.1f}s]",
                flush=True,
            )

    return {
        "reg_folds": pd.DataFrame(reg_fold_rows),
        "cls_folds": pd.DataFrame(cls_fold_rows),
        "cut_reg_preds": cut_reg_preds,
        "cut_cls_cms": cut_cls_cms,
    }


def _summarize_folds(reg_folds: pd.DataFrame, cls_folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate fold metrics into mean +/- std summary tables."""
    reg_sum = (
        reg_folds.groupby(["variant", "model", "is_reference_baseline"], as_index=False)
        .agg(
            cut_mae_mean=("cut_mae", "mean"),
            cut_mae_std=("cut_mae", lambda s: float(s.std(ddof=0))),
            cut_rmse_mean=("cut_rmse", "mean"),
            cut_rmse_std=("cut_rmse", lambda s: float(s.std(ddof=0))),
            cut_r2_mean=("cut_r2", "mean"),
            win_mae_mean=("win_mae", "mean"),
            win_rmse_mean=("win_rmse", "mean"),
            latency_ms_mean=("latency_ms_per_window", "mean"),
        )
        .sort_values(["variant", "cut_mae_mean"])
        .reset_index(drop=True)
    )

    cls_sum = (
        cls_folds.groupby(["variant", "model", "is_reference_baseline"], as_index=False)
        .agg(
            cut_macro_f1_mean=("cut_macro_f1", "mean"),
            cut_macro_f1_std=("cut_macro_f1", lambda s: float(s.std(ddof=0))),
            cut_accuracy_mean=("cut_accuracy", "mean"),
            cut_accuracy_std=("cut_accuracy", lambda s: float(s.std(ddof=0))),
            cut_macro_precision_mean=("cut_macro_precision", "mean"),
            cut_macro_recall_mean=("cut_macro_recall", "mean"),
            cut_adjacent_errors_sum=("cut_adjacent_errors", "sum"),
            cut_two_class_jumps_sum=("cut_two_class_jumps", "sum"),
            cut_adjacent_error_rate_mean=("cut_adjacent_error_rate", "mean"),
            cut_two_class_jump_rate_mean=("cut_two_class_jump_rate", "mean"),
            win_macro_f1_mean=("win_macro_f1", "mean"),
            win_accuracy_mean=("win_accuracy", "mean"),
            latency_ms_mean=("latency_ms_per_window", "mean"),
        )
        .sort_values(["variant", "cut_macro_f1_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return reg_sum, cls_sum


def _fit_and_save_bundle(
    train_df: pd.DataFrame,
    feature_names: list[str],
    out_dir: Path,
    bundle_name: str,
    is_production: bool,
    variant: str,
    best_reg_name: str,
    best_cls_name: str,
    cfg: dict[str, Any],
    data_source: str,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Fit all 6 regressors + 6 classifiers on `train_df` and save bundle with pickle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    random_state = int(cfg["project"]["random_state"])
    X_tr = select_model_inputs(train_df, feature_names)
    y_tr_reg = train_df["wear_um"].to_numpy(dtype=np.float64)
    y_tr_cls = np.array([CLASS_TO_ID[str(c)] for c in train_df["wear_class"]], dtype=np.int64)
    groups_tr = train_df["cutter"].to_numpy()

    regressors: dict[str, Any] = {}
    for m_name, (pipe, grid) in build_regression_specs(random_state=random_state, n_jobs=1).items():
        est, _ = _fit_with_group_cv(
            pipe, grid, X_tr, y_tr_reg, groups_tr, scoring="neg_mean_absolute_error", n_jobs=n_jobs
        )
        regressors[m_name] = est

    classifiers: dict[str, Any] = {}
    for m_name, (pipe, grid) in build_classification_specs(random_state=random_state, n_jobs=1).items():
        est, _ = _fit_with_group_cv(
            pipe, grid, X_tr, y_tr_cls, groups_tr, scoring="f1_macro", n_jobs=n_jobs
        )
        classifiers[m_name] = est

    bundle_path = out_dir / "models_bundle.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "regressors": regressors,
                "classifiers": classifiers,
                "feature_names": feature_names,
                "class_order": CLASS_ORDER,
                "class_to_id": CLASS_TO_ID,
                "id_to_class": ID_TO_CLASS,
            },
            handle,
        )

    meta = {
        "bundle_name": bundle_name,
        "is_production": is_production,
        "train_cutters": sorted(train_df["cutter"].unique().tolist()),
        "variant": variant,
        "best_regressor": best_reg_name,
        "best_classifier": best_cls_name,
        "data_source": data_source,
        "feature_hash": get_feature_config_hash(cfg),
        "config_hash": get_config_hash(cfg),
        "deployment_assumption": DEPLOYMENT_ASSUMPTION_NOTE if variant == "baseline_calibrated" else "Raw features (no per-cutter calibration).",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _write_results_markdown(
    out_path: Path,
    data_source: str,
    feature_hash: str,
    config_hash: str,
    runtime_s: float,
    reg_sum: pd.DataFrame,
    cls_sum: pd.DataFrame,
    reg_folds: pd.DataFrame,
    cls_folds: pd.DataFrame,
    ablation_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    decision_info: dict[str, Any],
) -> None:
    """Write student-readable reports/RESULTS.md summarizing all Phase 3 experiments."""
    lines: list[str] = [
        "# ToolWearAI — Model Training & LOCO Evaluation Results",
        "",
        f"- **Data source:** `{data_source}`",
        f"- **Feature config hash:** `{feature_hash}` | **Full config hash:** `{config_hash}`",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}` | **Total Phase 3 runtime:** `{runtime_s:.1f}s`",
        f"- **Selected variant:** `{decision_info['winning_variant']}`",
        f"- **Decision engines (cut-level LOCO):** Regressor = `{decision_info['best_regressor']}` (`MAE = {decision_info['best_reg_cut_mae_um']:.2f} um`), Classifier = `{decision_info['best_classifier']}` (`Macro F1 = {decision_info['best_cls_cut_macro_f1']:.3f}`)",
        "",
        "> **Deployment & Evaluation Notes (Honesty):**",
        f"> - {DEPLOYMENT_ASSUMPTION_NOTE}",
        "> - Picking the best model/variant across the same 3 LOCO folds is a mild form of selection on test data.",
        "> - All scalers and `GroupKFold` grids were fit strictly inside training cutters; the test cutter was never used for tuning.",
        "",
        "## 1. Cut-Level Regression Summary (Raw vs. Baseline-Calibrated + Reference Baselines)",
        "",
        "| Variant | Model | Cut MAE (um) | Cut RMSE (um) | Cut R² | Window MAE (um) | Latency (ms/win) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reg_sum.itertuples(index=False):
        lines.append(
            f"| {r.variant} | {r.model} | {r.cut_mae_mean:.2f} ± {r.cut_mae_std:.2f} | "
            f"{r.cut_rmse_mean:.2f} ± {r.cut_rmse_std:.2f} | {r.cut_r2_mean:+.3f} | "
            f"{r.win_mae_mean:.2f} | {r.latency_ms_mean:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Cut-Level Classification Summary (With Adjacent vs. 2-Class Jump Errors)",
            "",
            "| Variant | Model | Cut Macro F1 | Cut Accuracy | Adjacent Errors (1-step) | 2-Class Jumps (fresh<->worn) | Window Macro F1 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in cls_sum.itertuples(index=False):
        lines.append(
            f"| {c.variant} | {c.model} | {c.cut_macro_f1_mean:.3f} ± {c.cut_macro_f1_std:.3f} | "
            f"{c.cut_accuracy_mean:.3f} ± {c.cut_accuracy_std:.3f} | "
            f"{int(c.cut_adjacent_errors_sum)} ({c.cut_adjacent_error_rate_mean*100:.1f}%) | "
            f"{int(c.cut_two_class_jumps_sum)} ({c.cut_two_class_jump_rate_mean*100:.1f}%) | "
            f"{c.win_macro_f1_mean:.3f} |"
        )

    win_var = decision_info["winning_variant"]
    lines.extend(
        [
            "",
            f"## 3. Per-Fold LOCO Breakdown ({win_var} variant)",
            "",
            "| Fold (Test Cutter) | Model | Cut MAE (um) | Cut RMSE (um) | Cut R² |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    sub_reg = reg_folds[(reg_folds["variant"] == win_var) & (~reg_folds["is_reference_baseline"])]
    for r in sub_reg.itertuples(index=False):
        lines.append(f"| {r.test_cutter} | {r.model} | {r.cut_mae:.2f} | {r.cut_rmse:.2f} | {r.cut_r2:+.3f} |")

    lines.extend(
        [
            "",
            "## 4. Sensor-Group Ablation (3-Fold LOCO)",
            "",
            "| Sensor Group | Features | Cut MAE (um) | Cut RMSE (um) | Cut Macro F1 | Cut Accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for a in ablation_df.itertuples(index=False):
        lines.append(
            f"| {a.sensor_group} | {a.n_features} | {a.cut_mae_mean:.2f} ± {a.cut_mae_std:.2f} | "
            f"{a.cut_rmse_mean:.2f} | {a.cut_macro_f1_mean:.3f} ± {a.cut_macro_f1_std:.3f} | {a.cut_accuracy_mean:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Top 15 Features (RF Impurity & Held-Out Permutation Importance)",
            "",
            "| Rank | Feature ID | Plain-English Name | RF Impurity | Held-Out Perm (MAE +um) |",
            "| ---: | --- | --- | ---: | ---: |",
        ]
    )
    for idx, row in enumerate(imp_df.head(15).itertuples(index=False), start=1):
        lines.append(
            f"| {idx} | `{row.feature}` | {row.plain_name} | {row.rf_impurity_importance:.4f} | {row.perm_importance_heldout_mae_increase:+.3f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase3_pipeline(
    cfg: dict[str, Any],
    force_synthetic: bool = False,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Execute complete Phase 3 evaluation, ablation, importance, and model saving."""
    t_start = time.perf_counter()
    random_state = int(cfg["project"]["random_state"])
    feature_names = get_feature_names(cfg)

    cache = build_or_load_feature_caches(
        cfg, force_recompute=False, force_synthetic=force_synthetic, n_jobs=n_jobs, include_unlabelled=False
    )
    raw_df: pd.DataFrame = cache["labelled_df"].copy()
    data_source = str(cache["meta"]["data_source"])
    feature_hash = str(cache["feature_hash"])
    config_hash = get_config_hash(cfg)

    # Variant A: raw features; Variant B: first-30-cuts baseline-calibrated features.
    cal_df, cal_stats = apply_first30_baseline_calibration(raw_df, feature_names, baseline_max_cut=30)

    print("=== Running 3-Fold LOCO: Variant (a) RAW features ===", flush=True)
    res_raw = _evaluate_variant_loco(raw_df, "raw", feature_names, cfg, n_jobs=n_jobs)
    print("\n=== Running 3-Fold LOCO: Variant (b) BASELINE-CALIBRATED (first 30 cuts) ===", flush=True)
    res_cal = _evaluate_variant_loco(cal_df, "baseline_calibrated", feature_names, cfg, n_jobs=n_jobs)

    reg_folds = pd.concat([res_raw["reg_folds"], res_cal["reg_folds"]], ignore_index=True)
    cls_folds = pd.concat([res_raw["cls_folds"], res_cal["cls_folds"]], ignore_index=True)
    reg_sum, cls_sum = _summarize_folds(reg_folds, cls_folds)

    # Pick winning sensor-model decision engines (excluding reference baselines).
    ml_reg_sum = reg_sum[~reg_sum["is_reference_baseline"]].sort_values("cut_mae_mean")
    ml_cls_sum = cls_sum[~cls_sum["is_reference_baseline"]].sort_values("cut_macro_f1_mean", ascending=False)
    best_reg_row = ml_reg_sum.iloc[0]
    best_cls_row = ml_cls_sum.iloc[0]

    # Compare variants overall by best cut-level MAE and Macro F1.
    winning_variant = str(best_reg_row["variant"])
    best_reg_for_var = str(
        ml_reg_sum[ml_reg_sum["variant"] == winning_variant].sort_values("cut_mae_mean").iloc[0]["model"]
    )
    best_cls_for_var = str(
        ml_cls_sum[ml_cls_sum["variant"] == winning_variant].sort_values("cut_macro_f1_mean", ascending=False).iloc[0]["model"]
    )
    winning_df = cal_df if winning_variant == "baseline_calibrated" else raw_df
    winning_res = res_cal if winning_variant == "baseline_calibrated" else res_raw

    print(
        f"\n=== Winning Variant: {winning_variant} | Best Reg: {best_reg_for_var} | Best Cls: {best_cls_for_var} ===",
        flush=True,
    )

    # Sensor ablation & feature importance on the winning variant.
    ablation_summary, ablation_folds = run_sensor_ablation(
        winning_df, feature_names, best_reg_for_var, best_cls_for_var, random_state=random_state, n_jobs=n_jobs
    )
    demo_test_cutter = str(cfg["evaluation"]["demo_test_cutter"])
    imp_df = compute_feature_importance_analysis(
        winning_df,
        feature_names,
        cfg,
        best_reg_model_name=best_reg_for_var,
        demo_test_cutter=demo_test_cutter,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # Save held-out demo model bundle (c1 + c4 only) and production model bundle (c1 + c4 + c6).
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    demo_train_df = winning_df[winning_df["cutter"] != demo_test_cutter].reset_index(drop=True)
    _fit_and_save_bundle(
        demo_train_df,
        feature_names,
        models_dir / f"demo_{demo_test_cutter}",
        bundle_name=f"demo_{demo_test_cutter}",
        is_production=False,
        variant=winning_variant,
        best_reg_name=best_reg_for_var,
        best_cls_name=best_cls_for_var,
        cfg=cfg,
        data_source=data_source,
        n_jobs=n_jobs,
    )
    _fit_and_save_bundle(
        winning_df,
        feature_names,
        models_dir / "production",
        bundle_name="production",
        is_production=True,
        variant=winning_variant,
        best_reg_name=best_reg_for_var,
        best_cls_name=best_cls_for_var,
        cfg=cfg,
        data_source=data_source,
        n_jobs=n_jobs,
    )

    # Save results and figures.
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    res_dir = reports_dir / "results"
    fig_dir = reports_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    reg_folds.to_csv(res_dir / "loco_regression_folds.csv", index=False)
    cls_folds.to_csv(res_dir / "loco_classification_folds.csv", index=False)
    reg_sum.to_csv(res_dir / "loco_regression_summary.csv", index=False)
    cls_sum.to_csv(res_dir / "loco_classification_summary.csv", index=False)
    ablation_summary.to_csv(res_dir / "ablation.csv", index=False)
    ablation_folds.to_csv(res_dir / "ablation_folds.csv", index=False)
    imp_df.to_csv(res_dir / "feature_importance.csv", index=False)

    runtime_s = time.perf_counter() - t_start
    best_reg_row_win = ml_reg_sum[(ml_reg_sum["variant"] == winning_variant) & (ml_reg_sum["model"] == best_reg_for_var)].iloc[0]
    best_cls_row_win = ml_cls_sum[(ml_cls_sum["variant"] == winning_variant) & (ml_cls_sum["model"] == best_cls_for_var)].iloc[0]

    decision_info = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "feature_hash": feature_hash,
        "config_hash": config_hash,
        "runtime_seconds": round(runtime_s, 2),
        "winning_variant": winning_variant,
        "best_regressor": best_reg_for_var,
        "best_reg_cut_mae_um": float(best_reg_row_win["cut_mae_mean"]),
        "best_reg_cut_rmse_um": float(best_reg_row_win["cut_rmse_mean"]),
        "best_reg_cut_r2": float(best_reg_row_win["cut_r2_mean"]),
        "best_classifier": best_cls_for_var,
        "best_cls_cut_macro_f1": float(best_cls_row_win["cut_macro_f1_mean"]),
        "best_cls_cut_accuracy": float(best_cls_row_win["cut_accuracy_mean"]),
        "overall_best_regressor_across_both_variants": {
            "variant": str(best_reg_row["variant"]),
            "model": str(best_reg_row["model"]),
            "cut_mae_um": float(best_reg_row["cut_mae_mean"]),
        },
        "overall_best_classifier_across_both_variants": {
            "variant": str(best_cls_row["variant"]),
            "model": str(best_cls_row["model"]),
            "cut_macro_f1": float(best_cls_row["cut_macro_f1_mean"]),
        },
        "deployment_assumption": DEPLOYMENT_ASSUMPTION_NOTE,
        "calibration_cutters": sorted(cal_stats.keys()),
    }
    (res_dir / "decision_engine.json").write_text(json.dumps(decision_info, indent=2), encoding="utf-8")

    # Figures
    plot_model_comparison(
        reg_sum[~reg_sum["is_reference_baseline"]],
        cls_sum[~cls_sum["is_reference_baseline"]],
        fig_dir / "model_comparison.png",
        data_source,
    )
    plot_parity_and_wear_curve(
        winning_res["cut_reg_preds"][best_reg_for_var],
        best_reg_for_var,
        winning_variant,
        fig_dir / "parity_plots.png",
        data_source,
    )
    plot_confusion_matrices(
        winning_res["cut_cls_cms"][best_cls_for_var],
        best_cls_for_var,
        winning_variant,
        fig_dir / "confusion_matrices.png",
        data_source,
    )
    plot_sensor_ablation(ablation_summary, fig_dir / "sensor_ablation.png", data_source)
    plot_feature_importance(imp_df, fig_dir / "feature_importance.png", data_source, top_n=15)

    _write_results_markdown(
        reports_dir / "RESULTS.md",
        data_source=data_source,
        feature_hash=feature_hash,
        config_hash=config_hash,
        runtime_s=runtime_s,
        reg_sum=reg_sum,
        cls_sum=cls_sum,
        reg_folds=reg_folds,
        cls_folds=cls_folds,
        ablation_df=ablation_summary,
        imp_df=imp_df,
        decision_info=decision_info,
    )

    return {
        "decision_info": decision_info,
        "reg_summary": reg_sum,
        "cls_summary": cls_sum,
        "reg_folds": reg_folds,
        "cls_folds": cls_folds,
        "ablation_summary": ablation_summary,
        "feature_importance": imp_df,
    }
