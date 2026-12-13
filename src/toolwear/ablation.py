"""Sensor-group ablation study and feature importance analysis (Phase 3).

Runs 3-fold LOCO across the 5 sensor subsets (`force_only`, `vibration_only`,
`ae_only`, `force_plus_vibration`, `all_channels`) using inner `GroupKFold`
tuning on training cutters only, and computes Random Forest impurity importance
plus permutation importance on held-out test cutters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold

from toolwear.evaluate import (
    aggregate_classification_by_cut,
    aggregate_regression_by_cut,
    align_proba_columns,
)
from toolwear.models import (
    CLASS_ORDER,
    CLASS_TO_ID,
    SENSOR_GROUPS,
    build_classification_specs,
    build_regression_specs,
    get_plain_english_feature_map,
    select_feature_columns_for_group,
)


def _fit_one_spec(
    pipe: Any,
    grid: dict[str, list[Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    scoring: str,
    n_jobs: int,
) -> Any:
    """Fit a pipeline directly or via GroupKFold GridSearchCV on training cutters."""
    if not grid:
        pipe.fit(X_train, y_train)
        return pipe
    n_splits = len(np.unique(groups_train))
    gkf = GroupKFold(n_splits=n_splits)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        cv=list(gkf.split(X_train, y_train, groups_train)),
        scoring=scoring,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def run_sensor_ablation(
    df: pd.DataFrame,
    feature_names: list[str],
    best_reg_name: str,
    best_cls_name: str,
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate best regression & classification algorithms across all 5 sensor groups in LOCO."""
    cutters = sorted(df["cutter"].unique().tolist())
    fold_rows: list[dict[str, Any]] = []

    for group_name in SENSOR_GROUPS:
        cols = select_feature_columns_for_group(feature_names, group_name)
        print(f"  [Ablation] group={group_name} ({len(cols)} features)...", flush=True)

        for test_cutter in cutters:
            train_df = df[df["cutter"] != test_cutter]
            test_df = df[df["cutter"] == test_cutter]
            assert set(train_df["cutter"]).isdisjoint(set(test_df["cutter"]))

            X_tr = train_df[cols].to_numpy(dtype=np.float64)
            X_te = test_df[cols].to_numpy(dtype=np.float64)
            groups_tr = train_df["cutter"].to_numpy()

            # Regression ablation
            reg_pipe, reg_grid = build_regression_specs(random_state=random_state, n_jobs=1)[best_reg_name]
            reg_est = _fit_one_spec(
                reg_pipe,
                reg_grid,
                X_tr,
                train_df["wear_um"].to_numpy(dtype=np.float64),
                groups_tr,
                scoring="neg_mean_absolute_error",
                n_jobs=n_jobs,
            )
            reg_pred = reg_est.predict(X_te)
            _, reg_cut_m = aggregate_regression_by_cut(test_df, reg_pred)

            # Classification ablation
            cls_pipe, cls_grid = build_classification_specs(random_state=random_state, n_jobs=1)[best_cls_name]
            y_tr_cls_id = np.array([CLASS_TO_ID[str(c)] for c in train_df["wear_class"]], dtype=np.int64)
            cls_est = _fit_one_spec(
                cls_pipe,
                cls_grid,
                X_tr,
                y_tr_cls_id,
                groups_tr,
                scoring="f1_macro",
                n_jobs=n_jobs,
            )
            target_ids = [CLASS_TO_ID[c] for c in CLASS_ORDER]
            proba = align_proba_columns(cls_est.predict_proba(X_te), cls_est.classes_, target_ids)
            _, cls_cut_m = aggregate_classification_by_cut(test_df, proba, CLASS_ORDER)

            fold_rows.append(
                {
                    "sensor_group": group_name,
                    "n_features": len(cols),
                    "test_cutter": test_cutter,
                    "reg_model": best_reg_name,
                    "cls_model": best_cls_name,
                    "cut_mae": reg_cut_m["mae"],
                    "cut_rmse": reg_cut_m["rmse"],
                    "cut_r2": reg_cut_m["r2"],
                    "cut_accuracy": cls_cut_m["accuracy"],
                    "cut_macro_f1": cls_cut_m["macro_f1"],
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    summary_rows: list[dict[str, Any]] = []
    for group_name in SENSOR_GROUPS:
        sub = fold_df[fold_df["sensor_group"] == group_name]
        summary_rows.append(
            {
                "sensor_group": group_name,
                "n_features": int(sub["n_features"].iloc[0]),
                "reg_model": best_reg_name,
                "cls_model": best_cls_name,
                "cut_mae_mean": float(sub["cut_mae"].mean()),
                "cut_mae_std": float(sub["cut_mae"].std(ddof=0)),
                "cut_rmse_mean": float(sub["cut_rmse"].mean()),
                "cut_r2_mean": float(sub["cut_r2"].mean()),
                "cut_accuracy_mean": float(sub["cut_accuracy"].mean()),
                "cut_macro_f1_mean": float(sub["cut_macro_f1"].mean()),
                "cut_macro_f1_std": float(sub["cut_macro_f1"].std(ddof=0)),
            }
        )
    return pd.DataFrame(summary_rows), fold_df


def compute_feature_importance_analysis(
    df: pd.DataFrame,
    feature_names: list[str],
    cfg: dict[str, Any],
    best_reg_model_name: str,
    demo_test_cutter: str = "c6",
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Compute RF impurity importance (mean LOCO) and held-out permutation importance."""
    cutters = sorted(df["cutter"].unique().tolist())
    plain_map = get_plain_english_feature_map(cfg)

    rf_imp_folds: list[np.ndarray] = []
    perm_demo_scores = np.zeros(len(feature_names), dtype=np.float64)
    perm_loco_folds: list[np.ndarray] = []

    for test_cutter in cutters:
        print(f"  [Importance] RF impurity fold test={test_cutter}...", flush=True)
        train_df = df[df["cutter"] != test_cutter]
        test_df = df[df["cutter"] == test_cutter]
        assert set(train_df["cutter"]).isdisjoint(set(test_df["cutter"]))

        X_tr = train_df[feature_names].to_numpy(dtype=np.float64)
        y_tr = train_df["wear_um"].to_numpy(dtype=np.float64)
        X_te = test_df[feature_names].to_numpy(dtype=np.float64)
        y_te = test_df["wear_um"].to_numpy(dtype=np.float64)
        groups_tr = train_df["cutter"].to_numpy()

        # 1. RF impurity importance on each LOCO fold.
        rf_pipe, rf_grid = build_regression_specs(random_state=random_state, n_jobs=1)["RandomForestRegressor"]
        rf_est = _fit_one_spec(
            rf_pipe,
            rf_grid,
            X_tr,
            y_tr,
            groups_tr,
            scoring="neg_mean_absolute_error",
            n_jobs=n_jobs,
        )
        rf_imp_folds.append(rf_est.named_steps["model"].feature_importances_)

        # 2. Permutation importance on the held-out demo cutter (c6) using the best regressor.
        if test_cutter == demo_test_cutter:
            print(f"  [Importance] Permutation importance on held-out {test_cutter} ({best_reg_model_name})...", flush=True)
            if best_reg_model_name == "RandomForestRegressor":
                perm_est = rf_est
            else:
                b_pipe, b_grid = build_regression_specs(random_state=random_state, n_jobs=1)[best_reg_model_name]
                perm_est = _fit_one_spec(
                    b_pipe,
                    b_grid,
                    X_tr,
                    y_tr,
                    groups_tr,
                    scoring="neg_mean_absolute_error",
                    n_jobs=n_jobs,
                )

            perm = permutation_importance(
                perm_est,
                X_te,
                y_te,
                scoring="neg_mean_absolute_error",
                n_repeats=3,
                random_state=random_state,
                n_jobs=1,
            )
            perm_demo_scores = perm.importances_mean
            perm_loco_folds.append(perm.importances_mean)

    mean_rf_imp = np.mean(rf_imp_folds, axis=0)
    mean_perm_loco = np.mean(perm_loco_folds, axis=0)

    out = pd.DataFrame(
        {
            "feature": feature_names,
            "plain_name": [plain_map.get(f, f) for f in feature_names],
            "channel": [f.split("_")[0] if not f.startswith("AE_rms_") else "AE_rms" for f in feature_names],
            "rf_impurity_importance": mean_rf_imp,
            "perm_importance_heldout_mae_increase": perm_demo_scores,
            "perm_importance_loco_mean_mae_increase": mean_perm_loco,
        }
    )
    return out.sort_values("rf_impurity_importance", ascending=False).reset_index(drop=True)
