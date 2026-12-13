"""Evaluation metrics (window-level and cut-level), reference baselines, and Phase 3 plots.

Computes RMSE, MAE, R^2 for regression; accuracy, macro precision/recall/F1,
per-class metrics, confusion matrices, and adjacent-class vs. two-class jump
error counts for classification; plus plain-NumPy training-mean and cut-number
linear reference baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from toolwear.config import classify_wear_um
from toolwear.models import CLASS_ORDER


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return RMSE, MAE, and R^2 for a set of true and predicted wear values (um)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return {
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)),
    }


def compute_classification_metrics(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Return accuracy, macro P/R/F1, confusion matrix, and adjacent vs 2-class jump errors."""
    y_t = np.asarray(y_true, dtype=str)
    y_p = np.asarray(y_pred, dtype=str)

    cm = confusion_matrix(y_t, y_p, labels=CLASS_ORDER)
    n_total = int(len(y_t))
    # Adjacent errors: fresh<->moderate (0,1)/(1,0) and moderate<->worn (1,2)/(2,1).
    adjacent_errors = int(cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1])
    # Two-class jumps: fresh<->worn (0,2) and (2,0).
    two_class_jumps = int(cm[0, 2] + cm[2, 0])
    total_errors = adjacent_errors + two_class_jumps

    report = classification_report(
        y_t,
        y_p,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_precision": float(precision_score(y_t, y_p, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_t, y_p, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "n_samples": n_total,
        "total_errors": total_errors,
        "adjacent_errors": adjacent_errors,
        "two_class_jumps": two_class_jumps,
        "adjacent_error_rate": float(adjacent_errors / n_total) if n_total else 0.0,
        "two_class_jump_rate": float(two_class_jumps / n_total) if n_total else 0.0,
        "confusion_matrix": cm.tolist(),
        "per_class_report": {cls: report.get(cls, {}) for cls in CLASS_ORDER},
    }


def aggregate_regression_by_cut(
    test_meta_df: pd.DataFrame,
    y_pred_window: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Aggregate window-level regression predictions to cut-level via median."""
    df = test_meta_df[["cutter", "cut_id", "wear_um"]].copy()
    df["y_pred"] = np.asarray(y_pred_window, dtype=np.float64)
    cut_df = df.groupby(["cutter", "cut_id"], as_index=False).median()
    metrics = compute_regression_metrics(cut_df["wear_um"].to_numpy(), cut_df["y_pred"].to_numpy())
    return cut_df, metrics


def align_proba_columns(
    proba: np.ndarray,
    estimator_classes: Any,
    target_order: list[Any] = CLASS_ORDER,
) -> np.ndarray:
    """Reorder predict_proba columns from estimator.classes_ to target_order."""
    cls_list = list(estimator_classes)
    aligned = np.zeros((proba.shape[0], len(target_order)), dtype=np.float64)
    for out_idx, cls_name in enumerate(target_order):
        if cls_name in cls_list:
            aligned[:, out_idx] = proba[:, cls_list.index(cls_name)]
        elif str(cls_name) in [str(c) for c in cls_list]:
            str_list = [str(c) for c in cls_list]
            aligned[:, out_idx] = proba[:, str_list.index(str(cls_name))]
    return aligned


def aggregate_classification_by_cut(
    test_meta_df: pd.DataFrame,
    proba_window: np.ndarray,
    classes_order: list[str] = CLASS_ORDER,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate window-level class probabilities to cut-level via median probability + argmax."""
    df = test_meta_df[["cutter", "cut_id", "wear_class"]].copy()
    for idx, cls_name in enumerate(classes_order):
        df[f"prob_{cls_name}"] = proba_window[:, idx]

    prob_cols = [f"prob_{cls_name}" for cls_name in classes_order]
    cut_df = (
        df.groupby(["cutter", "cut_id"], as_index=False)
        .agg({"wear_class": "first", **{col: "median" for col in prob_cols}})
    )
    med_probs = cut_df[prob_cols].to_numpy(dtype=np.float64)
    pred_idx = np.argmax(med_probs, axis=1)
    cut_df["y_pred_class"] = [classes_order[i] for i in pred_idx]
    metrics = compute_classification_metrics(cut_df["wear_class"].to_numpy(), cut_df["y_pred_class"].to_numpy())
    return cut_df, metrics


def evaluate_numpy_reference_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute plain-NumPy training-mean and cut-number linear baselines (no extra libraries).

    Returns cut-level and window-level metrics for both reference baselines.
    """
    # Use cut-level training rows so cuts with fewer windows are weighted equally.
    train_cuts = train_df.groupby(["cutter", "cut_id"], as_index=False).agg(
        {"wear_um": "first", "wear_class": "first"}
    )
    test_cuts = test_df.groupby(["cutter", "cut_id"], as_index=False).agg(
        {"wear_um": "first", "wear_class": "first"}
    )

    # 1. Training-mean constant baseline (plain NumPy).
    train_mean_wear = float(np.mean(train_cuts["wear_um"].to_numpy(dtype=np.float64)))
    pred_mean_win = np.full(len(test_df), train_mean_wear, dtype=np.float64)
    pred_mean_cut = np.full(len(test_cuts), train_mean_wear, dtype=np.float64)

    # For classification, predict training majority class (plus wear->class check).
    counts = train_cuts["wear_class"].value_counts()
    majority_cls = str(counts.index[0])
    pred_cls_mean_win = np.full(len(test_df), majority_cls, dtype=object)
    pred_cls_mean_cut = np.full(len(test_cuts), majority_cls, dtype=object)

    # 2. Cut-number linear regression baseline: wear = slope * cut_id + intercept (plain NumPy OLS).
    x_tr = train_cuts["cut_id"].to_numpy(dtype=np.float64)
    y_tr = train_cuts["wear_um"].to_numpy(dtype=np.float64)
    design = np.column_stack([x_tr, np.ones_like(x_tr)])
    slope, intercept = np.linalg.lstsq(design, y_tr, rcond=None)[0]

    pred_cutno_win = slope * test_df["cut_id"].to_numpy(dtype=np.float64) + intercept
    pred_cutno_cut = slope * test_cuts["cut_id"].to_numpy(dtype=np.float64) + intercept
    pred_cls_cutno_win = np.array([classify_wear_um(v, cfg).wear_class for v in pred_cutno_win], dtype=object)
    pred_cls_cutno_cut = np.array([classify_wear_um(v, cfg).wear_class for v in pred_cutno_cut], dtype=object)

    return {
        "Baseline_TrainMean": {
            "regression_window": compute_regression_metrics(test_df["wear_um"].to_numpy(), pred_mean_win),
            "regression_cut": compute_regression_metrics(test_cuts["wear_um"].to_numpy(), pred_mean_cut),
            "classification_window": compute_classification_metrics(test_df["wear_class"].to_numpy(), pred_cls_mean_win),
            "classification_cut": compute_classification_metrics(test_cuts["wear_class"].to_numpy(), pred_cls_mean_cut),
            "cut_predictions": pred_cutno_cut * 0.0 + train_mean_wear,
        },
        "Baseline_CutNumberLinear": {
            "regression_window": compute_regression_metrics(test_df["wear_um"].to_numpy(), pred_cutno_win),
            "regression_cut": compute_regression_metrics(test_cuts["wear_um"].to_numpy(), pred_cutno_cut),
            "classification_window": compute_classification_metrics(test_df["wear_class"].to_numpy(), pred_cls_cutno_win),
            "classification_cut": compute_classification_metrics(test_cuts["wear_class"].to_numpy(), pred_cls_cutno_cut),
            "cut_predictions": pred_cutno_cut,
            "slope": float(slope),
            "intercept": float(intercept),
        },
    }


def plot_model_comparison(
    reg_summary_df: pd.DataFrame,
    cls_summary_df: pd.DataFrame,
    out_path: Path,
    data_source: str,
) -> None:
    """Plot cut-level MAE (regression) and Macro F1 (classification) across models & variants."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=150)

    # Panel 1: Cut-level Regression MAE (lower is better).
    ax = axes[0]
    models = reg_summary_df["model"].unique().tolist()
    x = np.arange(len(models))
    width = 0.36
    for i, variant in enumerate(["raw", "baseline_calibrated"]):
        sub = reg_summary_df[reg_summary_df["variant"] == variant].set_index("model").reindex(models)
        vals = sub["cut_mae_mean"].to_numpy()
        errs = sub["cut_mae_std"].to_numpy()
        offset = (-width / 2) if i == 0 else (width / 2)
        color = "#8b97ab" if variant == "raw" else "#22d3c5"
        ax.bar(x + offset, vals, width, yerr=errs, capsize=3, label=variant, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Cut-Level LOCO MAE (um) - Lower is Better")
    ax.set_title("Regression Models (3-Fold LOCO)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Cut-level Classification Macro F1 (higher is better).
    ax = axes[1]
    c_models = cls_summary_df["model"].unique().tolist()
    xc = np.arange(len(c_models))
    for i, variant in enumerate(["raw", "baseline_calibrated"]):
        sub = cls_summary_df[cls_summary_df["variant"] == variant].set_index("model").reindex(c_models)
        vals = sub["cut_macro_f1_mean"].to_numpy()
        errs = sub["cut_macro_f1_std"].to_numpy()
        offset = (-width / 2) if i == 0 else (width / 2)
        color = "#8b97ab" if variant == "raw" else "#ffb224"
        ax.bar(xc + offset, vals, width, yerr=errs, capsize=3, label=variant, color=color, alpha=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_models, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Cut-Level LOCO Macro F1 - Higher is Better")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Classification Models (3-Fold LOCO)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(f"Model Comparison: Raw vs. Baseline-Calibrated (source: {data_source})", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_parity_and_wear_curve(
    cut_preds_by_fold: dict[str, pd.DataFrame],
    best_reg_name: str,
    best_variant: str,
    out_path: Path,
    data_source: str,
) -> None:
    """Save predicted vs measured parity plot and per-cutter predicted curves for best regressor."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)
    colors = {"c1": "#22d3c5", "c4": "#ffb224", "c6": "#ff7a1a"}

    # Parity scatter across all 3 held-out LOCO cutters.
    ax0 = axes[0]
    all_max = 0.0
    for cutter, df in sorted(cut_preds_by_fold.items()):
        all_max = max(all_max, float(df["wear_um"].max()), float(df["y_pred"].max()))
        ax0.scatter(df["wear_um"], df["y_pred"], s=14, alpha=0.72, color=colors.get(cutter, "#34d399"), label=f"Held-out {cutter}")
    lim = max(50.0, all_max * 1.05)
    ax0.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal y = x")
    ax0.set_xlim(0, lim)
    ax0.set_ylim(0, lim)
    ax0.set_xlabel("Measured Mean Flank Wear (um)")
    ax0.set_ylabel("Predicted Cut-Median Wear (um)")
    ax0.set_title(f"Held-Out LOCO Parity ({best_reg_name}, {best_variant})")
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=8)

    # Cut-by-cut curve on the demo held-out cutter (c6).
    ax1 = axes[1]
    demo_cutter = "c6" if "c6" in cut_preds_by_fold else sorted(cut_preds_by_fold.keys())[-1]
    demo_df = cut_preds_by_fold[demo_cutter].sort_values("cut_id")
    ax1.plot(demo_df["cut_id"], demo_df["wear_um"], color="#34d399", linewidth=2.0, label=f"Measured ({demo_cutter})")
    ax1.plot(demo_df["cut_id"], demo_df["y_pred"], color="#ff7a1a", linewidth=1.6, alpha=0.9, label=f"Predicted ({best_reg_name})")
    ax1.set_xlabel("Cut Number")
    ax1.set_ylabel("Flank Wear (um)")
    ax1.set_title(f"Held-Out Cutter {demo_cutter} Wear Trajectory")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    fig.suptitle(f"Decision-Engine Regression Performance (source: {data_source})", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    cm_by_fold: dict[str, np.ndarray],
    best_cls_name: str,
    best_variant: str,
    out_path: Path,
    data_source: str,
) -> None:
    """Plot 3x3 cut-level confusion matrices for each held-out LOCO fold and pooled total."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cutters = sorted(cm_by_fold.keys())
    pooled_cm = sum(cm_by_fold[c] for c in cutters)
    panels = [(f"Held-out {c}", cm_by_fold[c]) for c in cutters] + [("Pooled LOCO", pooled_cm)]

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), dpi=150)
    for ax, (title, cm) in zip(axes, panels):
        ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=25, fontsize=8)
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels(CLASS_ORDER, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=9.5)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle(f"Cut-Level Confusion Matrices: {best_cls_name} ({best_variant}, source: {data_source})", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_ablation(
    ablation_df: pd.DataFrame,
    out_path: Path,
    data_source: str,
) -> None:
    """Save grouped bar chart of sensor ablation results (MAE & Macro F1)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    groups = ablation_df["sensor_group"].tolist()
    x = np.arange(len(groups))

    axes[0].bar(x, ablation_df["cut_mae_mean"], yerr=ablation_df["cut_mae_std"], capsize=3, color="#22d3c5")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Cut-Level LOCO MAE (um)")
    axes[0].set_title("Sensor Ablation — Regression")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, ablation_df["cut_macro_f1_mean"], yerr=ablation_df["cut_macro_f1_std"], capsize=3, color="#ffb224")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(groups, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Cut-Level LOCO Macro F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Sensor Ablation — Classification")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"Multi-Sensor Ablation Study (source: {data_source})", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    imp_df: pd.DataFrame,
    out_path: Path,
    data_source: str,
    top_n: int = 15,
) -> None:
    """Plot top-15 Random Forest impurity importance and held-out permutation importance."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=150)

    top_imp = imp_df.sort_values("rf_impurity_importance", ascending=False).head(top_n).iloc[::-1]
    axes[0].barh(top_imp["plain_name"], top_imp["rf_impurity_importance"], color="#22d3c5")
    axes[0].set_xlabel("Random Forest Impurity Importance (Mean LOCO)")
    axes[0].set_title(f"Top {top_n} Features — RF Impurity")
    axes[0].tick_params(axis="y", labelsize=7.5)
    axes[0].grid(True, axis="x", alpha=0.25)

    top_perm = imp_df.sort_values("perm_importance_heldout_mae_increase", ascending=False).head(top_n).iloc[::-1]
    axes[1].barh(top_perm["plain_name"], top_perm["perm_importance_heldout_mae_increase"], color="#ff7a1a")
    axes[1].set_xlabel("Permutation Importance on Held-Out Cutter (MAE increase, um)")
    axes[1].set_title(f"Top {top_n} Features — Held-Out Permutation")
    axes[1].tick_params(axis="y", labelsize=7.5)
    axes[1].grid(True, axis="x", alpha=0.25)

    fig.suptitle(f"Feature Importance Analysis (source: {data_source})", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
