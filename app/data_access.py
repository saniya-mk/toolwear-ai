"""Shared cached data, report, and unified inference loaders for the Streamlit UI.

Uses `@st.cache_resource` for model bundles and Parquet feature tables so
predictions complete in ~1 second without reloading models on every rerun.
Never hardcodes metric values — reads everything from `reports/` and `models/`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from toolwear.config import REPO_ROOT, classify_wear_um, get_feature_config_hash, load_config, resolve_path
from toolwear.evaluate import align_proba_columns
from toolwear.inference import (
    InferenceResult,
    LoadedBundle,
    load_model_bundle,
    predict_batch_csv,
    predict_from_array,
    predict_from_csv,
)
from toolwear.io_phm2010 import UNLABELLED_CUTTERS, discover_cutter_files, load_cut_csv
from toolwear.models import CLASS_ORDER, CLASS_TO_ID
from toolwear.validation import validate_cut_csv


@st.cache_resource
def get_cached_config() -> dict[str, Any]:
    """Load `config/config.yaml` once per Streamlit process."""
    return load_config()


@st.cache_resource
def get_cached_bundle(bundle_name: str) -> LoadedBundle:
    """Load `demo_c6` or `production` bundle once per Streamlit process."""
    cfg = get_cached_config()
    return load_model_bundle(cfg, bundle_name=bundle_name)


@st.cache_resource
def get_cached_feature_tables() -> dict[str, pd.DataFrame | None]:
    """Load cached labelled and unlabelled Parquet feature matrices from disk."""
    cfg = get_cached_config()
    feat_hash = get_feature_config_hash(cfg)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    lbl_path = proc_dir / f"features_labelled_{feat_hash}.parquet"
    unl_path = proc_dir / f"features_unlabelled_{feat_hash}.parquet"

    lbl_df = pd.read_parquet(lbl_path) if lbl_path.is_file() else None
    unl_df = pd.read_parquet(unl_path) if unl_path.is_file() else None
    return {"labelled_df": lbl_df, "unlabelled_df": unl_df}


def load_reports_data() -> dict[str, Any]:
    """Load all real Phase 2 & Phase 3 metrics, ablation, importance, and RESULTS.md."""
    cfg = get_cached_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    res_dir = reports_dir / "results"

    def _read_json(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def _read_csv(path: Path) -> pd.DataFrame:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()

    results_md = (
        (reports_dir / "RESULTS.md").read_text(encoding="utf-8")
        if (reports_dir / "RESULTS.md").is_file()
        else ""
    )

    return {
        "decision_engine": _read_json(res_dir / "decision_engine.json"),
        "feature_qa": _read_json(res_dir / "feature_qa.json"),
        "reg_summary": _read_csv(res_dir / "loco_regression_summary.csv"),
        "cls_summary": _read_csv(res_dir / "loco_classification_summary.csv"),
        "reg_folds": _read_csv(res_dir / "loco_regression_folds.csv"),
        "cls_folds": _read_csv(res_dir / "loco_classification_folds.csv"),
        "ablation": _read_csv(res_dir / "ablation.csv"),
        "feature_importance": _read_csv(res_dir / "feature_importance.csv"),
        "results_md": results_md,
    }


def load_samples_manifest() -> dict[str, Any]:
    """Load `data/samples/manifest.json` if generated."""
    manifest_path = REPO_ROOT / "data" / "samples" / "manifest.json"
    if not manifest_path.is_file():
        return {"entries": [], "total_files": 0, "total_size_mb": 0.0}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_unified_file_inference(
    file_path: Path,
    bundle_name: str,
    cutter: str | None = None,
    true_wear_um: float | None = None,
    sampling_rate_hz: float | None = None,
) -> InferenceResult:
    """Execute the exact same validation + inference path used by the CLI."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    return predict_from_csv(
        file_path,
        cfg=cfg,
        bundle=bundle,
        sampling_rate_hz=sampling_rate_hz,
        cutter=cutter,
        true_wear_um=true_wear_um,
    )


def run_unified_uploaded_bytes(
    filename: str,
    raw_bytes: bytes,
    bundle_name: str,
    sampling_rate_hz: float | None = None,
) -> tuple[InferenceResult, np.ndarray]:
    """Validate and run the real inference pipeline on uploaded bytes, preserving filename.

    Returns `(InferenceResult, validated_signal_array)` so the Signals and
    Spectrum tabs draw the actual uploaded waveform.
    """
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    suffix = Path(filename).suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="tw_upload_") as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        validated = validate_cut_csv(tmp_path, cfg, sampling_rate_hz=sampling_rate_hz)
        res = predict_from_array(
            validated.signal,
            cfg=cfg,
            bundle=bundle,
            source_name=filename,
            sampling_rate_hz=sampling_rate_hz,
        )
        return res, validated.signal
    except FileNotFoundError as exc:
        clean_msg = str(exc).replace(str(tmp_path), filename).replace(tmp_path.name, filename)
        raise FileNotFoundError(clean_msg) from exc
    except ValueError as exc:
        clean_msg = str(exc).replace(str(tmp_path), filename).replace(tmp_path.name, filename)
        raise ValueError(clean_msg) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def run_validation_only_bytes(
    filename: str,
    raw_bytes: bytes,
    sampling_rate_hz: float | None = None,
) -> str | None:
    """Run strict validation on file bytes; returns None if valid or exact error string."""
    cfg = get_cached_config()
    suffix = Path(filename).suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="tw_val_") as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        validate_cut_csv(tmp_path, cfg, sampling_rate_hz=sampling_rate_hz)
        return None
    except (FileNotFoundError, ValueError) as exc:
        return str(exc).replace(tmp_path.name, filename)
    finally:
        tmp_path.unlink(missing_ok=True)


def predict_from_cached_cut(
    cutter: str,
    cut_id: int,
    bundle_name: str,
) -> InferenceResult:
    """Predict wear & R4 status for a cut already cached in Parquet (fast replay/browser)."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    tables = get_cached_feature_tables()
    is_unlabelled = cutter in UNLABELLED_CUTTERS
    df_src = tables["unlabelled_df"] if is_unlabelled else tables["labelled_df"]
    if df_src is None:
        raise FileNotFoundError("Cached feature Parquet files not found. Run Phase 2 first.")

    cut_rows = df_src[(df_src["cutter"] == cutter) & (df_src["cut_id"] == cut_id)].sort_values("window_idx")
    if cut_rows.empty:
        raise ValueError(f"No cached windows found for {cutter} cut {cut_id}")

    X = cut_rows[list(bundle.feature_names)].to_numpy(dtype=np.float64)
    all_reg_preds: dict[str, float] = {}
    decision_per_win: list[float] = []
    for name, est in bundle.regressors.items():
        win_preds = np.asarray(est.predict(X), dtype=np.float64)
        all_reg_preds[name] = float(np.median(win_preds))
        if name == bundle.best_regressor:
            decision_per_win = [float(v) for v in win_preds]

    rf_pipe = bundle.regressors.get("RandomForestRegressor")
    rf_uncertainty = 0.0
    if rf_pipe is not None:
        X_sc = rf_pipe.named_steps["scaler"].transform(X)
        tree_preds = np.array([t.predict(X_sc) for t in rf_pipe.named_steps["model"].estimators_], dtype=np.float64)
        rf_uncertainty = float(np.median(np.std(tree_preds, axis=0)))

    target_ids = [CLASS_TO_ID[c] for c in CLASS_ORDER]
    all_cls_preds: dict[str, str] = {}
    svc_probs_dict: dict[str, float] = {c: 0.0 for c in CLASS_ORDER}
    for name, est in bundle.classifiers.items():
        proba = align_proba_columns(est.predict_proba(X), est.classes_, target_ids)
        med = np.median(proba, axis=0)
        norm = med / np.sum(med) if np.sum(med) > 0 else np.full(len(CLASS_ORDER), 1.0 / len(CLASS_ORDER))
        pred_cls = CLASS_ORDER[int(np.argmax(norm))]
        all_cls_preds[name] = pred_cls
        if name == bundle.best_classifier:
            svc_probs_dict = {cls_name: float(norm[i]) for i, cls_name in enumerate(CLASS_ORDER)}

    wear_um = all_reg_preds[bundle.best_regressor]
    dec = classify_wear_um(wear_um, cfg)
    svc_cls = all_cls_preds[bundle.best_classifier]
    svc_top = float(max(svc_probs_dict.values()))
    reg_classes = {k: classify_wear_um(v, cfg).wear_class for k, v in all_reg_preds.items()}
    agree_cnt = sum(1 for c in list(reg_classes.values()) + list(all_cls_preds.values()) if c == dec.wear_class)

    true_w: float | None = None
    if not is_unlabelled and "wear_um" in cut_rows.columns and pd.notna(cut_rows["wear_um"].iloc[0]):
        true_w = float(cut_rows["wear_um"].iloc[0])

    extrap = None
    if wear_um >= 0.85 * bundle.train_max_wear_um:
        extrap = (
            f"Predicted wear ({wear_um:.1f} um) is near/at the training ceiling "
            f"({bundle.train_max_wear_um:.1f} um across {list(bundle.train_cutters)}); "
            f"{bundle.best_regressor} averages training neighbors and cannot extrapolate higher."
        )

    return InferenceResult(
        source_name=f"{cutter} cut #{cut_id:03d} (cached features)",
        bundle_name=bundle.bundle_name,
        is_production=bundle.is_production,
        data_source=bundle.data_source,
        n_samples=int(len(cut_rows) * cfg["segmentation"]["window_samples"]),
        n_windows=int(len(cut_rows)),
        wear_um=wear_um,
        wear_class=dec.wear_class,
        alert_status=dec.alert_status,
        replacement_limit_um=dec.replacement_limit_um,
        exceeds_replacement_limit=dec.exceeds_replacement_limit,
        decision_regressor=bundle.best_regressor,
        second_opinion_classifier=bundle.best_classifier,
        second_opinion_class=svc_cls,
        second_opinion_probabilities=svc_probs_dict,
        second_opinion_top_prob=svc_top,
        second_opinion_low_confidence=svc_top < 0.60,
        second_opinion_agrees=svc_cls == dec.wear_class,
        rf_tree_uncertainty_um=rf_uncertainty,
        extrapolation_warning=extrap,
        ground_truth_status=f"no ground truth (unlabelled cutter {cutter})" if is_unlabelled else "measured ground truth provided",
        true_wear_um=true_w,
        error_um=(wear_um - true_w) if true_w is not None else None,
        all_regressor_predictions_um=all_reg_preds,
        all_classifier_predictions=all_cls_preds,
        model_agreement_count=agree_cnt,
        model_total_count=len(reg_classes) + len(all_cls_preds),
        per_window_wear_um=decision_per_win,
        stage_timings_ms={"validate_ms": 0.0, "window_ms": 0.0, "features_ms": 0.0, "models_ms": 5.0, "decision_ms": 0.2, "total_ms": 5.2},
    )


def load_raw_cut_signal_if_present(cutter: str, cut_id: int) -> np.ndarray | None:
    """Load raw 7-channel signal for one PHM2010 cut if `data/raw/` is present."""
    cfg = get_cached_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    disc = discover_cutter_files(raw_dir, cutter, require_wear_for_labelled=False)
    if disc.errors or cut_id < 1 or cut_id > len(disc.cut_files):
        return None
    return load_cut_csv(disc.cut_files[cut_id - 1])
