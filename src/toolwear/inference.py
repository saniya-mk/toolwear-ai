"""Unified single-path inference engine: validate -> window -> features -> models -> decision.

Rule R4 holds by construction: the displayed wear class (`fresh`, `moderate`,
`worn`) and replacement alert (`healthy`, `monitor`, `replace`) are always
derived from one predicted wear value (`wear_um` from the decision-engine
regressor) via `toolwear.config.classify_wear_um`. The decision-engine
classifier (`SVC`) is evaluated alongside it as an independent second opinion
with an explicit agreement flag.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from toolwear.config import classify_wear_um, load_config, resolve_path
from toolwear.evaluate import align_proba_columns
from toolwear.features import extract_windows_batch, get_feature_names
from toolwear.io_phm2010 import UNLABELLED_CUTTERS, load_wear_table
from toolwear.models import CLASS_ORDER, CLASS_TO_ID, ID_TO_CLASS
from toolwear.segmentation import extract_windows, segment_and_window_cut
from toolwear.validation import EXPECTED_CHANNELS, validate_batch_csv, validate_cut_csv, validate_signal_array


@dataclass(frozen=True)
class LoadedBundle:
    """Deserialized model bundle and provenance metadata."""

    bundle_name: str
    is_production: bool
    train_cutters: tuple[str, ...]
    variant: str
    best_regressor: str
    best_classifier: str
    data_source: str
    regressors: dict[str, Any]
    classifiers: dict[str, Any]
    feature_names: tuple[str, ...]
    class_order: tuple[str, ...]
    train_max_wear_um: float


@dataclass(frozen=True)
class InferenceResult:
    """Structured prediction output for one cut or window recording."""

    source_name: str
    bundle_name: str
    is_production: bool
    data_source: str
    n_samples: int
    n_windows: int
    wear_um: float
    wear_class: str
    alert_status: str
    replacement_limit_um: float
    exceeds_replacement_limit: bool
    decision_regressor: str
    second_opinion_classifier: str
    second_opinion_class: str
    second_opinion_probabilities: dict[str, float]
    second_opinion_top_prob: float
    second_opinion_low_confidence: bool
    second_opinion_agrees: bool
    rf_tree_uncertainty_um: float
    extrapolation_warning: str | None
    ground_truth_status: str
    true_wear_um: float | None
    error_um: float | None
    all_regressor_predictions_um: dict[str, float]
    all_classifier_predictions: dict[str, str]
    model_agreement_count: int
    model_total_count: int
    per_window_wear_um: list[float]
    stage_timings_ms: dict[str, float]


def _compute_train_max_wear_um(cfg: dict[str, Any], train_cutters: tuple[str, ...]) -> float:
    """Compute highest wear seen in the bundle's training cutters for KNN ceiling checks."""
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    wear_mode = str(cfg["data"]["wear_target_mode"])
    max_val = 0.0
    for cutter in train_cutters:
        wear_path = raw_dir / cutter / f"{cutter}_wear.csv"
        if wear_path.is_file():
            df = load_wear_table(wear_path, mode=wear_mode)
            max_val = max(max_val, float(df["wear_um"].max()))
    if max_val <= 0.0:
        # Fallback if raw wear CSVs are not present (e.g. synthetic-only test environment).
        max_val = float(cfg["labels"]["replacement_limit_um"]) * 1.65
    return max_val


def load_model_bundle(
    cfg: dict[str, Any] | None = None,
    bundle_name: str | None = None,
) -> LoadedBundle:
    """Load `demo_c6` (default, held-out) or `production` bundle from `models/`."""
    active_cfg = cfg if cfg is not None else load_config()
    models_dir = resolve_path(active_cfg["paths"]["models_dir"])
    demo_name = f"demo_{active_cfg['evaluation']['demo_test_cutter']}"
    chosen = bundle_name or demo_name

    bundle_dir = models_dir / chosen
    pkl_path = bundle_dir / "models_bundle.pkl"
    meta_path = bundle_dir / "metadata.json"
    if not pkl_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Model bundle '{chosen}' not found in {bundle_dir}. Run Phase 3 training first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with pkl_path.open("rb") as handle:
        payload = pickle.load(handle)

    train_cutters = tuple(meta["train_cutters"])
    return LoadedBundle(
        bundle_name=str(meta["bundle_name"]),
        is_production=bool(meta["is_production"]),
        train_cutters=train_cutters,
        variant=str(meta["variant"]),
        best_regressor=str(meta["best_regressor"]),
        best_classifier=str(meta["best_classifier"]),
        data_source=str(meta["data_source"]),
        regressors=payload["regressors"],
        classifiers=payload["classifiers"],
        feature_names=tuple(payload["feature_names"]),
        class_order=tuple(payload.get("class_order", CLASS_ORDER)),
        train_max_wear_um=_compute_train_max_wear_um(active_cfg, train_cutters),
    )


def _window_validated_signal(signal: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Convert a validated signal `(N, 7)` into non-overlapping `(W, 5000, 7)` windows."""
    win_samples = int(cfg["segmentation"]["window_samples"])
    k_windows = int(cfg["segmentation"]["windows_per_cut"])
    n_samples = signal.shape[0]

    # Full-cut length: use steady-cut detection + 10% margin + quality filter.
    if n_samples >= win_samples * k_windows * 2:
        windows, _, _ = segment_and_window_cut(signal, cfg)
        if windows.shape[0] > 0:
            return windows

    # Single-window or medium multi-window file: slice evenly without dropping short clips.
    n_fit = min(k_windows, max(1, n_samples // win_samples))
    windows, _ = extract_windows(
        signal,
        start_idx=0,
        end_idx=n_samples,
        window_samples=win_samples,
        windows_per_cut=n_fit,
    )
    return windows


def _rf_tree_spread_um(rf_pipeline: Any, X: np.ndarray) -> float:
    """Compute median across windows of the standard deviation across RF trees."""
    scaler = rf_pipeline.named_steps["scaler"]
    rf_model = rf_pipeline.named_steps["model"]
    X_scaled = scaler.transform(X)
    tree_preds = np.array([tree.predict(X_scaled) for tree in rf_model.estimators_], dtype=np.float64)
    per_window_std = np.std(tree_preds, axis=0)
    return float(np.median(per_window_std))


def predict_from_array(
    signal: np.ndarray,
    cfg: dict[str, Any],
    bundle: LoadedBundle,
    source_name: str = "<array>",
    sampling_rate_hz: int | float | None = None,
    cutter: str | None = None,
    true_wear_um: float | None = None,
) -> InferenceResult:
    """Run unified inference pipeline on an in-memory 7-channel array."""
    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    validated = validate_signal_array(signal, cfg, source_name=source_name, sampling_rate_hz=sampling_rate_hz)
    validate_ms = (time.perf_counter() - t0) * 1000.0

    return _predict_validated_signal(
        validated_signal=validated.signal,
        n_samples=validated.n_samples,
        source_name=source_name,
        cfg=cfg,
        bundle=bundle,
        validate_ms=validate_ms,
        t_total0=t_total0,
        cutter=cutter,
        true_wear_um=true_wear_um,
    )


def predict_from_csv(
    csv_path: Path,
    cfg: dict[str, Any] | None = None,
    bundle: LoadedBundle | None = None,
    bundle_name: str | None = None,
    sampling_rate_hz: int | float | None = None,
    cutter: str | None = None,
    true_wear_um: float | None = None,
) -> InferenceResult:
    """Run unified inference pipeline on a CSV file (`validate -> window -> features -> models -> decision`)."""
    active_cfg = cfg if cfg is not None else load_config()
    active_bundle = bundle if bundle is not None else load_model_bundle(active_cfg, bundle_name=bundle_name)
    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    validated = validate_cut_csv(csv_path, active_cfg, sampling_rate_hz=sampling_rate_hz)
    validate_ms = (time.perf_counter() - t0) * 1000.0

    return _predict_validated_signal(
        validated_signal=validated.signal,
        n_samples=validated.n_samples,
        source_name=validated.source_name,
        cfg=active_cfg,
        bundle=active_bundle,
        validate_ms=validate_ms,
        t_total0=t_total0,
        cutter=cutter,
        true_wear_um=true_wear_um,
    )


def _predict_validated_signal(
    validated_signal: np.ndarray,
    n_samples: int,
    source_name: str,
    cfg: dict[str, Any],
    bundle: LoadedBundle,
    validate_ms: float,
    t_total0: float,
    cutter: str | None = None,
    true_wear_um: float | None = None,
) -> InferenceResult:
    """Execute window -> features -> models -> decision on already-validated signal."""
    # 2. Window
    t0 = time.perf_counter()
    windows = _window_validated_signal(validated_signal, cfg)
    window_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Features (strictly matching bundle.feature_names)
    t0 = time.perf_counter()
    expected_names = get_feature_names(cfg)
    if tuple(expected_names) != bundle.feature_names:
        raise ValueError("Feature schema mismatch between config.yaml and saved model bundle.")
    X = extract_windows_batch(windows, cfg).astype(np.float64)
    features_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Models (decision regressor + all 6 regressors + SVC second opinion + all 6 classifiers)
    t0 = time.perf_counter()
    all_reg_preds: dict[str, float] = {}
    decision_per_window: list[float] = []
    for name, est in bundle.regressors.items():
        win_preds = np.asarray(est.predict(X), dtype=np.float64)
        all_reg_preds[name] = float(np.median(win_preds))
        if name == bundle.best_regressor:
            decision_per_window = [float(v) for v in win_preds]

    rf_uncertainty = (
        _rf_tree_spread_um(bundle.regressors["RandomForestRegressor"], X)
        if "RandomForestRegressor" in bundle.regressors
        else 0.0
    )

    target_ids = [CLASS_TO_ID[c] for c in CLASS_ORDER]
    all_cls_preds: dict[str, str] = {}
    svc_probs_dict: dict[str, float] = {c: 0.0 for c in CLASS_ORDER}
    for name, est in bundle.classifiers.items():
        proba = align_proba_columns(est.predict_proba(X), est.classes_, target_ids)
        med_proba = np.median(proba, axis=0)
        p_sum = float(np.sum(med_proba))
        norm_proba = (med_proba / p_sum) if p_sum > 0 else np.full(len(CLASS_ORDER), 1.0 / len(CLASS_ORDER))
        pred_cls = CLASS_ORDER[int(np.argmax(norm_proba))]
        all_cls_preds[name] = pred_cls
        if name == bundle.best_classifier:
            svc_probs_dict = {cls_name: float(norm_proba[i]) for i, cls_name in enumerate(CLASS_ORDER)}
    models_ms = (time.perf_counter() - t0) * 1000.0

    # 5. Decision (Rule R4: single wear value -> config status function)
    t0 = time.perf_counter()
    wear_um = all_reg_preds[bundle.best_regressor]
    decision = classify_wear_um(wear_um, cfg)

    svc_class = all_cls_preds[bundle.best_classifier]
    svc_top_prob = float(max(svc_probs_dict.values())) if svc_probs_dict else 0.0
    svc_low_conf = svc_top_prob < 0.60
    svc_agrees = svc_class == decision.wear_class

    # Count how many of the 6 classifiers + 6 regressors (mapped via R4) agree with decision class.
    reg_classes = {k: classify_wear_um(v, cfg).wear_class for k, v in all_reg_preds.items()}
    agreement_count = sum(1 for c in list(reg_classes.values()) + list(all_cls_preds.values()) if c == decision.wear_class)
    total_count = len(reg_classes) + len(all_cls_preds)

    extrapolation_warning: str | None = None
    if wear_um >= 0.85 * bundle.train_max_wear_um:
        extrapolation_warning = (
            f"Predicted wear ({wear_um:.1f} um) is near/at the training ceiling "
            f"({bundle.train_max_wear_um:.1f} um across {list(bundle.train_cutters)}); "
            f"{bundle.best_regressor} averages training neighbors and cannot extrapolate higher."
        )

    if cutter is not None and cutter in UNLABELLED_CUTTERS and true_wear_um is None:
        gt_status = f"no ground truth (unlabelled cutter {cutter})"
    elif true_wear_um is None:
        gt_status = "no ground truth"
    else:
        gt_status = "measured ground truth provided"

    error_um = (wear_um - float(true_wear_um)) if true_wear_um is not None else None
    decision_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    return InferenceResult(
        source_name=source_name,
        bundle_name=bundle.bundle_name,
        is_production=bundle.is_production,
        data_source=bundle.data_source,
        n_samples=n_samples,
        n_windows=int(windows.shape[0]),
        wear_um=wear_um,
        wear_class=decision.wear_class,
        alert_status=decision.alert_status,
        replacement_limit_um=decision.replacement_limit_um,
        exceeds_replacement_limit=decision.exceeds_replacement_limit,
        decision_regressor=bundle.best_regressor,
        second_opinion_classifier=bundle.best_classifier,
        second_opinion_class=svc_class,
        second_opinion_probabilities=svc_probs_dict,
        second_opinion_top_prob=svc_top_prob,
        second_opinion_low_confidence=svc_low_conf,
        second_opinion_agrees=svc_agrees,
        rf_tree_uncertainty_um=rf_uncertainty,
        extrapolation_warning=extrapolation_warning,
        ground_truth_status=gt_status,
        true_wear_um=float(true_wear_um) if true_wear_um is not None else None,
        error_um=error_um,
        all_regressor_predictions_um=all_reg_preds,
        all_classifier_predictions=all_cls_preds,
        model_agreement_count=agreement_count,
        model_total_count=total_count,
        per_window_wear_um=decision_per_window,
        stage_timings_ms={
            "validate_ms": round(validate_ms, 2),
            "window_ms": round(window_ms, 2),
            "features_ms": round(features_ms, 2),
            "models_ms": round(models_ms, 2),
            "decision_ms": round(decision_ms, 2),
            "total_ms": round(total_ms, 2),
        },
    )


def predict_batch_csv(
    csv_path: Path,
    cfg: dict[str, Any] | None = None,
    bundle: LoadedBundle | None = None,
    bundle_name: str | None = None,
    sampling_rate_hz: int | float | None = None,
) -> pd.DataFrame:
    """Run unified inference across every `cut_id` in a batch tool-life CSV."""
    active_cfg = cfg if cfg is not None else load_config()
    active_bundle = bundle if bundle is not None else load_model_bundle(active_cfg, bundle_name=bundle_name)
    df = validate_batch_csv(csv_path, active_cfg, sampling_rate_hz=sampling_rate_hz)

    rows: list[dict[str, Any]] = []
    for cut_id, group in df.groupby("cut_id", sort=True):
        sig = group[list(EXPECTED_CHANNELS)].to_numpy(dtype=np.float32)
        true_w = float(group["true_wear_um"].iloc[0]) if "true_wear_um" in group.columns else None
        res = predict_from_array(
            sig,
            active_cfg,
            active_bundle,
            source_name=f"{Path(csv_path).name}#cut_{int(cut_id)}",
            sampling_rate_hz=sampling_rate_hz,
            true_wear_um=true_w,
        )
        rows.append(
            {
                "cut_id": int(cut_id),
                "wear_um": res.wear_um,
                "wear_class": res.wear_class,
                "alert_status": res.alert_status,
                "svc_second_opinion": res.second_opinion_class,
                "svc_agrees": res.second_opinion_agrees,
                "rf_uncertainty_um": res.rf_tree_uncertainty_um,
                "true_wear_um": res.true_wear_um,
                "error_um": res.error_um,
                "ground_truth_status": res.ground_truth_status,
            }
        )
    return pd.DataFrame(rows)
