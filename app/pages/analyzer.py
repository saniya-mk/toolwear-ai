"""Page 2: Analyzer — Sample library, dataset browser, CSV upload, and full diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_signals_plot, make_spectrum_plot, make_wear_gauge
from app.data_access import (
    get_cached_bundle,
    get_cached_config,
    get_cached_feature_tables,
    load_raw_cut_signal_if_present,
    load_samples_manifest,
    predict_from_cached_cut,
    run_unified_file_inference,
    run_unified_uploaded_bytes,
)
from app.theme import render_html, render_stat_card, render_status_banner, render_top_badges
from toolwear.config import REPO_ROOT, classify_wear_um
from toolwear.features import extract_windows_batch, get_feature_names
from toolwear.io_phm2010 import UNLABELLED_CUTTERS
from toolwear.segmentation import segment_and_window_cut
from toolwear.validation import validate_cut_csv


def _render_result_panel(
    res: Any,
    cfg: dict[str, Any],
    signal_arr: np.ndarray | None = None,
    feature_row_df: pd.DataFrame | None = None,
    is_cached_replay: bool = False,
) -> None:
    """Render the unified status banner, gauge, SVC second opinion, cross-check, and tabs."""
    render_status_banner(
        wear_um=res.wear_um,
        wear_class=res.wear_class,
        alert_status=res.alert_status,
        limit_um=res.replacement_limit_um,
        subtitle=f"Decision Regressor: {res.decision_regressor} | {res.ground_truth_status}",
    )

    if res.is_production:
        render_html(
            '<div class="tw-card" style="border-color:rgba(255,178,36,0.6);background:rgba(255,178,36,0.08);">'
            '<strong style="color:#ffb224;">Training-Set Warning:</strong> '
            'The <code>production</code> bundle was trained on all three labelled cutters (c1, c4, c6). '
            'Predictions on those cutters are NOT an unbiased held-out test.</div>'
        )

    if res.extrapolation_warning:
        render_html(
            f'<div class="tw-card" style="border-color:rgba(255,122,26,0.55);background:rgba(255,122,26,0.08);">'
            f'<strong style="color:#ff7a1a;">KNN Extrapolation Ceiling Note:</strong> {res.extrapolation_warning}</div>'
        )

    col_g, col_s = st.columns([1.15, 1.0])
    with col_g:
        st.plotly_chart(make_wear_gauge(res.wear_um, cfg, res.alert_status), config=PLOTLY_CONFIG)
    with col_s:
        conf_note = "LOW CONFIDENCE (< 0.60)" if res.second_opinion_low_confidence else "High confidence (>= 0.60)"
        agree_note = "AGREES with R4 decision" if res.second_opinion_agrees else "DISAGREES with R4 decision"
        agree_col = "#34d399" if res.second_opinion_agrees else "#ffb224"
        probs_str = " | ".join(f"{k}: {v:.3f}" for k, v in res.second_opinion_probabilities.items())
        render_html(
            f"""
            <div class="tw-card">
                <div style="color:#8b97ab;font-size:0.78rem;text-transform:uppercase;">Second Opinion ({res.second_opinion_classifier})</div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:1.55rem;font-weight:700;color:#22d3c5;">
                    {res.second_opinion_class.upper()} — top_prob={res.second_opinion_top_prob:.3f}
                </div>
                <div style="color:{agree_col};font-weight:600;font-size:0.86rem;margin:4px 0;">
                    {agree_note} | {conf_note}
                </div>
                <div class="tw-mono" style="color:#8b97ab;font-size:0.80rem;">{probs_str}</div>
            </div>
            """
        )

        m1, m2 = st.columns(2)
        with m1:
            win_word = "window" if res.n_windows == 1 else "windows"
            render_stat_card("RF Tree Spread (+/-)", f"{res.rf_tree_uncertainty_um:.2f} um", f"{res.n_windows} {win_word} evaluated")
        with m2:
            gt_val = f"{res.true_wear_um:.2f} um" if res.true_wear_um is not None else "No ground truth"
            gt_sub = f"Error: {res.error_um:+.2f} um" if res.error_um is not None else res.ground_truth_status
            render_stat_card("Ground Truth", gt_val, gt_sub)

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.markdown(f"**All-Model Cross-Check** (Agreement with R4 class: `{res.model_agreement_count}/{res.model_total_count}`)")
        rows = []
        for r_name, r_val in res.all_regressor_predictions_um.items():
            r_cls = classify_wear_um(r_val, cfg).wear_class
            rows.append({"Task": "Regression", "Model": r_name, "Prediction": f"{r_val:.2f} um", "Implied Class": r_cls})
        for c_name, c_cls in res.all_classifier_predictions.items():
            rows.append({"Task": "Classification", "Model": c_name, "Prediction": c_cls, "Implied Class": c_cls})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with c2:
        st.markdown("**Stage Latency Breakdown (ms)**")
        t_rows = [{"Stage": k, "Time (ms)": v} for k, v in res.stage_timings_ms.items()]
        st.dataframe(pd.DataFrame(t_rows), hide_index=True)

    tab_sig, tab_spec, tab_feat, tab_win = st.tabs(["Signals", "Spectrum", "Feature Table", "Per-Window"])
    with tab_sig:
        if signal_arr is not None:
            st.plotly_chart(make_signals_plot(signal_arr, float(cfg["data"]["sampling_rate_hz"])), config=PLOTLY_CONFIG)
        elif is_cached_replay:
            st.info("Raw waveform not loaded for cached cut replay (using cached 133 features for fast prediction).")
        else:
            st.info("No waveform array available for plotting.")
    with tab_spec:
        if signal_arr is not None:
            st.plotly_chart(
                make_spectrum_plot(signal_arr, float(cfg["data"]["sampling_rate_hz"]), int(cfg["features"]["fft_bands"])),
                config=PLOTLY_CONFIG,
            )
        elif is_cached_replay:
            st.info("Raw waveform not loaded for cached cut replay; enable 'Also load raw waveform from data/raw/' to inspect the FFT spectrum.")
        else:
            st.info("No waveform array available for spectrum plotting.")
    with tab_feat:
        if feature_row_df is not None:
            st.dataframe(feature_row_df, hide_index=True)
        elif signal_arr is not None:
            wins, _, _ = segment_and_window_cut(signal_arr, cfg) if signal_arr.shape[0] >= 40000 else (signal_arr[:5000][None, :, :], None, None)
            mat = extract_windows_batch(wins, cfg)
            fdf = pd.DataFrame(mat, columns=get_feature_names(cfg))
            st.dataframe(fdf.iloc[:, :20], hide_index=True)
    with tab_win:
        win_df = pd.DataFrame(
            {
                "Window #": list(range(1, len(res.per_window_wear_um) + 1)),
                f"{res.decision_regressor} (um)": [round(v, 2) for v in res.per_window_wear_um],
                "Window R4 Class": [classify_wear_um(v, cfg).wear_class for v in res.per_window_wear_um],
            }
        )
        st.dataframe(win_df, hide_index=True)


def render(bundle_name: str) -> None:
    """Render the Analyzer page with Sample Library, Dataset Browser, and Upload CSV."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production, ["Demo threshold: 120.0 um"])
    st.title("Wear Analyzer")

    mode = st.radio("Input Source", ["Sample Library", "Dataset Browser (PHM2010)", "Upload CSV"], horizontal=True)

    if mode == "Sample Library":
        manifest = load_samples_manifest()
        valid_entries = [e for e in manifest.get("entries", []) if e["expected_outcome"] == "accept" and e["kind"] == "single_cut"]
        if not valid_entries:
            st.warning("No valid single-cut sample files found in data/samples/manifest.json.")
            return
        names = [e["filename"] for e in valid_entries]
        default_idx = 0
        preselect = st.session_state.pop("analyzer_preselect_sample", None)
        if preselect in names:
            default_idx = names.index(preselect)
        chosen_name = st.selectbox("Select Sample File", names, index=default_idx)
        entry = next(e for e in valid_entries if e["filename"] == chosen_name)
        st.caption(entry["description"])

        fpath = REPO_ROOT / "data" / "samples" / chosen_name
        res = run_unified_file_inference(
            fpath,
            bundle_name=bundle_name,
            cutter=entry.get("cutter"),
            true_wear_um=entry.get("true_wear_um"),
        )
        sig = validate_cut_csv(fpath, cfg).signal
        _render_result_panel(res, cfg, signal_arr=sig)

    elif mode == "Dataset Browser (PHM2010)":
        tables = get_cached_feature_tables()
        lbl_df, unl_df = tables["labelled_df"], tables["unlabelled_df"]
        all_cutters = ["c6 (Held-Out Test)", "c1 (Training)", "c4 (Training)", "c2 (Unlabelled)", "c3 (Unlabelled)", "c5 (Unlabelled)"]
        choice = st.selectbox("Select Cutter", all_cutters)
        cutter_id = choice.split()[0]

        if cutter_id in ("c1", "c4") or (cutter_id == "c6" and bundle.is_production):
            st.warning(f"Cutter {cutter_id} was used to train bundle '{bundle.bundle_name}'. Results are NOT an unbiased test.")
        elif cutter_id in UNLABELLED_CUTTERS:
            st.info(f"Cutter {cutter_id} has no published ground-truth wear labels ('no ground truth').")

        src_df = unl_df if cutter_id in UNLABELLED_CUTTERS else lbl_df
        if src_df is None:
            st.error("Feature cache missing. Run `python scripts/build_features.py` first.")
            return
        avail_cuts = sorted(src_df[src_df["cutter"] == cutter_id]["cut_id"].unique().tolist())
        cut_id = st.slider("Cut Number", min_value=int(avail_cuts[0]), max_value=int(avail_cuts[-1]), value=int(avail_cuts[len(avail_cuts) // 2]))
        load_raw = st.checkbox("Also load raw waveform from data/raw/ (for Signal & Spectrum tabs)", value=False)

        res = predict_from_cached_cut(cutter_id, int(cut_id), bundle_name)
        cut_feats = src_df[(src_df["cutter"] == cutter_id) & (src_df["cut_id"] == int(cut_id))][["window_idx"] + list(bundle.feature_names)[:15]]
        sig = load_raw_cut_signal_if_present(cutter_id, int(cut_id)) if load_raw else None
        _render_result_panel(res, cfg, signal_arr=sig, feature_row_df=cut_feats, is_cached_replay=True)

    else:
        uploaded = st.file_uploader("Upload a 7-channel CNC sensor CSV (50 kHz)", type=["csv", "txt", "bin"])
        if uploaded is None:
            st.info("Upload a CSV with 7 columns (Fx, Fy, Fz, Vx, Vy, Vz, AE_rms) and >= 5,000 rows (0.1 s at 50 kHz).")
            return
        try:
            raw_bytes = uploaded.getvalue()
            res, sig = run_unified_uploaded_bytes(uploaded.name, raw_bytes, bundle_name=bundle_name)
            st.success(f"Validated and analyzed `{uploaded.name}` via the live inference pipeline.")
            _render_result_panel(res, cfg, signal_arr=sig, is_cached_replay=False)
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Validation rejected `{uploaded.name}`: {exc}")
