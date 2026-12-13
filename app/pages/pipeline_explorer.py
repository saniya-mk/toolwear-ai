"""Page 5: Pipeline Explorer — Step through Sense, Window, Features, Models, Decide."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_signals_plot, make_spectrum_plot
from app.data_access import get_cached_bundle, get_cached_config, load_raw_cut_signal_if_present, predict_from_cached_cut
from app.theme import render_html, render_status_banner, render_stepper, render_top_badges
from toolwear.features import extract_windows_batch, get_feature_names
from toolwear.segmentation import segment_and_window_cut


def render(bundle_name: str) -> None:
    """Render the interactive 5-stage Pipeline Explorer."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production)
    st.title("Pipeline Explorer")

    stages = [
        ("Sense", "7-ch @ 50 kHz"),
        ("Window", "Steady + 10% skip"),
        ("Features", "133 Time + FFT"),
        ("Models", "KNN + SVC check"),
        ("Decide", "R4 Threshold Alert"),
    ]
    stage_names = [s[0] for s in stages]
    if "explorer_stage" not in st.session_state:
        st.session_state["explorer_stage"] = 0

    col_sel, col_cut = st.columns([2, 1])
    with col_sel:
        selected = st.radio("Active Stage", stage_names, index=int(st.session_state["explorer_stage"]), horizontal=True)
        active_idx = stage_names.index(selected)
        st.session_state["explorer_stage"] = active_idx
    with col_cut:
        cut_num = st.selectbox("Real Held-Out c6 Cut", [10, 115, 150, 230, 315], index=2)

    render_stepper(stages, active_index=active_idx)

    sig = load_raw_cut_signal_if_present("c6", int(cut_num))
    res = predict_from_cached_cut("c6", int(cut_num), bundle_name)

    if active_idx == 0:
        render_html('<div class="tw-card"><strong>Stage 1 — Sense:</strong> Raw 7-channel sensor recording (Fx, Fy, Fz [N], Vx, Vy, Vz [g], AE_rms [V]) sampled at 50,000 Hz.</div>')
        if sig is not None:
            st.plotly_chart(make_signals_plot(sig, 50000.0), config=PLOTLY_CONFIG)
        else:
            st.info("Raw PHM2010 files not mounted; showing cached metadata only.")
    elif active_idx == 1:
        render_html('<div class="tw-card"><strong>Stage 2 — Steady Detection & Windowing:</strong> Detects engaged pass via rolling force RMS, skips 10% margins at both ends, and extracts 8 non-overlapping 0.1 s (5,000-sample) windows.</div>')
        if sig is not None:
            wins, seg, spans = segment_and_window_cut(sig, cfg)
            st.write(f"Detected steady span: `[{seg.start_idx}, {seg.end_idx})` -> inner 10%-trimmed span: `[{seg.inner_start_idx}, {seg.inner_end_idx})` | Kept windows: `{wins.shape}`")
            st.dataframe(pd.DataFrame(spans, columns=["Start Sample", "End Sample"]), hide_index=True)
    elif active_idx == 2:
        render_html('<div class="tw-card"><strong>Stage 3 — Feature Engineering:</strong> Computes 9 time-domain + 10 AC FFT frequency-domain features per channel = 133 raw features per window.</div>')
        if sig is not None:
            wins, _, _ = segment_and_window_cut(sig, cfg)
            mat = extract_windows_batch(wins, cfg)
            st.dataframe(pd.DataFrame(mat, columns=get_feature_names(cfg)).iloc[:, :19], hide_index=True)
            st.plotly_chart(make_spectrum_plot(sig, 50000.0, 8), config=PLOTLY_CONFIG)
    elif active_idx == 3:
        render_html('<div class="tw-card"><strong>Stage 4 — Course-List Models:</strong> StandardScaler + KNeighborsRegressor estimates cut-median wear (um), while SVC provides an independent class second opinion.</div>')
        st.write(f"Decision Regressor (`{res.decision_regressor}`): **`{res.wear_um:.2f} um`** across `{res.n_windows}` windows.")
        st.write(f"Second Opinion (`{res.second_opinion_classifier}`): **`{res.second_opinion_class}`** (`top_prob={res.second_opinion_top_prob:.3f}`)")
        st.dataframe(pd.DataFrame([{"Regressor": k, "Wear (um)": round(v, 2)} for k, v in res.all_regressor_predictions_um.items()]), hide_index=True)
    else:
        render_html('<div class="tw-card"><strong>Stage 5 — Rule R4 Decision:</strong> Single predicted wear value passes through <code>classify_wear_um</code> so class and alert status never disagree.</div>')
        render_status_banner(res.wear_um, res.wear_class, res.alert_status, res.replacement_limit_um, f"Measured true wear: {res.true_wear_um:.2f} um" if res.true_wear_um else "No ground truth")
