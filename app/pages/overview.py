"""Page 1: Overview — Hero, real report KPIs, 7-stage stepper, and capability cards."""

from __future__ import annotations

import streamlit as st

from app.data_access import get_cached_bundle, load_reports_data
from app.theme import render_hero_banner, render_html, render_stat_card, render_stepper, render_top_badges


def render(bundle_name: str) -> None:
    """Render the Overview page using live metrics from `reports/`."""
    bundle = get_cached_bundle(bundle_name)
    reports = load_reports_data()
    dec = reports.get("decision_engine", {})
    fqa = reports.get("feature_qa", {})

    render_top_badges(dec.get("data_source", bundle.data_source), bundle.bundle_name, bundle.is_production)
    render_hero_banner(
        "Real-time CNC milling flank wear estimation from multi-sensor cutting force, vibration, and acoustic emission signals using course-list machine learning."
    )

    if "synthetic" in str(dec.get("data_source", "")).lower():
        render_html(
            '<div class="tw-card" style="border-color:rgba(255,77,94,0.5);">'
            '<strong style="color:#ff4d5e;">Synthetic Fallback Notice (Rule R2):</strong> '
            'Current metrics were generated from synthetic signals, not real PHM2010 data.</div>'
        )

    best_reg = dec.get("best_regressor", "-")
    reg_mae = dec.get("best_reg_cut_mae_um")
    reg_r2 = dec.get("best_reg_cut_r2")
    best_cls = dec.get("best_classifier", "-")
    cls_f1 = dec.get("best_cls_cut_macro_f1")
    cls_acc = dec.get("best_cls_cut_accuracy")
    n_feats = fqa.get("feature_count_per_window", len(bundle.feature_names))
    n_lbl_rows = (fqa.get("labelled_shape") or [0])[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            "Decision Regressor (LOCO)",
            f"{reg_mae:.2f} um" if reg_mae is not None else "-",
            f"{best_reg} | Cut R2 = {reg_r2:+.3f}" if reg_r2 is not None else best_reg,
        )
    with c2:
        render_stat_card(
            "2nd-Opinion Classifier",
            f"{cls_f1:.3f} F1" if cls_f1 is not None else "-",
            f"{best_cls} | Acc = {cls_acc * 100:.1f}%" if cls_acc is not None else best_cls,
        )
    with c3:
        render_stat_card(
            "Engineered Features",
            f"{n_feats} / win",
            f"{n_lbl_rows:,} labelled windows (c1, c4, c6)",
        )
    with c4:
        render_stat_card(
            "Dataset Demo Limit",
            f"{dec.get('runtime_seconds', 0):.0f}s train" if not bundle.regressors else "120.0 um",
            "Derived from pooled wear (Rule R4)",
        )

    st.subheader("7-Stage Signal-to-Alert Pipeline")
    stages = [
        ("1. Acquire", "7-ch @ 50 kHz"),
        ("2. Validate", "Strict schema/units"),
        ("3. Segment", "Steady cut + 10% skip"),
        ("4. Window", "8 x 0.1s (5000 pts)"),
        ("5. Features", "133 Time + FFT"),
        ("6. Predict", "KNN um + SVC check"),
        ("7. Alert", "R4 status decision"),
    ]
    render_stepper(stages, active_index=5)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        render_html(
            '<div class="tw-card"><h4 style="margin-top:0;color:#22d3c5;">Zero-Leakage LOCO</h4>'
            '<p style="color:#8b97ab;font-size:0.88rem;margin-bottom:0;">'
            'Cutters are never mixed between train and test. Every scaler and GroupKFold search fits on training cutters only; '
            'demo_c6 tests strictly on held-out cutter c6.</p></div>'
        )
    with col_b:
        render_html(
            '<div class="tw-card"><h4 style="margin-top:0;color:#ffb224;">Rule R4 Status Integrity</h4>'
            '<p style="color:#8b97ab;font-size:0.88rem;margin-bottom:0;">'
            'Predicted wear (um) maps deterministically to class (fresh/moderate/worn) and alert (healthy/monitor/replace) via one config function. '
            'SVC runs separately as a second opinion.</p></div>'
        )
    with col_c:
        render_html(
            '<div class="tw-card"><h4 style="margin-top:0;color:#ff7a1a;">Course-List ML & Honest Rig</h4>'
            '<p style="color:#8b97ab;font-size:0.88rem;margin-bottom:0;">'
            'Uses strictly scikit-learn course algorithms (no deep learning). '
            'The ESP32 MPU6050 + sound rig displays live vibration trends only and never feeds the 7-channel wear models.</p></div>'
        )
