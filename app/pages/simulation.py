"""Page 4: Tool Life Simulation — Cut-by-cut replay on held-out cutter c6."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_batch_wear_curve, make_wear_gauge
from app.data_access import get_cached_bundle, get_cached_config, get_cached_feature_tables
from app.theme import render_status_banner, render_top_badges
from toolwear.config import classify_wear_um


@st.cache_data
def _precompute_heldout_replay(bundle_name: str, cutter: str = "c6") -> pd.DataFrame:
    """Compute cut-by-cut real predictions on the held-out cutter using cached features."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    tables = get_cached_feature_tables()
    df = tables["labelled_df"]
    if df is None:
        return pd.DataFrame()
    sub = df[df["cutter"] == cutter].sort_values(["cut_id", "window_idx"]).copy()
    X = sub[list(bundle.feature_names)].to_numpy(dtype=float)
    sub["y_pred_win"] = bundle.regressors[bundle.best_regressor].predict(X)
    cut_df = sub.groupby("cut_id", as_index=False).agg({"y_pred_win": "median", "wear_um": "first"})
    cut_df = cut_df.rename(columns={"wear_um": "true_wear_um", "y_pred_win": "wear_um"})
    decisions = [classify_wear_um(float(v), cfg) for v in cut_df["wear_um"]]
    cut_df["wear_class"] = [d.wear_class for d in decisions]
    cut_df["alert_status"] = [d.alert_status for d in decisions]
    return cut_df


def render(bundle_name: str) -> None:
    """Render the Tool Life Simulation replay page."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production, ["Replay: Held-out cutter c6"])
    st.title("Tool Life Simulation (Held-Out c6 Replay)")

    if bundle.is_production:
        st.warning("Switched to `production` bundle — c6 was in training. Switch to `demo_c6` for an unbiased held-out replay.")

    replay_df = _precompute_heldout_replay(bundle_name, cutter=str(cfg["evaluation"]["demo_test_cutter"]))
    if replay_df.empty:
        st.error("Cached features missing. Run Phase 2 first.")
        return

    max_idx = len(replay_df)
    if "sim_idx" not in st.session_state:
        st.session_state["sim_idx"] = 1
    if "sim_running" not in st.session_state:
        st.session_state["sim_running"] = False

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 2])
    if c1.button("Start / Resume"):
        st.session_state["sim_running"] = True
    if c2.button("Pause"):
        st.session_state["sim_running"] = False
    if c3.button("Step +10"):
        st.session_state["sim_running"] = False
        st.session_state["sim_idx"] = min(max_idx, st.session_state["sim_idx"] + 10)
    if c4.button("Reset"):
        st.session_state["sim_running"] = False
        st.session_state["sim_idx"] = 1
    speed = c5.select_slider("Replay Step Size", options=[1, 3, 5, 10, 20], value=5)

    cur_idx = st.slider("Current Cut Index", min_value=1, max_value=max_idx, value=int(st.session_state["sim_idx"]))
    st.session_state["sim_idx"] = cur_idx

    banner_slot = st.empty()
    col_l, col_r = st.columns([1.0, 1.5])
    gauge_slot = col_l.empty()
    curve_slot = col_r.empty()

    def _draw_frame(idx: int) -> None:
        sub = replay_df.iloc[:idx]
        cur = sub.iloc[-1]
        with banner_slot.container():
            render_status_banner(
                wear_um=float(cur["wear_um"]),
                wear_class=str(cur["wear_class"]),
                alert_status=str(cur["alert_status"]),
                limit_um=float(cfg["labels"]["replacement_limit_um"]),
                subtitle=f"Cut #{int(cur['cut_id'])} | Measured wear: {float(cur['true_wear_um']):.2f} um",
            )
        gauge_slot.plotly_chart(
            make_wear_gauge(float(cur["wear_um"]), cfg, str(cur["alert_status"])),
            config=PLOTLY_CONFIG,
            key=f"sim_gauge_{idx}",
        )
        curve_slot.plotly_chart(
            make_batch_wear_curve(sub, cfg, f"Growing Wear Curve through Cut #{int(cur['cut_id'])}"),
            config=PLOTLY_CONFIG,
            key=f"sim_curve_{idx}",
        )

    _draw_frame(cur_idx)

    if st.session_state["sim_running"] and cur_idx < max_idx:
        time.sleep(0.25)
        st.session_state["sim_idx"] = min(max_idx, cur_idx + int(speed))
        if st.session_state["sim_idx"] >= max_idx:
            st.session_state["sim_running"] = False
        st.rerun()
