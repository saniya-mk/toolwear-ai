"""Page 8: Live Rig — MPU6050 vibration + sound sensor indicator (NO current sensor, Rule R8)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_esp32_trend_chart
from app.data_access import get_cached_bundle
from app.theme import render_html, render_stat_card, render_top_badges
from toolwear.config import REPO_ROOT

REQUIRED_ESP32_COLS = (
    "timestamp_ms",
    "vib_rms_x",
    "vib_rms_y",
    "vib_rms_z",
    "vib_dom_hz",
    "sound_rms",
    "vib_mag_rms",
)


def _fetch_live_ingest_rows(url: str) -> tuple[pd.DataFrame | None, str]:
    """Fetch latest rows from `firmware/ingest_server.py` and report connection status cleanly."""
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", payload) if isinstance(payload, dict) else payload
        if isinstance(rows, list):
            if rows:
                return pd.DataFrame(rows), "connected"
            return None, "empty"
        return None, "bad_format"
    except Exception as exc:
        return None, f"offline: {exc}"


def render(bundle_name: str) -> None:
    """Render the ESP32 MPU6050 + Sound Sensor Live Rig indicator page."""
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production, ["Hardware: MPU6050 + Sound Sensor"])
    st.title("ESP32 Live Rig Monitor")

    render_html(
        '<div class="tw-card" style="border-color:rgba(255,178,36,0.55);background:rgba(255,178,36,0.08);">'
        '<strong style="color:#ffb224;">Honest Hardware Scope (Rule R8):</strong> '
        'The ESP32 rig uses an <strong>MPU6050 (3-axis vibration)</strong> and a <strong>sound sensor</strong> only (no current sensor). '
        'Because of channel count and sampling rate, it <strong>cannot</strong> feed the 7-channel PHM2010 wear models. '
        'This screen displays a <strong>vibration level trend indicator with a simple threshold — NOT a flank wear prediction in um</strong>.'
        '</div>'
    )

    feed_mode = st.radio(
        "ESP32 Data Source",
        ["Simulated Rig Log (SIMULATED)", "Upload ESP32 CSV", "Live Ingest Server Feed"],
        horizontal=True,
    )

    df: pd.DataFrame | None = None
    if feed_mode == "Simulated Rig Log (SIMULATED)":
        sim_path = REPO_ROOT / "data" / "samples" / "ESP32_SIMULATED_rig_log.csv"
        if sim_path.is_file():
            df = pd.read_csv(sim_path)
            st.info("Showing SIMULATED ESP32 log (`ESP32_SIMULATED_rig_log.csv`) for offline demonstration.")
        else:
            st.warning("Simulated ESP32 log missing. Run `python scripts/make_test_samples.py`.")
            return
    elif feed_mode == "Upload ESP32 CSV":
        up = st.file_uploader("Upload ESP32 FEATURE CSV", type=["csv"])
        if up is None:
            st.info(f"Expected columns: {', '.join(REQUIRED_ESP32_COLS)}")
            return
        try:
            df = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not parse ESP32 CSV `{up.name}`: {exc}")
            return
    else:
        col_url, col_btn = st.columns([4, 1])
        server_url = col_url.text_input("Ingest Server URL", value="http://127.0.0.1:5000/latest")
        col_btn.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        col_btn.button("Refresh Feed")
        df, feed_state = _fetch_live_ingest_rows(server_url)
        if df is None:
            if feed_state == "empty":
                st.info(
                    "Ingest server is running, but no ESP32 windows have been logged yet. "
                    "POST windows from the ESP32 or run `python scripts/simulate_esp32_post.py`."
                )
            else:
                st.warning(
                    f"Live ingest server is not running or unreachable at `{server_url}`. "
                    "Start it with `python firmware/ingest_server.py` (and optionally run "
                    "`python scripts/simulate_esp32_post.py`), or switch to Simulated Rig Log."
                )
            return

    missing_cols = [c for c in ("vib_rms_x", "vib_rms_y", "vib_rms_z", "vib_dom_hz") if c not in df.columns]
    if missing_cols or df.empty:
        st.error(f"ESP32 CSV missing required vibration columns {missing_cols}.")
        return

    df = df.copy()
    if "sound_rms" not in df.columns:
        df["sound_rms"] = 0.0
    if "vib_mag_rms" not in df.columns:
        df["vib_mag_rms"] = np.sqrt(df["vib_rms_x"] ** 2 + df["vib_rms_y"] ** 2 + df["vib_rms_z"] ** 2)

    base_n = min(10, len(df))
    baseline_vib = float(df["vib_mag_rms"].iloc[:base_n].median())
    default_thresh = round(baseline_vib * 1.25, 3)

    c_th, c_rep = st.columns([2, 1])
    vib_thresh = c_th.slider(
        "Vibration Indicator Threshold (g RMS)",
        min_value=0.050,
        max_value=max(0.500, round(float(df["vib_mag_rms"].max()) * 1.4, 3)),
        value=float(max(0.050, default_thresh)),
        step=0.001,
        format="%.3f",
    )
    replay_n = c_rep.slider("Replay Windows Shown", min_value=min(10, len(df)), max_value=len(df), value=len(df))
    view_df = df.iloc[:replay_n]

    latest_vib = float(view_df["vib_mag_rms"].iloc[-1])
    drift_pct = ((latest_vib - baseline_vib) / max(1e-6, baseline_vib)) * 100.0
    ind_state = "ELEVATED VIBRATION INDICATOR" if latest_vib > vib_thresh else "NORMAL VIBRATION INDICATOR"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_stat_card("Indicator State", ind_state, f"Threshold = {vib_thresh:.3f} g (NOT wear um)")
    with k2:
        render_stat_card("Latest Vib Mag RMS", f"{latest_vib:.4f} g", f"Baseline (first {base_n}): {baseline_vib:.4f} g")
    with k3:
        render_stat_card("Baseline Drift", f"{drift_pct:+.1f}%", f"Dom freq: {float(view_df['vib_dom_hz'].iloc[-1]):.1f} Hz")
    with k4:
        render_stat_card("Sound Sensor Level", f"{float(view_df['sound_rms'].iloc[-1]):.4f}", "Relative acoustic level (sound_rms)")

    st.plotly_chart(make_esp32_trend_chart(view_df, vib_thresh), config=PLOTLY_CONFIG)
    st.dataframe(view_df.tail(15), hide_index=True)
