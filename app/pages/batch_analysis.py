"""Page 3: Batch Analysis — Full tool-life curve, replace cut, RUL estimate, CSV export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_batch_wear_curve
from app.data_access import get_cached_bundle, get_cached_config
from app.theme import render_html, render_stat_card, render_top_badges
from toolwear.config import REPO_ROOT
from toolwear.inference import predict_batch_csv


def render(bundle_name: str) -> None:
    """Render the Batch Analysis page."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production, ["Demo limit: 120.0 um"])
    st.title("Batch Tool-Life Analysis")

    src_choice = st.radio("Batch Source", ["Built-in Held-Out c6 Batch (15 cuts)", "Upload Batch CSV"], horizontal=True)
    batch_df: pd.DataFrame | None = None

    if src_choice == "Built-in Held-Out c6 Batch (15 cuts)":
        batch_path = REPO_ROOT / "data" / "samples" / "c6_tool_life_batch.csv"
        if not batch_path.is_file():
            st.error("Built-in batch file `data/samples/c6_tool_life_batch.csv` missing. Run `scripts/make_test_samples.py`.")
            return
        batch_df = predict_batch_csv(batch_path, cfg=cfg, bundle=bundle)
    else:
        up = st.file_uploader("Upload Batch CSV (`cut_id`, 7 channels, optional `true_wear_um`)", type=["csv"])
        if up is None:
            st.info("Upload a batch CSV to compute the full wear curve and replacement cut.")
            return
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="tw_batch_") as tmp:
            tmp.write(up.getvalue())
            tmp_path = Path(tmp.name)
        try:
            batch_df = predict_batch_csv(tmp_path, cfg=cfg, bundle=bundle)
        except (FileNotFoundError, ValueError) as exc:
            clean_msg = str(exc).replace(str(tmp_path), up.name).replace(tmp_path.name, up.name)
            st.error(f"Batch validation rejected `{up.name}`: {clean_msg}")
            return
        finally:
            tmp_path.unlink(missing_ok=True)

    if batch_df is None or batch_df.empty:
        return

    replace_rows = batch_df[batch_df["alert_status"] == "replace"]
    first_replace = int(replace_rows["cut_id"].iloc[0]) if not replace_rows.empty else None
    limit_um = float(cfg["labels"]["replacement_limit_um"])

    # Linear extrapolation estimate of remaining cuts to limit from last 5 cuts.
    tail = batch_df.sort_values("cut_id").tail(min(5, len(batch_df)))
    rul_str = "Limit reached" if first_replace is not None else "N/A"
    if first_replace is None and len(tail) >= 2:
        slope, intercept = np.polyfit(tail["cut_id"].to_numpy(dtype=float), tail["wear_um"].to_numpy(dtype=float), 1)
        if slope > 1e-3:
            est_cut = (limit_um - intercept) / slope
            rem = max(0.0, est_cut - float(tail["cut_id"].iloc[-1]))
            rul_str = f"~{rem:.0f} cuts"

    mae_str = "-"
    if batch_df["error_um"].notna().any():
        mae_str = f"{batch_df['error_um'].abs().mean():.2f} um"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Cuts Evaluated", str(len(batch_df)), f"Bundle: {bundle.bundle_name}")
    with c2:
        render_stat_card("First Replace Cut", f"Cut #{first_replace}" if first_replace is not None else "None yet", "Demo threshold = 120.0 um")
    with c3:
        render_stat_card("Remaining Life", rul_str, "Rough linear estimate, not a guarantee")
    with c4:
        render_stat_card("Batch MAE vs True", mae_str, "Measured true_wear_um" if mae_str != "-" else "No ground truth")

    st.plotly_chart(make_batch_wear_curve(batch_df, cfg, "Batch Tool-Life Wear Trajectory"), config=PLOTLY_CONFIG)

    render_html(
        '<div class="tw-card" style="padding:10px 14px;font-size:0.84rem;color:#8b97ab;">'
        '<strong>Notes:</strong> Remaining life is a <strong>rough linear estimate, not a guarantee</strong>. '
        'Late-life predictions are capped by the training wear range because KNeighborsRegressor averages training neighbors and cannot extrapolate higher. '
        'The 120.0 um limit is a dataset-derived demo threshold.</div>'
    )

    st.dataframe(batch_df, hide_index=True)
    st.download_button(
        "Download Batch Predictions CSV",
        data=batch_df.to_csv(index=False).encode("utf-8"),
        file_name="toolwear_batch_predictions.csv",
        mime="text/csv",
    )
