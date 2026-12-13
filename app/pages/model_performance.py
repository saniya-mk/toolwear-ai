"""Page 6: Model Performance — Raw vs. Baseline-Calibrated, Reference Baselines, Errors, Ablation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, make_loco_comparison_plotly
from app.data_access import get_cached_bundle, get_cached_config, load_reports_data
from app.theme import render_html, render_stat_card, render_top_badges
from toolwear.config import resolve_path


def render(bundle_name: str) -> None:
    """Render Model Performance purely from `reports/` CSV/JSON/Markdown artifacts."""
    cfg = get_cached_config()
    bundle = get_cached_bundle(bundle_name)
    reports = load_reports_data()
    dec = reports.get("decision_engine", {})
    reg_sum: pd.DataFrame = reports.get("reg_summary", pd.DataFrame())
    cls_sum: pd.DataFrame = reports.get("cls_summary", pd.DataFrame())
    reg_folds: pd.DataFrame = reports.get("reg_folds", pd.DataFrame())
    cls_folds: pd.DataFrame = reports.get("cls_folds", pd.DataFrame())
    ablation_df: pd.DataFrame = reports.get("ablation", pd.DataFrame())
    imp_df: pd.DataFrame = reports.get("feature_importance", pd.DataFrame())

    render_top_badges(dec.get("data_source", bundle.data_source), bundle.bundle_name, bundle.is_production)
    st.title("Model Performance (3-Fold LOCO)")

    if "synthetic" in str(dec.get("data_source", "")).lower():
        st.error("Metrics shown here were produced on synthetic fallback data, not real PHM2010 data.")

    if reg_sum.empty or cls_sum.empty:
        st.warning("No Phase 3 results found in `reports/results/`. Run `python scripts/run_training.py` first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Winning Variant", str(dec.get("winning_variant", "-")), "Selected by cut-level LOCO")
    with c2:
        render_stat_card("Best Regressor", str(dec.get("best_regressor", "-")), f"Cut MAE = {dec.get('best_reg_cut_mae_um', 0):.2f} um")
    with c3:
        render_stat_card("Best Classifier", str(dec.get("best_classifier", "-")), f"Cut Macro F1 = {dec.get('best_cls_cut_macro_f1', 0):.3f}")
    with c4:
        render_stat_card("Training Runtime", f"{dec.get('runtime_seconds', 0):.1f} s", "All 2 variants + ablation")

    st.subheader("1. Raw vs. Baseline-Calibrated & Reference Baselines")
    tab_reg, tab_cls, tab_folds = st.tabs(["Regression (MAE / RMSE / R2)", "Classification & Jump Errors", "Per-Fold Breakdown"])

    with tab_reg:
        st.plotly_chart(
            make_loco_comparison_plotly(
                reg_sum,
                metric_col="cut_mae_mean",
                err_col="cut_mae_std",
                title="Regression Cut-Level MAE (Raw vs. Baseline-Calibrated + Reference Baselines)",
                y_label="Cut MAE (um) — Lower is Better",
                y_cap=60.0,
            ),
            config=PLOTLY_CONFIG,
        )
        st.dataframe(reg_sum, hide_index=True)

    with tab_cls:
        st.plotly_chart(
            make_loco_comparison_plotly(
                cls_sum,
                metric_col="cut_macro_f1_mean",
                err_col="cut_macro_f1_std",
                title="Classification Cut-Level Macro F1 (Raw vs. Baseline-Calibrated + Reference Baselines)",
                y_label="Cut Macro F1 — Higher is Better",
            ),
            config=PLOTLY_CONFIG,
        )
        cls_display = cls_sum.copy()
        st.markdown("**Adjacent-Class Errors (`fresh<->moderate`, `moderate<->worn`) vs. Two-Class Jumps (`fresh<->worn`)**")
        st.dataframe(cls_display, hide_index=True)

    with tab_folds:
        st.markdown("**Per-Fold Regression Results**")
        st.dataframe(reg_folds, hide_index=True)
        st.markdown("**Per-Fold Classification Results**")
        st.dataframe(cls_folds, hide_index=True)

    fig_dir = resolve_path(cfg["paths"]["reports_dir"]) / "figures"
    st.subheader("2. Confusion Matrices & Parity Curves")
    col_p, col_cm = st.columns(2)
    with col_p:
        p_path = fig_dir / "parity_plots.png"
        if p_path.is_file():
            st.image(str(p_path), caption="Held-Out LOCO Parity & Demo c6 Trajectory")
    with col_cm:
        cm_path = fig_dir / "confusion_matrices.png"
        if cm_path.is_file():
            st.image(str(cm_path), caption="Cut-Level Confusion Matrices (SVC, raw)")

    st.subheader("3. Sensor Ablation & Top-15 Feature Importance")
    col_ab, col_imp = st.columns(2)
    with col_ab:
        if not ablation_df.empty:
            st.dataframe(ablation_df, hide_index=True)
        ab_img = fig_dir / "sensor_ablation.png"
        if ab_img.is_file():
            st.image(str(ab_img), caption="5-Group Sensor Ablation (LOCO)")
    with col_imp:
        if not imp_df.empty:
            st.dataframe(
                imp_df[["feature", "plain_name", "rf_impurity_importance", "perm_importance_heldout_mae_increase"]].head(15),
                hide_index=True,
            )
        imp_img = fig_dir / "feature_importance.png"
        if imp_img.is_file():
            st.image(str(imp_img), caption="RF Impurity & Held-Out Permutation Importance")

    render_html(
        '<div class="tw-card">'
        '<h4 style="margin-top:0;color:#ffb224;">Honest Notes & Limitations</h4>'
        '<ul style="color:#8b97ab;font-size:0.88rem;margin-bottom:0;">'
        '<li>Baseline calibration (first 30 cuts MAD) hurt generalization by amplifying low-variance fresh features at high wear; raw features won cleanly.</li>'
        '<li>LinearRegression and MLPRegressor fail to beat the plain-NumPy Cut-Number Linear baseline under raw LOCO due to collinearity and cutter extrapolation limits.</li>'
        '<li>KNeighborsRegressor beats the cut-number baseline overall, but cannot extrapolate above the maximum wear observed in training cutters.</li>'
        '<li>Choosing the winning model/variant across the same 3 LOCO folds is a mild form of selection on test data.</li>'
        '</ul></div>'
    )

    with st.expander("Full Generated reports/RESULTS.md"):
        st.markdown(reports.get("results_md", ""))
