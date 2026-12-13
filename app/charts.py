"""Plotly dark-theme charts for the ToolWearAI control-room dashboard.

Every chart uses `config={'displayModeBar': False}` when rendered in Streamlit
and shares the industrial control-room palette.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PLOTLY_CONFIG = {"displayModeBar": False}


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent dark glass control-room styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Rajdhani, sans-serif", size=18, color="#e8edf5")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,16,27,0.65)",
        font=dict(family="Inter, sans-serif", color="#e8edf5", size=12),
        margin=dict(l=48, r=24, t=48, b=42),
        legend=dict(bgcolor="rgba(16,24,39,0.7)", bordercolor="rgba(255,255,255,0.08)", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)")
    return fig


def make_wear_gauge(wear_um: float, cfg: dict[str, Any], alert_status: str) -> go.Figure:
    """Build a Plotly wear gauge with fresh/moderate/worn zones and 120 um demo threshold."""
    fresh_max = float(cfg["labels"]["thresholds_um"]["fresh_max"])
    mod_max = float(cfg["labels"]["thresholds_um"]["moderate_max"])
    max_axis = max(240.0, mod_max * 1.9, wear_um * 1.15)
    bar_color = {"healthy": "#34d399", "monitor": "#ffb224", "replace": "#ff4d5e"}.get(alert_status, "#ffb224")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=wear_um,
            number={"suffix": " um", "font": {"family": "JetBrains Mono, monospace", "size": 34, "color": bar_color}},
            title={"text": f"Predicted Flank Wear (Demo Threshold = {mod_max:.0f} um)", "font": {"size": 14, "color": "#8b97ab"}},
            gauge={
                "axis": {"range": [0, max_axis], "tickcolor": "#8b97ab"},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "rgba(16,24,39,0.8)",
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps": [
                    {"range": [0, fresh_max], "color": "rgba(52,211,153,0.18)"},
                    {"range": [fresh_max, mod_max], "color": "rgba(255,178,36,0.18)"},
                    {"range": [mod_max, max_axis], "color": "rgba(255,77,94,0.18)"},
                ],
                "threshold": {"line": {"color": "#ff4d5e", "width": 3}, "thickness": 0.8, "value": mod_max},
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=24, r=24, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8edf5"),
    )
    return fig


def make_signals_plot(signal: np.ndarray, sampling_rate_hz: float = 50000.0) -> go.Figure:
    """Plot zoomable 7-channel CNC sensor traces grouped into Force, Vibration, and AE."""
    step = max(1, signal.shape[0] // 2500)
    sig = signal[::step]
    t = np.arange(0, signal.shape[0], step) / float(sampling_rate_hz)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Cutting Force (Fx, Fy, Fz) [N]", "Vibration (Vx, Vy, Vz) [g]", "Acoustic Emission (AE_rms) [V]"),
    )
    for idx, (name, col) in enumerate((("Fx", "#22d3c5"), ("Fy", "#ffb224"), ("Fz", "#ff7a1a"))):
        fig.add_trace(go.Scatter(x=t, y=sig[:, idx], name=name, line=dict(width=1.2, color=col)), row=1, col=1)
    for idx, (name, col) in enumerate((("Vx", "#22d3c5"), ("Vy", "#ffb224"), ("Vz", "#34d399")), start=3):
        fig.add_trace(go.Scatter(x=t, y=sig[:, idx], name=name, line=dict(width=1.1, color=col)), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=sig[:, 6], name="AE_rms", line=dict(width=1.3, color="#ff4d5e")), row=3, col=1)

    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    return _apply_dark_layout(fig, "Multi-Sensor Signal Traces (Zoomable)", height=520)


def make_spectrum_plot(signal: np.ndarray, sampling_rate_hz: float = 50000.0, fft_bands: int = 8) -> go.Figure:
    """Plot AC FFT magnitude spectra for Fx, Vx, and AE_rms with 8 band lines."""
    n = min(signal.shape[0], 5000)
    win = signal[:n]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sampling_rate_hz))[1:]

    fig = go.Figure()
    for ch_idx, name, col in ((0, "Fx (N)", "#22d3c5"), (3, "Vx (g)", "#ffb224"), (6, "AE_rms (V)", "#ff7a1a")):
        x_ac = win[:, ch_idx].astype(np.float64) - float(np.mean(win[:, ch_idx]))
        mag = np.abs(np.fft.rfft(x_ac))[1:] / float(n)
        fig.add_trace(go.Scatter(x=freqs, y=np.log10(mag + 1e-8), name=name, line=dict(width=1.3, color=col)))

    nyq = sampling_rate_hz / 2.0
    for edge in np.linspace(0.0, nyq, num=fft_bands + 1)[1:-1]:
        fig.add_vline(x=float(edge), line_dash="dot", line_color="rgba(255,255,255,0.16)")

    fig.update_xaxes(title_text="Frequency (Hz)")
    fig.update_yaxes(title_text="log10 AC FFT Amplitude")
    return _apply_dark_layout(fig, "AC Frequency Spectrum & 8 FFT Bands", height=380)


def make_batch_wear_curve(batch_df: pd.DataFrame, cfg: dict[str, Any], title: str = "Predicted Tool-Life Wear Curve") -> go.Figure:
    """Plot batch or simulated cut-by-cut wear trajectory against demo thresholds."""
    fresh_max = float(cfg["labels"]["thresholds_um"]["fresh_max"])
    mod_max = float(cfg["labels"]["thresholds_um"]["moderate_max"])
    y_max = max(230.0, float(batch_df["wear_um"].max()) * 1.15)
    if "true_wear_um" in batch_df.columns and batch_df["true_wear_um"].notna().any():
        y_max = max(y_max, float(batch_df["true_wear_um"].max()) * 1.12)

    fig = go.Figure()
    fig.add_hrect(y0=0, y1=fresh_max, fillcolor="rgba(52,211,153,0.08)", line_width=0)
    fig.add_hrect(y0=fresh_max, y1=mod_max, fillcolor="rgba(255,178,36,0.08)", line_width=0)
    fig.add_hrect(y0=mod_max, y1=y_max, fillcolor="rgba(255,77,94,0.08)", line_width=0)

    fig.add_trace(
        go.Scatter(
            x=batch_df["cut_id"],
            y=batch_df["wear_um"],
            mode="lines+markers",
            name="Predicted Wear (KNN)",
            line=dict(color="#ff7a1a", width=2.4),
            marker=dict(size=5),
        )
    )
    if "true_wear_um" in batch_df.columns and batch_df["true_wear_um"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=batch_df["cut_id"],
                y=batch_df["true_wear_um"],
                mode="lines",
                name="Measured Wear (Ground Truth)",
                line=dict(color="#34d399", width=2.2, dash="dot"),
            )
        )

    fig.add_hline(y=fresh_max, line_dash="dash", line_color="#34d399", annotation_text=f"Fresh <= {fresh_max:.0f} um")
    fig.add_hline(y=mod_max, line_dash="dash", line_color="#ff4d5e", annotation_text=f"Demo Limit = {mod_max:.0f} um")

    fig.update_xaxes(title_text="Cut Number")
    fig.update_yaxes(title_text="Flank Wear (um)", range=[0, y_max])
    return _apply_dark_layout(fig, title, height=400)


def make_loco_comparison_plotly(
    df: pd.DataFrame,
    metric_col: str,
    err_col: str,
    title: str,
    y_label: str,
    y_cap: float | None = None,
) -> go.Figure:
    """Plot Raw vs. Baseline-Calibrated LOCO comparison across models and baselines."""
    fig = go.Figure()
    clipped_notes: list[tuple[str, float, str, int]] = []
    variant_styles = (
        ("raw", "#22d3c5", -15),
        ("baseline_calibrated", "#ffb224", 15),
    )
    for variant, color, x_shift in variant_styles:
        sub = df[df["variant"] == variant]
        y_actual = sub[metric_col].astype(float).tolist()
        err_actual = sub[err_col].astype(float).tolist() if err_col in sub.columns else [0.0] * len(sub)
        models = sub["model"].astype(str).tolist()

        if y_cap is not None:
            y_plot = [min(val, y_cap) for val in y_actual]
            # Suppress huge error bars on clipped bars so the axis stays readable.
            err_plot = [0.0 if val > y_cap else err for val, err in zip(y_actual, err_actual)]
            pattern_shapes = ["/" if val > y_cap else "" for val in y_actual]
            for mod_name, real_val in zip(models, y_actual):
                if real_val > y_cap:
                    clipped_notes.append((mod_name, real_val, color, x_shift))
        else:
            y_plot = y_actual
            err_plot = err_actual
            pattern_shapes = [""] * len(y_actual)

        customdata = list(zip(y_actual, err_actual))
        fig.add_trace(
            go.Bar(
                name=variant,
                x=models,
                y=y_plot,
                customdata=customdata,
                hovertemplate=(
                    f"%{{x}} ({variant})<br>"
                    "Mean: %{customdata[0]:.2f} ± %{customdata[1]:.2f}<extra></extra>"
                ),
                error_y=dict(type="data", array=err_plot, visible=True) if err_col in sub.columns else None,
                marker=dict(color=color, pattern=dict(shape=pattern_shapes)),
            )
        )

    fig.update_layout(barmode="group")
    if y_cap is not None:
        fig.add_hline(
            y=y_cap,
            line_dash="dot",
            line_color="rgba(255,255,255,0.28)",
            annotation_text=f"Y-axis capped at {y_cap:.0f} um (hatched bars annotated with actual MAE)",
            annotation_position="top left",
            annotation_font=dict(color="#8b97ab", size=11),
        )
        for mod_name, real_val, color, x_shift in clipped_notes:
            fig.add_annotation(
                x=mod_name,
                y=y_cap,
                xshift=x_shift,
                yshift=14,
                text=f"↑ {real_val:.1f} um",
                showarrow=False,
                font=dict(color=color, size=11, family="JetBrains Mono, monospace"),
                bgcolor="rgba(10,16,27,0.88)",
                bordercolor=color,
                borderwidth=1,
                borderpad=2,
            )
        fig.update_yaxes(title_text=y_label, range=[0, y_cap * 1.18])
    else:
        fig.update_yaxes(title_text=y_label)
    return _apply_dark_layout(fig, title, height=430)


def make_esp32_trend_chart(df: pd.DataFrame, vib_threshold: float) -> go.Figure:
    """Plot MPU6050 vibration trend (with indicator threshold) + sound sensor level."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "MPU6050 Vibration RMS Trend (Indicator Only — NOT Wear in um)",
            "Sound Sensor Level (sound_rms)",
        ),
    )
    x_val = df["timestamp_ms"] / 1000.0 if "timestamp_ms" in df.columns else np.arange(len(df))
    vib_mag = np.sqrt(df["vib_rms_x"] ** 2 + df["vib_rms_y"] ** 2 + df["vib_rms_z"] ** 2)

    fig.add_trace(go.Scatter(x=x_val, y=df["vib_rms_x"], name="vib_rms_x", line=dict(color="#22d3c5", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_val, y=df["vib_rms_y"], name="vib_rms_y", line=dict(color="#ffb224", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_val, y=df["vib_rms_z"], name="vib_rms_z", line=dict(color="#34d399", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_val, y=vib_mag, name="vib_mag_rms", line=dict(color="#ff7a1a", width=2.4)), row=1, col=1)
    fig.add_hline(y=vib_threshold, line_dash="dash", line_color="#ff4d5e", row=1, col=1)
    fig.add_annotation(
        x=0.01,
        xref="x domain",
        y=vib_threshold,
        yref="y",
        text=f"Indicator Threshold = {vib_threshold:.3f} g",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        yshift=10,
        font=dict(color="#ff8a96", size=11, family="JetBrains Mono, monospace"),
        bgcolor="rgba(10,16,27,0.92)",
        bordercolor="rgba(255,77,94,0.65)",
        borderwidth=1,
        borderpad=4,
    )

    sound_col = "sound_rms" if "sound_rms" in df.columns else df.columns[-1]
    fig.add_trace(go.Scatter(x=x_val, y=df[sound_col], name=sound_col, line=dict(color="#a78bfa", width=2.0)), row=2, col=1)

    y_top_row1 = max(float(vib_mag.max()), float(vib_threshold), 0.1) * 1.24
    fig.update_xaxes(title_text="Elapsed Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="RMS (g)", range=[0, y_top_row1], row=1, col=1)
    fig.update_yaxes(title_text="Sound Level", row=2, col=1)
    fig = _apply_dark_layout(fig, "ESP32 Live Rig — MPU6050 Vibration & Sound Sensor Trend", height=520)
    fig.update_layout(
        margin=dict(l=48, r=24, t=54, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0.5, xanchor="center"),
    )
    return fig
