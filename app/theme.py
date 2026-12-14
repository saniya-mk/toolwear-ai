"""Industrial control-room dark theme, SVG icons, and HTML helpers for Streamlit.

Every HTML fragment passed to `st.markdown(..., unsafe_allow_html=True)` is
flattened via `render_html` (stripping leading indentation and blank lines) so
Markdown never renders HTML blocks as code blocks. Uses inline SVGs only (zero
emojis).
"""

from __future__ import annotations

import html as _html
import streamlit as st

PALETTE = {
    "bg_top": "#070a10",
    "bg_bottom": "#0a101b",
    "panel": "rgba(16,24,39,0.72)",
    "border": "rgba(255,255,255,0.08)",
    "text": "#e8edf5",
    "muted": "#8b97ab",
    "amber": "#ffb224",
    "orange": "#ff7a1a",
    "teal": "#22d3c5",
    "green": "#34d399",
    "red": "#ff4d5e",
}

SVG_ICONS = {
    "pulse": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "alert": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>',
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "activity": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 15"/></svg>',
}


def flatten_html(raw_html: str) -> str:
    """Strip leading indentation and blank lines so Markdown never treats HTML as code."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_html(raw_html: str) -> None:
    """Render flattened HTML safely inside Streamlit."""
    st.markdown(flatten_html(raw_html), unsafe_allow_html=True)


def inject_theme_css() -> None:
    """Inject fonts, animated engineering grid, gear watermark, and glassmorphism styles."""
    render_html(THEME_STYLE_BLOCK)


THEME_STYLE_BLOCK = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&family=Rajdhani:wght@600;700&display=swap');

        :root {
            --bg-top: #070a10;
            --bg-bottom: #0a101b;
            --panel: rgba(16, 24, 39, 0.72);
            --border: rgba(255, 255, 255, 0.08);
            --text: #e8edf5;
            --muted: #8b97ab;
            --amber: #ffb224;
            --orange: #ff7a1a;
            --teal: #22d3c5;
            --green: #34d399;
            --red: #ff4d5e;
        }

        /* Hide default Streamlit footer, menu, deploy chrome, and auto-multipages nav,
           while keeping stHeader and the sidebar expand/collapse controls visible. */
        #MainMenu, footer, [data-testid="stSidebarNav"], [data-testid="stAppDeployButton"] {
            display: none !important;
            visibility: hidden !important;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
            border-bottom: none !important;
            pointer-events: none;
            z-index: 1000 !important;
        }

        header[data-testid="stHeader"] button,
        [data-testid="stExpandSidebarButton"],
        [data-testid="stExpandSidebarButton"] button,
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapseButton"] button {
            pointer-events: auto !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
            opacity: 1 !important;
        }

        button[data-testid="stExpandSidebarButton"],
        [data-testid="stExpandSidebarButton"] button,
        button[data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapseButton"] button {
            background: rgba(16, 24, 39, 0.92) !important;
            border: 1px solid rgba(34, 211, 197, 0.55) !important;
            border-radius: 8px !important;
            color: #e8edf5 !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45) !important;
        }

        button[data-testid="stExpandSidebarButton"]:hover,
        [data-testid="stExpandSidebarButton"] button:hover,
        button[data-testid="stSidebarCollapseButton"]:hover,
        [data-testid="stSidebarCollapseButton"] button:hover {
            border-color: #ffb224 !important;
            color: #ffb224 !important;
        }

        @media (max-width: 768px) {
            button[data-testid="stExpandSidebarButton"],
            [data-testid="stExpandSidebarButton"] button {
                min-width: 86px !important;
                min-height: 40px !important;
                padding: 4px 10px !important;
                gap: 6px !important;
                background: rgba(16, 24, 39, 0.96) !important;
                border: 1px solid #22d3c5 !important;
            }
            button[data-testid="stExpandSidebarButton"]::after,
            [data-testid="stExpandSidebarButton"] button::after {
                content: "MENU";
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: #e8edf5;
            }
        }

        .stApp {
            background: linear-gradient(180deg, var(--bg-top) 0%, var(--bg-bottom) 100%) !important;
            color: var(--text) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background-image:
                linear-gradient(rgba(34, 211, 197, 0.035) 1px, transparent 1px),
                linear-gradient(90deg, rgba(34, 211, 197, 0.035) 1px, transparent 1px);
            background-size: 44px 44px;
            animation: gridDrift 40s linear infinite;
            z-index: 0;
        }

        @keyframes gridDrift {
            0% { background-position: 0 0, 0 0; }
            100% { background-position: 44px 44px, 44px 44px; }
        }

        @keyframes gearSpin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes pulseGlowGreen {
            0%, 100% { box-shadow: 0 0 14px rgba(52, 211, 153, 0.22); }
            50% { box-shadow: 0 0 28px rgba(52, 211, 153, 0.48); }
        }
        @keyframes pulseGlowAmber {
            0%, 100% { box-shadow: 0 0 14px rgba(255, 178, 36, 0.24); }
            50% { box-shadow: 0 0 28px rgba(255, 178, 36, 0.50); }
        }
        @keyframes pulseGlowRed {
            0%, 100% { box-shadow: 0 0 16px rgba(255, 77, 94, 0.30); }
            50% { box-shadow: 0 0 32px rgba(255, 77, 94, 0.60); }
        }

        @keyframes shimmerSweep {
            0% { background-position: -200% 0; }
            100% { background-position: 200% 0; }
        }

        .bg-gear-watermark {
            position: fixed;
            right: -130px;
            bottom: -130px;
            width: 440px;
            height: 440px;
            opacity: 0.04;
            pointer-events: none;
            animation: gearSpin 90s linear infinite;
            z-index: 0;
        }

        h1, h2, h3, h4, .tw-heading {
            font-family: 'Rajdhani', 'Inter', sans-serif !important;
            letter-spacing: 0.03em;
            color: var(--text) !important;
        }

        .tw-mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .tw-card {
            background: var(--panel);
            border: 1px solid var(--border);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 14px;
            animation: fadeUp 0.35s ease-out;
        }

        .tw-stat-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(120deg, rgba(16,24,39,0.78) 25%, rgba(34,211,197,0.06) 50%, rgba(16,24,39,0.78) 75%);
            background-size: 200% 100%;
            animation: fadeUp 0.35s ease-out, shimmerSweep 8s linear infinite;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 16px;
        }

        .tw-stat-label {
            color: var(--muted);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 4px;
        }

        .tw-stat-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--amber);
            line-height: 1.15;
        }

        .tw-stat-sub {
            color: var(--muted);
            font-size: 0.78rem;
            margin-top: 4px;
        }

        .tw-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
            margin-bottom: 14px;
        }

        .tw-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid var(--border);
            background: rgba(16,24,39,0.85);
            color: var(--text);
        }

        .tw-badge-real { border-color: rgba(52,211,153,0.4); color: #34d399; }
        .tw-badge-syn  { border-color: rgba(255,77,94,0.55); color: #ff4d5e; background: rgba(255,77,94,0.10); }
        .tw-badge-demo { border-color: rgba(34,211,197,0.45); color: #22d3c5; }
        .tw-badge-warn { border-color: rgba(255,178,36,0.55); color: #ffb224; background: rgba(255,178,36,0.10); }

        .tw-status-banner {
            border-radius: 12px;
            padding: 16px 20px;
            margin: 10px 0 16px 0;
            border: 1px solid;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .tw-status-healthy {
            background: rgba(52,211,153,0.11);
            border-color: rgba(52,211,153,0.48);
            animation: pulseGlowGreen 3.2s ease-in-out infinite;
        }
        .tw-status-monitor {
            background: rgba(255,178,36,0.12);
            border-color: rgba(255,178,36,0.52);
            animation: pulseGlowAmber 2.8s ease-in-out infinite;
        }
        .tw-status-replace {
            background: rgba(255,77,94,0.14);
            border-color: rgba(255,77,94,0.58);
            animation: pulseGlowRed 2.2s ease-in-out infinite;
        }

        .tw-stepper {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
            gap: 8px;
            margin: 10px 0 16px 0;
        }

        .tw-step {
            background: rgba(16,24,39,0.75);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px;
            text-align: center;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .tw-step-active {
            border-color: #ffb224;
            background: rgba(255,178,36,0.10);
            box-shadow: 0 0 18px rgba(255,178,36,0.18);
        }

        .tw-step-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: var(--teal);
            margin-bottom: 3px;
        }

        .tw-step-title {
            font-family: 'Rajdhani', sans-serif;
            font-weight: 700;
            font-size: 0.95rem;
            color: var(--text);
        }

        [data-testid="stSidebar"] {
            background: rgba(7, 10, 16, 0.94) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
        }
        </style>
        <div class="bg-gear-watermark">
            <svg viewBox="0 0 100 100" fill="none" stroke="#22d3c5" stroke-width="3">
                <circle cx="50" cy="50" r="24"/>
                <circle cx="50" cy="50" r="10"/>
                <path d="M50 6v10M50 84v10M6 50h10M84 50h10M19 19l7 7M74 74l7 7M81 19l-7 7M26 74l-7 7" stroke-width="6" stroke-linecap="round"/>
            </svg>
        </div>
        """


def render_top_badges(
    data_source: str,
    bundle_name: str | None = None,
    is_production: bool = False,
    extra_notes: list[str] | None = None,
) -> None:
    """Render persistent data-source honesty badge and model-bundle badge on every page."""
    is_syn = "synthetic" in str(data_source).lower()
    src_cls = "tw-badge-syn" if is_syn else "tw-badge-real"
    src_label = (
        "DATA: SYNTHETIC FALLBACK (NOT REAL ACCURACY)"
        if is_syn
        else f"DATA: REAL PHM2010 ({_html.escape(str(data_source))})"
    )

    badges = [f'<span class="tw-badge {src_cls}">{SVG_ICONS["shield"]} {src_label}</span>']
    if bundle_name:
        if is_production:
            badges.append(
                f'<span class="tw-badge tw-badge-warn">{SVG_ICONS["alert"]} BUNDLE: {_html.escape(bundle_name)} (Trained on c1+c4+c6 — NOT an unbiased test)</span>'
            )
        else:
            badges.append(
                f'<span class="tw-badge tw-badge-demo">{SVG_ICONS["cpu"]} BUNDLE: {_html.escape(bundle_name)} (Held-out test)</span>'
            )
    for note in extra_notes or []:
        badges.append(f'<span class="tw-badge">{_html.escape(note)}</span>')

    render_html(f'<div class="tw-badge-row">{"".join(badges)}</div>')


def render_stat_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a shimmering industrial KPI stat card."""
    render_html(
        f"""
        <div class="tw-stat-card">
            <div class="tw-stat-label">{_html.escape(label)}</div>
            <div class="tw-stat-value">{_html.escape(value)}</div>
            <div class="tw-stat-sub">{_html.escape(subtitle)}</div>
        </div>
        """
    )


def render_stepper(stages: list[tuple[str, str]], active_index: int = -1) -> None:
    """Render a horizontal animated pipeline stepper."""
    items = []
    for idx, (title, sub) in enumerate(stages):
        cls = "tw-step tw-step-active" if idx == active_index else "tw-step"
        items.append(
            f'<div class="{cls}"><div class="tw-step-num">0{idx + 1}</div>'
            f'<div class="tw-step-title">{_html.escape(title)}</div>'
            f'<div style="color:#8b97ab;font-size:0.74rem;">{_html.escape(sub)}</div></div>'
        )
    render_html(f'<div class="tw-stepper">{"".join(items)}</div>')


def render_hero_banner(subtitle: str) -> None:
    """Render the industrial control-room hero with inline animated milling cutter SVG."""
    render_html(
        f"""
        <div class="tw-card" style="display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;padding:22px 24px;">
            <div style="flex:1 1 380px;">
                <div style="color:#22d3c5;font-family:'JetBrains Mono',monospace;font-size:0.78rem;letter-spacing:0.12em;text-transform:uppercase;">CNC Predictive Maintenance Control Room</div>
                <h1 style="margin:4px 0 8px 0;font-size:2.1rem;line-height:1.1;">ToolWearAI</h1>
                <p style="color:#8b97ab;margin:0;font-size:0.95rem;line-height:1.5;">{_html.escape(subtitle)}</p>
            </div>
            <div style="flex:0 0 320px;max-width:100%;">
                <svg viewBox="0 0 320 155" width="100%" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="blk" x1="0" y1="0" x2="1" y2="1">
                            <stop offset="0%" stop-color="#1e293b"/>
                            <stop offset="100%" stop-color="#0f172a"/>
                        </linearGradient>
                    </defs>
                    <rect x="20" y="102" width="210" height="36" rx="4" fill="url(#blk)" stroke="#334155" stroke-width="1.5"/>
                    <rect x="112" y="20" width="38" height="82" rx="4" fill="#475569" stroke="#94a3b8" stroke-width="1.2"/>
                    <line x1="112" y1="38" x2="150" y2="54" stroke="#ffb224" stroke-width="2.5">
                        <animate attributeName="y1" values="34;44;34" dur="1.1s" repeatCount="indefinite"/>
                    </line>
                    <line x1="112" y1="62" x2="150" y2="78" stroke="#ffb224" stroke-width="2.5">
                        <animate attributeName="y1" values="58;68;58" dur="1.1s" repeatCount="indefinite"/>
                    </line>
                    <line x1="112" y1="84" x2="150" y2="98" stroke="#ff7a1a" stroke-width="2.5"/>
                    <circle cx="106" cy="102" r="3" fill="#ffb224">
                        <animate attributeName="cx" values="106;72;54" dur="0.7s" repeatCount="indefinite"/>
                        <animate attributeName="cy" values="102;88;94" dur="0.7s" repeatCount="indefinite"/>
                        <animate attributeName="opacity" values="1;0.4;0" dur="0.7s" repeatCount="indefinite"/>
                    </circle>
                    <circle cx="155" cy="101" r="2.5" fill="#ff7a1a">
                        <animate attributeName="cx" values="155;185;202" dur="0.8s" repeatCount="indefinite"/>
                        <animate attributeName="cy" values="101;84;90" dur="0.8s" repeatCount="indefinite"/>
                        <animate attributeName="opacity" values="1;0.5;0" dur="0.8s" repeatCount="indefinite"/>
                    </circle>
                    <circle cx="248" cy="40" r="5" fill="#22d3c5">
                        <animate attributeName="r" values="4;7;4" dur="1.8s" repeatCount="indefinite"/>
                    </circle>
                    <text x="260" y="44" fill="#e8edf5" font-size="10" font-family="JetBrains Mono, monospace">FORCE 3x</text>
                    <circle cx="248" cy="74" r="5" fill="#ffb224">
                        <animate attributeName="r" values="4;7;4" dur="2.1s" repeatCount="indefinite"/>
                    </circle>
                    <text x="260" y="78" fill="#e8edf5" font-size="10" font-family="JetBrains Mono, monospace">VIB 3x</text>
                    <circle cx="248" cy="108" r="5" fill="#ff7a1a">
                        <animate attributeName="r" values="4;7;4" dur="1.6s" repeatCount="indefinite"/>
                    </circle>
                    <text x="260" y="112" fill="#e8edf5" font-size="10" font-family="JetBrains Mono, monospace">AE RMS</text>
                </svg>
            </div>
        </div>
        """
    )


def render_status_banner(
    wear_um: float,
    wear_class: str,
    alert_status: str,
    limit_um: float,
    subtitle: str,
) -> None:
    """Render the glowing Rule R4 status banner derived from predicted wear_um."""
    cls_map = {
        "healthy": ("tw-status-healthy", "#34d399", "HEALTHY — Continue Cutting"),
        "monitor": ("tw-status-monitor", "#ffb224", "MONITOR — Inspect Soon"),
        "replace": ("tw-status-replace", "#ff4d5e", "REPLACE — Exceeds Demo Limit"),
    }
    css_cls, accent, headline = cls_map.get(alert_status, ("tw-status-monitor", "#ffb224", alert_status.upper()))
    render_html(
        f"""
        <div class="tw-status-banner {css_cls}">
            <div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.75rem;color:{accent};letter-spacing:0.1em;text-transform:uppercase;">
                    STATUS: {_html.escape(headline)}
                </div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:1.45rem;font-weight:700;color:#e8edf5;">
                    Class: {_html.escape(wear_class.upper())} | Predicted Flank Wear: <span class="tw-mono">{wear_um:.2f} um</span>
                </div>
                <div style="color:#8b97ab;font-size:0.84rem;">{_html.escape(subtitle)} (Demo replacement threshold: {limit_um:.1f} um, dataset-derived)</div>
            </div>
        </div>
        """
    )
