"""ToolWearAI Streamlit Dashboard — Main Entrypoint & Session-State Router."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repo root and src/ sit at sys.path[0] ahead of app/ (added by Streamlit)
# before any `from app...` or `from toolwear...` imports.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from app.data_access import get_cached_config  # noqa: E402
from app.pages import (  # noqa: E402
    about,
    analyzer,
    batch_analysis,
    live_rig,
    model_performance,
    overview,
    pipeline_explorer,
    simulation,
    test_lab,
)
from app.theme import inject_theme_css, render_html  # noqa: E402

PAGES = {
    "Overview": overview,
    "Analyzer": analyzer,
    "Batch Analysis": batch_analysis,
    "Tool Life Simulation": simulation,
    "Pipeline Explorer": pipeline_explorer,
    "Model Performance": model_performance,
    "Test Lab": test_lab,
    "Live Rig": live_rig,
    "About": about,
}


def main() -> None:
    """Configure page, render sidebar navigation via st.session_state, and dispatch page."""
    st.set_page_config(
        page_title="ToolWearAI | CNC Predictive Maintenance",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme_css()

    cfg = get_cached_config()
    demo_name = f"demo_{cfg['evaluation']['demo_test_cutter']}"

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    with st.sidebar:
        render_html(
            '<div style="padding:4px 0 12px 0;">'
            '<div style="color:#22d3c5;font-family:\'JetBrains Mono\',monospace;font-size:0.72rem;letter-spacing:0.12em;">CONTROL ROOM</div>'
            '<div style="font-family:\'Rajdhani\',sans-serif;font-size:1.5rem;font-weight:700;color:#e8edf5;">ToolWearAI</div>'
            '</div>'
        )
        nav_choice = st.radio(
            "Navigation",
            list(PAGES.keys()),
            index=list(PAGES.keys()).index(st.session_state["active_page"]),
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = nav_choice

        st.divider()
        bundle_label = st.selectbox(
            "Model Bundle",
            [f"{demo_name} (held-out test)", "production (all 3 cutters)"],
            index=0,
        )
        bundle_name = demo_name if bundle_label.startswith(demo_name) else "production"
        if bundle_name == "production":
            st.warning("Production bundle trained on c1, c4, c6 — NOT an unbiased test.")

        render_html(
            '<div style="margin-top:16px;font-size:0.76rem;color:#8b97ab;">'
            'Demo Threshold: <span class="tw-mono" style="color:#ffb224;">120.0 um</span><br>'
            'Course-List ML Only (Rule R1)</div>'
        )

    PAGES[st.session_state["active_page"]].render(bundle_name)


if __name__ == "__main__":
    main()
