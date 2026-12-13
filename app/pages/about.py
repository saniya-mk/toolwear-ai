"""Page 9: About — Team, BEC Bagalkot, SDG 9 & SDG 12, Tech Stack, and Limitations."""

from __future__ import annotations

import streamlit as st

from app.data_access import get_cached_bundle
from app.theme import render_html, render_top_badges


def render(bundle_name: str) -> None:
    """Render the About page."""
    bundle = get_cached_bundle(bundle_name)
    render_top_badges(bundle.data_source, bundle.bundle_name, bundle.is_production)
    st.title("About ToolWearAI")

    c1, c2 = st.columns(2)
    with c1:
        render_html(
            '<div class="tw-card">'
            '<h4 style="margin-top:0;color:#22d3c5;">Project Team & Institution</h4>'
            '<p style="color:#e8edf5;margin-bottom:6px;"><strong>ML-Based Tool Wear Prediction in CNC Machines</strong></p>'
            '<p style="color:#8b97ab;font-size:0.9rem;">Department of AI &amp; ML, Basaveshwar Engineering College (BEC), Bagalkot.<br>'
            'Students: Saniya M K, Keertana Kattimani, Shalini Y.</p>'
            '<h4 style="color:#ffb224;">Course-Compliant Tech Stack</h4>'
            '<p style="color:#8b97ab;font-size:0.9rem;margin-bottom:0;">Python 3.11 (CPU-only), NumPy, SciPy, Pandas, PyArrow, '
            'scikit-learn (Linear Regression, Logistic Regression, Decision Tree, KNN, SVM, Random Forest, MLP), Streamlit, Plotly.</p>'
            '</div>'
        )
    with c2:
        render_html(
            '<div class="tw-card">'
            '<h4 style="margin-top:0;color:#34d399;">UN SDG Alignment</h4>'
            '<p style="color:#8b97ab;font-size:0.9rem;"><strong>SDG 9 (Industry, Innovation &amp; Infrastructure):</strong> '
            'Brings predictive condition monitoring to CNC milling using affordable sensors and transparent ML.</p>'
            '<p style="color:#8b97ab;font-size:0.9rem;"><strong>SDG 12 (Responsible Consumption &amp; Production):</strong> '
            'Replaces fixed-schedule tool swaps with wear-driven alerts, preventing premature carbide waste and scrapped workpieces.</p>'
            '<h4 style="color:#ff7a1a;">Honest Limitations</h4>'
            '<p style="color:#8b97ab;font-size:0.9rem;margin-bottom:0;">Trained on 3 labelled PHM2010 cutters (c1, c4, c6); '
            'KNN cannot extrapolate beyond training wear ceilings; 120 um is a dataset-derived demo threshold; '
            'the ESP32 MPU6050 + sound rig is a vibration-level trend indicator only and does not predict flank wear in um.</p>'
            '</div>'
        )
