"""Phase 6 tests: dashboard module imports, all 9 pages via AppTest, and manifest helper checks."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import app as dashboard_app
from app import charts, data_access, theme
from app.pages import (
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
from toolwear.config import REPO_ROOT, classify_wear_um, load_config


def test_dashboard_modules_import_and_html_flattened() -> None:
    """Verify all dashboard modules import cleanly and HTML flattener removes indentation."""
    assert hasattr(dashboard_app, "main")
    assert hasattr(charts, "make_wear_gauge")
    assert hasattr(data_access, "get_cached_config")
    assert hasattr(theme, "flatten_html")
    for page_mod in (
        overview,
        analyzer,
        batch_analysis,
        simulation,
        pipeline_explorer,
        model_performance,
        test_lab,
        live_rig,
        about,
    ):
        assert hasattr(page_mod, "render")

    flattened = theme.flatten_html("  <div>\n\n    <span>ok</span>\n  </div>\n")
    assert "\n\n" not in flattened
    assert not any(line.startswith(" ") for line in flattened.splitlines())


def test_dashboard_no_acs712_or_current_sensor() -> None:
    """Confirm hardware change: no ACS712 or current sensor wording exists in dashboard code."""
    for py_file in (REPO_ROOT / "app").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        assert "acs712" not in text, f"Found forbidden ACS712 reference in {py_file}"
        assert "current_rms" not in text, f"Found forbidden current_rms reference in {py_file}"


def test_all_nine_pages_render_without_exception() -> None:
    """Run all 9 Streamlit pages through AppTest and confirm zero Streamlit exceptions."""
    at = AppTest.from_file(str(REPO_ROOT / "app" / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Overview raised exception: {at.exception}"

    for page_name in list(dashboard_app.PAGES.keys()):
        at.sidebar.radio[0].set_value(page_name).run(timeout=45)
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"


def test_dashboard_data_access_on_manifest_samples() -> None:
    """Run dashboard's shared inference & validation functions on manifest samples."""
    cfg = load_config()
    manifest = json.loads((REPO_ROOT / "data" / "samples" / "manifest.json").read_text(encoding="utf-8"))
    samples_dir = REPO_ROOT / "data" / "samples"

    for entry in manifest["entries"]:
        fpath = samples_dir / entry["filename"]
        if entry["expected_outcome"] == "accept" and entry["kind"] == "single_cut":
            res = data_access.run_unified_file_inference(
                fpath,
                bundle_name="demo_c6",
                cutter=entry.get("cutter"),
                true_wear_um=entry.get("true_wear_um"),
            )
            dec = classify_wear_um(res.wear_um, cfg)
            assert res.wear_class == dec.wear_class
            assert res.alert_status == dec.alert_status
            if entry["category"] == "valid_unlabelled":
                assert "no ground truth" in res.ground_truth_status.lower()
        elif entry["expected_outcome"] == "reject":
            cli_args = list(entry.get("cli_args", []))
            sr_val = float(cli_args[cli_args.index("--sampling-rate") + 1]) if "--sampling-rate" in cli_args else None
            err = data_access.run_validation_only_bytes(entry["filename"], fpath.read_bytes(), sampling_rate_hz=sr_val)
            assert err is not None
            assert entry["expected_message"].lower() in err.lower()
