"""Page 7: Test Lab — Manifest browser, one-click Analyze, ZIP pack, and strict validation."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from app.data_access import (
    get_cached_bundle,
    load_samples_manifest,
    run_unified_file_inference,
    run_validation_only_bytes,
)
from app.theme import render_top_badges
from toolwear.config import REPO_ROOT


def _build_samples_zip(entries: list[dict]) -> bytes:
    """Create an in-memory ZIP archive of all manifest sample files."""
    buf = io.BytesIO()
    samples_dir = REPO_ROOT / "data" / "samples"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for e in entries:
            fpath = samples_dir / e["filename"]
            if fpath.is_file():
                zf.write(fpath, arcname=e["filename"])
        manifest_path = samples_dir / "manifest.json"
        if manifest_path.is_file():
            zf.write(manifest_path, arcname="manifest.json")
    return buf.getvalue()


def render(bundle_name: str) -> None:
    """Render the Test Lab page from `data/samples/manifest.json`."""
    bundle = get_cached_bundle(bundle_name)
    manifest = load_samples_manifest()
    entries = manifest.get("entries", [])

    render_top_badges(
        bundle.data_source,
        bundle.bundle_name,
        bundle.is_production,
        [f"Pack: {manifest.get('total_files', 0)} files ({manifest.get('total_size_mb', 0):.2f} MB)"],
    )
    st.title("Test Lab")

    if not entries:
        st.warning("No test pack found in `data/samples/manifest.json`. Run `python scripts/make_test_samples.py`.")
        return

    zip_bytes = _build_samples_zip(entries)
    st.download_button(
        "Download Complete Test Pack (ZIP)",
        data=zip_bytes,
        file_name="toolwear_test_samples.zip",
        mime="application/zip",
    )

    summary_rows = [
        {
            "Filename": e["filename"],
            "Category": e["category"],
            "Outcome": e["expected_outcome"],
            "Expected Class": e["expected_class"] or "-",
            "Expected Message": e["expected_message"],
            "Description": e["description"],
        }
        for e in entries
    ]
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

    st.subheader("Interactive File Checks")
    samples_dir = REPO_ROOT / "data" / "samples"

    for idx, entry in enumerate(entries):
        fname = entry["filename"]
        fpath = samples_dir / fname
        if not fpath.is_file():
            continue

        with st.expander(f"{fname}  [{entry['expected_outcome'].upper()} — {entry['expected_message']}]"):
            st.write(entry["description"])
            c1, c2, c3 = st.columns([1, 1, 2])
            c1.download_button(
                "Download",
                data=fpath.read_bytes(),
                file_name=fname,
                key=f"dl_{idx}",
            )
            if entry["expected_outcome"] == "accept" and entry["kind"] == "single_cut":
                if c2.button("Analyze Now", key=f"ana_{idx}"):
                    res = run_unified_file_inference(
                        fpath,
                        bundle_name=bundle_name,
                        cutter=entry.get("cutter"),
                        true_wear_um=entry.get("true_wear_um"),
                    )
                    c3.success(
                        f"wear={res.wear_um:.2f} um | class={res.wear_class} | status={res.alert_status} | {res.ground_truth_status}"
                    )
            elif entry["expected_outcome"] == "reject":
                if c2.button("Run Validation", key=f"val_{idx}"):
                    cli_args = list(entry.get("cli_args", []))
                    sr_val = float(cli_args[cli_args.index("--sampling-rate") + 1]) if "--sampling-rate" in cli_args else None
                    err = run_validation_only_bytes(fname, fpath.read_bytes(), sampling_rate_hz=sr_val)
                    if err:
                        c3.error(f"Rejected cleanly: {err}")
                    else:
                        c3.warning("File unexpectedly passed validation.")
