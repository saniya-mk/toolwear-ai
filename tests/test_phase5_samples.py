"""Phase 5 tests: verify every file in data/samples/manifest.json through real inference and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from toolwear.config import REPO_ROOT, classify_wear_um, load_config
from toolwear.inference import load_model_bundle, predict_batch_csv, predict_from_csv

SAMPLES_DIR = REPO_ROOT / "data" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"


def _load_manifest() -> dict:
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}. Run scripts/make_test_samples.py."
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_completeness_and_pack_size() -> None:
    """Verify manifest covers all valid categories, ESP32 log, and all 11 invalid cases."""
    manifest = _load_manifest()
    entries = manifest["entries"]
    assert len(entries) >= 20
    filenames = {e["filename"] for e in entries}
    for required_invalid in (
        "invalid_wrong_columns.csv",
        "invalid_wrong_channels.csv",
        "invalid_too_short_below_min.csv",
        "invalid_too_short_for_window.csv",
        "invalid_nan.csv",
        "invalid_inf.csv",
        "invalid_wrong_sampling_rate.csv",
        "invalid_bad_units.csv",
        "invalid_empty.csv",
        "invalid_header_only.csv",
        "invalid_non_csv.bin",
        "ESP32_SIMULATED_rig_log.csv",
    ):
        assert required_invalid in filenames
    for e in entries:
        assert (SAMPLES_DIR / e["filename"]).exists(), f"Missing file in data/samples/: {e['filename']}"


def test_every_manifest_entry_through_inference_and_cli() -> None:
    """Run every manifest entry through Python inference and CLI; check outcomes and no tracebacks."""
    cfg = load_config()
    bundle = load_model_bundle(cfg, bundle_name=f"demo_{cfg['evaluation']['demo_test_cutter']}")
    manifest = _load_manifest()

    cli_env = os.environ.copy()
    src_str = str(REPO_ROOT / "src")
    existing_pp = cli_env.get("PYTHONPATH", "")
    cli_env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str

    for entry in manifest["entries"]:
        fpath = SAMPLES_DIR / entry["filename"]
        cli_args = list(entry.get("cli_args", []))
        outcome = entry["expected_outcome"]
        exp_msg = entry["expected_message"]
        kind = entry["kind"]

        if outcome == "accept":
            if kind == "batch":
                batch_df = predict_batch_csv(fpath, cfg=cfg, bundle=bundle)
                assert len(batch_df) == 15
                for row in batch_df.itertuples(index=False):
                    expected_r4 = classify_wear_um(float(row.wear_um), cfg)
                    assert row.wear_class == expected_r4.wear_class
                    assert row.alert_status == expected_r4.alert_status
                last_row = batch_df.sort_values("cut_id").iloc[-1]
                assert last_row["wear_class"] == entry["expected_class"]
                assert last_row["alert_status"] == entry["expected_status"]
                continue

            # Single / multi-window recording through Python API + CLI
            sr_arg = None
            true_w = entry.get("true_wear_um")
            res = predict_from_csv(
                fpath,
                cfg=cfg,
                bundle=bundle,
                sampling_rate_hz=sr_arg,
                cutter=entry.get("cutter"),
                true_wear_um=true_w,
            )
            expected_r4 = classify_wear_um(res.wear_um, cfg)
            assert res.wear_class == expected_r4.wear_class, f"{entry['filename']}: R4 class mismatch"
            assert res.alert_status == expected_r4.alert_status, f"{entry['filename']}: R4 status mismatch"

            if entry["category"] == "valid_unlabelled":
                assert "no ground truth" in res.ground_truth_status.lower()
            if entry["expected_class"] is not None:
                assert res.wear_class == entry["expected_class"], (
                    f"{entry['filename']}: expected class {entry['expected_class']}, got {res.wear_class}"
                )
                assert res.alert_status == entry["expected_status"]

            proc = subprocess.run(
                [sys.executable, "-m", "toolwear.predict", str(fpath), *cli_args],
                cwd=str(REPO_ROOT),
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"CLI failed for valid {entry['filename']}: {proc.stderr}"
            assert "Traceback" not in proc.stdout and "Traceback" not in proc.stderr
            if entry["category"] == "valid_unlabelled":
                assert "no ground truth" in proc.stdout.lower()

        else:
            # Invalid / rejected file: must raise cleanly in Python and exit non-zero in CLI with no traceback.
            sr_val = None
            if "--sampling-rate" in cli_args:
                sr_val = float(cli_args[cli_args.index("--sampling-rate") + 1])

            with pytest.raises((ValueError, FileNotFoundError)) as exc_info:
                predict_from_csv(fpath, cfg=cfg, bundle=bundle, sampling_rate_hz=sr_val)
            assert exp_msg.lower() in str(exc_info.value).lower(), (
                f"{entry['filename']}: expected '{exp_msg}' in error '{exc_info.value}'"
            )

            proc = subprocess.run(
                [sys.executable, "-m", "toolwear.predict", str(fpath), *cli_args],
                cwd=str(REPO_ROOT),
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"CLI unexpectedly succeeded on invalid {entry['filename']}"
            combined = proc.stdout + "\n" + proc.stderr
            assert "Traceback" not in combined, f"Traceback leaked on {entry['filename']}:\n{combined}"
            assert exp_msg.lower() in combined.lower(), (
                f"{entry['filename']}: expected '{exp_msg}' in CLI output:\n{combined}"
            )
