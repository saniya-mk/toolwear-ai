"""Phase 4 tests: strict input validation, R4 status/class agreement, unlabelled tags, and CLI."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from toolwear.config import classify_wear_um, load_config
from toolwear.inference import load_model_bundle, predict_from_array, predict_from_csv
from toolwear.predict import main as predict_cli_main
from toolwear.synthetic import generate_synthetic_cut_signal
from toolwear.validation import validate_batch_csv, validate_cut_csv


def _write_cut_csv(path: Path, arr: np.ndarray, header: str | None = None) -> None:
    lines: list[str] = []
    if header is not None:
        lines.append(header)
    for row in arr:
        lines.append(",".join(f"{val:.5f}" for val in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_validation_rejects_every_invalid_input(tmp_path: Path) -> None:
    """Reject wrong columns, wrong channel count, too-short, NaN/Inf, wrong sampling rate, and bad units."""
    cfg = load_config()
    good_5k = generate_synthetic_cut_signal(wear_um=80.0, n_samples=5000, include_air_gaps=False, seed=1)

    # 1. Wrong column names in header
    wrong_cols = tmp_path / "wrong_cols.csv"
    _write_cut_csv(wrong_cols, good_5k[:10], header="Fy,Fx,Fz,Vx,Vy,Vz,AE_rms")
    with pytest.raises(ValueError, match="Wrong column names"):
        validate_cut_csv(wrong_cols, cfg)

    # 2. Wrong channel count (5 columns, e.g. ESP32 schema)
    wrong_ch = tmp_path / "wrong_channels.csv"
    _write_cut_csv(wrong_ch, good_5k[:10, :5])
    with pytest.raises(ValueError, match="Wrong channel count"):
        validate_cut_csv(wrong_ch, cfg)

    # 3. Too-short file (< 5000 samples)
    too_short = tmp_path / "too_short.csv"
    _write_cut_csv(too_short, good_5k[:1200])
    with pytest.raises(ValueError, match="Recording too short"):
        validate_cut_csv(too_short, cfg)

    # 4. NaN / missing value in CSV
    has_nan = tmp_path / "has_nan.csv"
    _write_cut_csv(has_nan, good_5k[:20])
    lines = has_nan.read_text(encoding="utf-8").splitlines()
    lines[4] = "0.1,0.2,NaN,0.01,0.02,0.03,0.004"
    has_nan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or missing value"):
        validate_cut_csv(has_nan, cfg)

    # 5. Wrong sampling rate
    valid_csv = tmp_path / "valid_5k.csv"
    _write_cut_csv(valid_csv, good_5k)
    with pytest.raises(ValueError, match="Wrong sampling rate"):
        validate_cut_csv(valid_csv, cfg, sampling_rate_hz=1000)

    # 6. Bad units in header and out-of-range magnitudes
    bad_unit_hdr = tmp_path / "bad_units_hdr.csv"
    _write_cut_csv(bad_unit_hdr, good_5k[:10], header="Fx (lbf),Fy,Fz,Vx,Vy,Vz,AE_rms")
    with pytest.raises(ValueError, match="Invalid units"):
        validate_cut_csv(bad_unit_hdr, cfg)

    bad_mag = good_5k.copy()
    bad_mag[100, 0] = 99999.0  # > 50,000 N sanity ceiling
    bad_mag_csv = tmp_path / "bad_mag.csv"
    _write_cut_csv(bad_mag_csv, bad_mag)
    with pytest.raises(ValueError, match="Out-of-range sensor magnitudes"):
        validate_cut_csv(bad_mag_csv, cfg)

    # 7. Batch CSV rejecting wear_mm instead of true_wear_um
    bad_batch = tmp_path / "bad_batch.csv"
    bad_batch.write_text("cut_id,Fx,Fy,Fz,Vx,Vy,Vz,AE_rms,true_wear_mm\n1,1,2,3,0.1,0.1,0.1,0.01,0.15\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid units"):
        validate_batch_csv(bad_batch, cfg)

    # 8. Missing & empty file
    with pytest.raises(FileNotFoundError):
        validate_cut_csv(tmp_path / "missing.csv", cfg)
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty CSV"):
        validate_cut_csv(empty_csv, cfg)


def test_inference_status_and_class_never_disagree(tmp_path: Path) -> None:
    """Rule R4: displayed wear_class and alert_status must match classify_wear_um(wear_um)."""
    cfg = load_config()
    bundle = load_model_bundle(cfg, bundle_name=f"demo_{cfg['evaluation']['demo_test_cutter']}")

    for wear_seed in (55.0, 108.0, 170.0):
        sig = generate_synthetic_cut_signal(wear_um=wear_seed, n_samples=5000, include_air_gaps=False, seed=int(wear_seed))
        res = predict_from_array(sig, cfg, bundle, source_name=f"win_{wear_seed}")
        expected = classify_wear_um(res.wear_um, cfg)
        assert res.wear_class == expected.wear_class
        assert res.alert_status == expected.alert_status
        assert res.exceeds_replacement_limit == expected.exceeds_replacement_limit
        assert res.decision_regressor == bundle.best_regressor
        assert res.second_opinion_classifier == bundle.best_classifier
        assert res.second_opinion_agrees == (res.second_opinion_class == res.wear_class)


def test_unlabelled_cutter_tag_extrapolation_note_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify 'no ground truth' tagging for c2/c3/c5, KNN ceiling note, and CLI exit codes."""
    cfg = load_config()
    sig = generate_synthetic_cut_signal(wear_um=210.0, n_samples=5000, include_air_gaps=False, seed=99)
    win_csv = tmp_path / "c2_sample.csv"
    _write_cut_csv(win_csv, sig, header="Fx,Fy,Fz,Vx,Vy,Vz,AE_rms")

    res = predict_from_csv(win_csv, cfg=cfg, cutter="c2")
    assert "no ground truth" in res.ground_truth_status.lower()
    assert res.bundle_name == f"demo_{cfg['evaluation']['demo_test_cutter']}"
    assert res.n_windows == 1
    assert set(res.stage_timings_ms) == {
        "validate_ms", "window_ms", "features_ms", "models_ms", "decision_ms", "total_ms"
    }

    # Verify KNN extrapolation warning fires when predicted wear is >= 85% of training max.
    low_ceil_bundle = replace(load_model_bundle(cfg), train_max_wear_um=res.wear_um * 1.05)
    res_ceil = predict_from_array(sig, cfg, low_ceil_bundle, source_name="ceil_test")
    assert res_ceil.extrapolation_warning is not None
    assert "cannot extrapolate" in res_ceil.extrapolation_warning.lower()

    # CLI success on valid CSV
    rc_ok = predict_cli_main([str(win_csv), "--cutter", "c2"])
    assert rc_ok == 0
    captured = capsys.readouterr()
    assert "no ground truth" in captured.out.lower()
    assert "demo_c6" in captured.out

    # CLI rejection on invalid CSV
    bad_csv = tmp_path / "short.csv"
    _write_cut_csv(bad_csv, sig[:100])
    rc_bad = predict_cli_main([str(bad_csv)])
    assert rc_bad == 1
    captured_err = capsys.readouterr()
    assert "REJECTED" in captured_err.err


def test_svc_second_opinion_top_prob_and_low_confidence_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SVC second opinion shows top_prob and prints 'low confidence' iff top_prob < 0.60."""
    cfg = load_config()
    bundle = load_model_bundle(cfg)
    sig = generate_synthetic_cut_signal(wear_um=110.0, n_samples=5000, include_air_gaps=False, seed=11)
    csv_path = tmp_path / "conf_check.csv"
    _write_cut_csv(csv_path, sig, header="Fx,Fy,Fz,Vx,Vy,Vz,AE_rms")

    class _MockSVC:
        def __init__(self, probs: list[float]) -> None:
            self.classes_ = np.array([0, 1, 2])
            self._probs = np.array([probs], dtype=np.float64)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.repeat(self._probs, len(X), axis=0)

    # Low confidence (< 0.60)
    low_classifiers = dict(bundle.classifiers)
    low_classifiers[bundle.best_classifier] = _MockSVC([0.25, 0.55, 0.20])
    low_bundle = replace(bundle, classifiers=low_classifiers)
    res_low = predict_from_array(sig, cfg, low_bundle, source_name="low_conf")
    assert np.isclose(res_low.second_opinion_top_prob, 0.55)
    assert res_low.second_opinion_low_confidence is True

    monkeypatch.setattr("toolwear.predict.predict_from_csv", lambda *a, **kw: res_low)
    assert predict_cli_main([str(csv_path)]) == 0
    out_low = capsys.readouterr().out
    assert "top_prob=0.550, low confidence" in out_low
    assert "agrees=" in out_low

    # High confidence (>= 0.60)
    high_classifiers = dict(bundle.classifiers)
    high_classifiers[bundle.best_classifier] = _MockSVC([0.10, 0.80, 0.10])
    high_bundle = replace(bundle, classifiers=high_classifiers)
    res_high = predict_from_array(sig, cfg, high_bundle, source_name="high_conf")
    assert np.isclose(res_high.second_opinion_top_prob, 0.80)
    assert res_high.second_opinion_low_confidence is False

    monkeypatch.setattr("toolwear.predict.predict_from_csv", lambda *a, **kw: res_high)
    assert predict_cli_main([str(csv_path)]) == 0
    out_high = capsys.readouterr().out
    assert "top_prob=0.800;" in out_high
    assert "low confidence" not in out_high
