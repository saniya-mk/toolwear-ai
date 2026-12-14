"""Phase 7 tests: ESP32 Flask ingest server validation, schema parity, simulator, and Live Rig integration."""

from __future__ import annotations

import csv
import json
import socket
import threading
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from werkzeug.serving import make_server

from firmware.ingest_server import ESP32_LOG_HEADER, create_app
from scripts.simulate_esp32_post import generate_simulated_windows, post_window
from toolwear.config import REPO_ROOT


def _valid_payload() -> dict[str, float | int]:
    return {
        "timestamp_ms": 1000,
        "vib_rms_x": 0.08214,
        "vib_rms_y": 0.08715,
        "vib_rms_z": 0.08327,
        "vib_dom_hz": 171.5,
        "sound_rms": 0.18662,
        "vib_mag_rms": 0.14585,
    }


def test_ingest_schema_matches_simulated_log_and_firmware_header(tmp_path: Path) -> None:
    """Ingest CSV header, ESP32_SIMULATED_rig_log.csv, simulator output, and .ino Serial header all match."""
    sim_csv = REPO_ROOT / "data" / "samples" / "ESP32_SIMULATED_rig_log.csv"
    with sim_csv.open("r", encoding="utf-8", newline="") as handle:
        sim_header = next(csv.reader(handle))

    expected = list(ESP32_LOG_HEADER)
    assert expected == [
        "timestamp_ms",
        "vib_rms_x",
        "vib_rms_y",
        "vib_rms_z",
        "vib_dom_hz",
        "sound_rms",
        "vib_mag_rms",
    ]
    assert sim_header == expected

    ino_text = (REPO_ROOT / "firmware" / "esp32_rig" / "esp32_rig.ino").read_text(encoding="utf-8")
    assert ",".join(expected) in ino_text

    log_path = tmp_path / "live" / "rig_log.csv"
    app = create_app(log_path=log_path)
    client = app.test_client()
    resp = client.post("/ingest", json=_valid_payload())
    assert resp.status_code == 201
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        live_header = next(csv.reader(handle))
    assert live_header == sim_header


def test_ingest_server_valid_post_health_and_latest(tmp_path: Path) -> None:
    """Valid POST appends CSV row and GET /health and GET /latest return expected JSON."""
    log_path = tmp_path / "rig_log.csv"
    app = create_app(log_path=log_path)
    client = app.test_client()

    h0 = client.get("/health")
    assert h0.status_code == 200
    assert h0.get_json()["status"] == "ok"
    assert h0.get_json()["rows_logged"] == 0

    l0 = client.get("/latest")
    assert l0.status_code == 200
    assert l0.get_json()["count"] == 0

    for win in generate_simulated_windows(count=5, seed=99):
        res = client.post("/ingest", json=win)
        assert res.status_code == 201
        assert res.get_json()["status"] == "accepted"

    h1 = client.get("/health")
    assert h1.status_code == 200
    assert h1.get_json()["rows_logged"] == 5

    latest = client.get("/latest?limit=3")
    assert latest.status_code == 200
    body = latest.get_json()
    assert body["count"] == 3
    assert body["columns"] == list(ESP32_LOG_HEADER)
    assert len(body["rows"]) == 3


@pytest.mark.parametrize("missing_field", ESP32_LOG_HEADER)
def test_ingest_rejects_every_missing_field(tmp_path: Path, missing_field: str) -> None:
    """Reject missing field with HTTP 400 and explicit field name."""
    app = create_app(log_path=tmp_path / "rig_log.csv")
    client = app.test_client()
    bad = _valid_payload()
    bad.pop(missing_field)
    resp = client.post("/ingest", json=bad)
    assert resp.status_code == 400
    msg = resp.get_json()["error"]
    assert missing_field in msg


@pytest.mark.parametrize(
    ("field", "bad_val", "snippet"),
    [
        ("timestamp_ms", -1, "out of allowed range"),
        ("timestamp_ms", 12.5, "integer"),
        ("timestamp_ms", True, "bool"),
        ("vib_rms_x", -0.01, "out of allowed range"),
        ("vib_rms_x", 25.0, "out of allowed range"),
        ("vib_rms_x", "bad", "str"),
        ("vib_rms_y", -0.5, "out of allowed range"),
        ("vib_rms_z", 100.0, "out of allowed range"),
        ("vib_dom_hz", -10.0, "out of allowed range"),
        ("vib_dom_hz", 9000.0, "out of allowed range"),
        ("sound_rms", -0.1, "out of allowed range"),
        ("sound_rms", 1.5, "out of allowed range"),
        ("vib_mag_rms", -0.2, "out of allowed range"),
        ("vib_mag_rms", 50.0, "out of allowed range"),
    ],
)
def test_ingest_rejects_invalid_field_values_and_types(
    tmp_path: Path, field: str, bad_val: object, snippet: str
) -> None:
    """Reject out-of-range, negative, non-integer timestamp, bool, and string values with clear HTTP 400."""
    log_path = tmp_path / "rig_log.csv"
    app = create_app(log_path=log_path)
    client = app.test_client()
    bad = _valid_payload()
    bad[field] = bad_val  # type: ignore[assignment]
    resp = client.post("/ingest", json=bad)
    assert resp.status_code == 400
    err = resp.get_json()["error"]
    assert field in err
    assert snippet.lower() in err.lower()
    assert not log_path.exists()


def test_ingest_rejects_non_finite_extra_and_malformed_json(tmp_path: Path) -> None:
    """Reject NaN/Inf, unexpected extra fields, non-dict JSON, and invalid JSON body."""
    app = create_app(log_path=tmp_path / "rig_log.csv")
    client = app.test_client()

    # Non-dict JSON
    r_list = client.post("/ingest", json=[1, 2, 3])
    assert r_list.status_code == 400
    assert "object" in r_list.get_json()["error"].lower()

    # Extra field
    extra = _valid_payload()
    extra["acs712_current"] = 1.23  # type: ignore[assignment]
    r_extra = client.post("/ingest", json=extra)
    assert r_extra.status_code == 400
    assert "acs712_current" in r_extra.get_json()["error"]

    # Raw NaN / Inf in JSON body
    nan_raw = json.dumps(_valid_payload()).replace("0.08214", "NaN")
    r_nan = client.post("/ingest", data=nan_raw, content_type="application/json")
    assert r_nan.status_code == 400
    assert "finite" in r_nan.get_json()["error"].lower()

    inf_raw = json.dumps(_valid_payload()).replace("171.5", "Infinity")
    r_inf = client.post("/ingest", data=inf_raw, content_type="application/json")
    assert r_inf.status_code == 400
    assert "finite" in r_inf.get_json()["error"].lower()

    # Non-JSON payload
    r_bad = client.post("/ingest", data="not json", content_type="text/plain")
    assert r_bad.status_code == 400

    # Invalid /latest limit
    r_lim = client.get("/latest?limit=abc")
    assert r_lim.status_code == 400


def test_firmware_pins_secrets_gitignore_and_honest_docs() -> None:
    """Verify pin constants, secrets template, gitignore rules, no ACS712/motor control, and BOM math."""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "firmware/esp32_rig/secrets.h" in gitignore
    assert "data/live/" in gitignore

    secrets_ex = (REPO_ROOT / "firmware" / "esp32_rig" / "secrets.example.h").read_text(encoding="utf-8")
    assert "WIFI_SSID" in secrets_ex
    assert "INGEST_URL" in secrets_ex

    ino = (REPO_ROOT / "firmware" / "esp32_rig" / "esp32_rig.ino").read_text(encoding="utf-8")
    assert "SDA_PIN                = 21" in ino
    assert "SCL_PIN                = 22" in ino
    assert "SOUND_ADC_PIN          = 34" in ino
    assert "REG_WHO_AM_I" in ino
    assert "acs712" not in ino.lower()
    assert "current_rms" not in ino.lower()

    # Verify both runtimes/files agree on port 5000 and sound_rms 0..1 normalization.
    secrets_port = secrets_ex.split(":5000/ingest")
    assert len(secrets_port) == 2
    assert "default=5000" in (REPO_ROOT / "firmware" / "ingest_server.py").read_text(encoding="utf-8")
    assert "analogRead(SOUND_ADC_PIN) / ADC_MAX_COUNTS" in ino

    doc = (REPO_ROOT / "docs" / "ESP32_RIG.md").read_text(encoding="utf-8")
    for price in ("150", "120", "450", "70", "200", "160", "30", "50", "1,260"):
        assert price in doc
    assert "not compiled or flashed" in doc.lower()
    assert "flyback diode" in doc.lower()
    assert "supervisor" in doc.lower()
    assert "--host 0.0.0.0 --port 5000" in doc
    assert "firewall" in doc.lower()
    assert "hotspot" in doc.lower()


def test_live_rig_splits_concatenated_sessions_and_clears_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify backwards timestamp_ms splits sessions cleanly, plots latest by default, and Clear log resets file."""
    import pandas as pd
    from app.pages import live_rig

    run1 = generate_simulated_windows(count=8, seed=11, step_ms=250)
    run2 = generate_simulated_windows(count=12, seed=22, step_ms=250, drift_start=1.15, drift_end=1.60)
    concat_df = pd.DataFrame(run1 + run2)
    sessions = live_rig.split_rig_sessions(concat_df)
    assert len(sessions) == 2
    assert len(sessions[0]) == 8
    assert len(sessions[1]) == 12
    assert sessions[0]["timestamp_ms"].is_monotonic_increasing
    assert sessions[1]["timestamp_ms"].is_monotonic_increasing

    live_port = _find_free_port()
    log_path = tmp_path / "live" / "rig_log.csv"
    flask_app = create_app(log_path=log_path)
    srv = make_server("127.0.0.1", live_port, flask_app, threaded=True)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        for win in run1 + run2:
            status, _ = post_window(f"http://127.0.0.1:{live_port}/ingest", win)
            assert status == 201

        monkeypatch.setattr(live_rig, "DEFAULT_LIVE_LOG_PATH", log_path)
        at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=45)
        at.run()
        at.sidebar.radio[0].set_value("Live Rig").run(timeout=45)
        at.radio[0].set_value("Live Ingest Server Feed").run(timeout=45)
        at.text_input[0].set_value(f"http://127.0.0.1:{live_port}/latest").run(timeout=45)
        assert not at.exception

        # Should detect 2 sessions and default to Session 2 (Latest, 12 windows).
        assert any("2 separate runs" in el.value for el in at.info)
        assert at.selectbox[0].value == 1
        assert len(at.dataframe[0].value) == 12
        assert at.dataframe[0].value["timestamp_ms"].is_monotonic_increasing

        # Switching to earlier session 0 displays the 8 rows of Session 1 without overlap.
        at.selectbox[0].set_value(0).run(timeout=45)
        assert not at.exception
        assert len(at.dataframe[0].value) == 8

        # Clicking "Clear log" deletes log_path cleanly and Live Rig switches to empty state.
        clear_btn = next(b for b in at.button if b.label == "Clear log")
        clear_btn.click().run(timeout=45)
        assert not at.exception
        assert not log_path.exists()
        assert any("no esp32 windows have been logged yet" in el.value.lower() for el in at.info)
    finally:
        srv.shutdown()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_live_rig_page_reads_live_ingest_server_and_warns_when_offline(tmp_path: Path) -> None:
    """Verify Live Rig shows clear warning when ingest server is offline and plots rows when running."""
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("Live Rig").run(timeout=45)
    assert not at.exception

    # Offline check on unused port
    dead_port = _find_free_port()
    at.radio[0].set_value("Live Ingest Server Feed").run(timeout=45)
    at.text_input[0].set_value(f"http://127.0.0.1:{dead_port}/latest").run(timeout=45)
    assert not at.exception
    warn_text = "\n".join(w.value for w in at.warning).lower()
    assert "not running or unreachable" in warn_text

    # Live server check with simulated windows POSTed via /ingest
    live_port = _find_free_port()
    log_path = tmp_path / "live" / "rig_log.csv"
    flask_app = create_app(log_path=log_path)
    srv = make_server("127.0.0.1", live_port, flask_app, threaded=True)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        for win in generate_simulated_windows(count=20, seed=123):
            status, _ = post_window(f"http://127.0.0.1:{live_port}/ingest", win)
            assert status == 201

        at.text_input[0].set_value(f"http://127.0.0.1:{live_port}/latest").run(timeout=45)
        assert not at.exception
        rendered_md = "\n".join(m.value for m in at.markdown)
        assert "Indicator State" in rendered_md
        assert "ELEVATED VIBRATION INDICATOR" in rendered_md or "NORMAL VIBRATION INDICATOR" in rendered_md
    finally:
        srv.shutdown()
