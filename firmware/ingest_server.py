"""Flask HTTP ingest server for ESP32 MPU6050 + Sound Sensor windows.

Accepts JSON window summaries at `POST /ingest`, strictly validates field names,
types, finiteness, and physical ranges, rejects invalid payloads with clear
HTTP 400 error JSON, and appends validated rows to `data/live/rig_log.csv` using
the exact same 7-column header as `data/samples/ESP32_SIMULATED_rig_log.csv` and
`firmware/esp32_rig/esp32_rig.ino`.

Honest Hardware Scope (Rule R8):
    This service logs ESP32 vibration and relative sound indicators only.
    It never feeds the 7-channel 50 kHz PHM2010 wear models.
"""

from __future__ import annotations

import argparse
import csv
import math
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE_LOG = REPO_ROOT / "data" / "live" / "rig_log.csv"

ESP32_LOG_HEADER = (
    "timestamp_ms",
    "vib_rms_x",
    "vib_rms_y",
    "vib_rms_z",
    "vib_dom_hz",
    "sound_rms",
    "vib_mag_rms",
)

# Physical bounds for MPU6050 (+-2g AC RMS) and normalized 12-bit ADC sound [0, 1].
FIELD_BOUNDS: dict[str, tuple[float, float]] = {
    "timestamp_ms": (0.0, 1e12),
    "vib_rms_x": (0.0, 16.0),
    "vib_rms_y": (0.0, 16.0),
    "vib_rms_z": (0.0, 16.0),
    "vib_dom_hz": (0.0, 5000.0),
    "sound_rms": (0.0, 1.0),
    "vib_mag_rms": (0.0, 30.0),
}


def validate_ingest_payload(payload: Any) -> dict[str, float | int]:
    """Validate incoming ESP32 JSON object and return normalized row dict.

    Raises:
        ValueError: With an explicit description of any missing, extra,
            non-numeric, non-finite, or out-of-range field.
    """
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object with ESP32 feature fields.")

    expected_set = set(ESP32_LOG_HEADER)
    actual_set = set(payload.keys())
    missing = [col for col in ESP32_LOG_HEADER if col not in actual_set]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}.")

    extra = sorted(actual_set - expected_set)
    if extra:
        raise ValueError(f"Unexpected extra field(s): {extra}.")

    cleaned: dict[str, float | int] = {}
    for field in ESP32_LOG_HEADER:
        raw_val = payload[field]
        # Reject booleans explicitly because isinstance(True, int) is True in Python.
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"Field '{field}' must be a finite number, got {type(raw_val).__name__} ({raw_val!r})."
            )
        fval = float(raw_val)
        if not math.isfinite(fval):
            raise ValueError(f"Field '{field}' must be finite (no NaN or Inf), got {raw_val!r}.")

        lo, hi = FIELD_BOUNDS[field]
        if fval < lo or fval > hi:
            raise ValueError(
                f"Field '{field}'={fval} is out of allowed range [{lo:g}, {hi:g}]."
            )

        if field == "timestamp_ms":
            if isinstance(raw_val, float) and not raw_val.is_integer():
                raise ValueError(f"Field 'timestamp_ms' must be a non-negative integer, got {raw_val!r}.")
            cleaned[field] = int(round(fval))
        elif field == "vib_dom_hz":
            cleaned[field] = round(fval, 2)
        else:
            cleaned[field] = round(fval, 5)

    return cleaned


def _count_csv_rows(log_path: Path) -> int:
    """Count logged data rows excluding the header."""
    if not log_path.is_file():
        return 0
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    return max(0, len(rows) - 1)


def _read_latest_rows(log_path: Path, limit: int) -> list[dict[str, float | int]]:
    """Read the last `limit` typed rows from `log_path`."""
    if not log_path.is_file():
        return []
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        all_rows = list(reader)

    tail = all_rows[-limit:] if limit > 0 else all_rows
    typed: list[dict[str, float | int]] = []
    for row in tail:
        typed.append(
            {
                "timestamp_ms": int(float(row["timestamp_ms"])),
                "vib_rms_x": float(row["vib_rms_x"]),
                "vib_rms_y": float(row["vib_rms_y"]),
                "vib_rms_z": float(row["vib_rms_z"]),
                "vib_dom_hz": float(row["vib_dom_hz"]),
                "sound_rms": float(row["sound_rms"]),
                "vib_mag_rms": float(row["vib_mag_rms"]),
            }
        )
    return typed


def create_app(log_path: Path | None = None) -> Flask:
    """Build and configure the Flask ingest application."""
    target_log = Path(log_path) if log_path is not None else DEFAULT_LIVE_LOG
    write_lock = threading.Lock()
    flask_app = Flask(__name__)
    flask_app.config["ESP32_LOG_PATH"] = target_log

    @flask_app.get("/health")
    def health() -> tuple[Any, int]:
        with write_lock:
            n_rows = _count_csv_rows(target_log)
        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "toolwear_esp32_ingest",
                    "hardware_scope": "MPU6050 + sound_rms indicator only (never feeds 7-ch PHM2010 models)",
                    "log_path": str(target_log),
                    "columns": list(ESP32_LOG_HEADER),
                    "rows_logged": n_rows,
                }
            ),
            200,
        )

    @flask_app.post("/ingest")
    def ingest() -> tuple[Any, int]:
        payload = request.get_json(silent=True)
        if payload is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Invalid or missing JSON payload; set Content-Type: application/json.",
                    }
                ),
                400,
            )
        try:
            row = validate_ingest_payload(payload)
        except ValueError as exc:
            flask_app.logger.warning("REJECTED /ingest payload: %s", exc)
            return jsonify({"status": "error", "error": str(exc)}), 400

        with write_lock:
            target_log.parent.mkdir(parents=True, exist_ok=True)
            write_header = (not target_log.exists()) or target_log.stat().st_size == 0
            with target_log.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(ESP32_LOG_HEADER))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            total_rows = _count_csv_rows(target_log)

        flask_app.logger.info(
            "ACCEPTED window #%d ts=%s ms vib_mag_rms=%.5f g dom=%.2f Hz sound_rms=%.5f",
            total_rows,
            row["timestamp_ms"],
            row["vib_mag_rms"],
            row["vib_dom_hz"],
            row["sound_rms"],
        )
        return jsonify({"status": "accepted", "row": row, "total_rows": total_rows}), 201

    @flask_app.get("/latest")
    def latest() -> tuple[Any, int]:
        raw_limit = request.args.get("limit", default="120")
        try:
            limit = max(1, min(2000, int(raw_limit)))
        except ValueError:
            return jsonify({"status": "error", "error": f"Invalid limit parameter: {raw_limit!r}"}), 400

        with write_lock:
            rows = _read_latest_rows(target_log, limit=limit)
        return (
            jsonify(
                {
                    "status": "ok",
                    "count": len(rows),
                    "columns": list(ESP32_LOG_HEADER),
                    "rows": rows,
                }
            ),
            200,
        )

    return flask_app


app = create_app()


def main() -> None:
    """Run the Flask ESP32 ingest server from the command line."""
    import logging

    parser = argparse.ArgumentParser(description="ToolWearAI ESP32 Flask Ingest Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default 0.0.0.0 so ESP32 can reach laptop).")
    parser.add_argument("--port", type=int, default=5000, help="HTTP port (default 5000).")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LIVE_LOG, help="Output CSV path.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    srv_app = create_app(log_path=args.log_path)
    srv_app.logger.setLevel(logging.INFO)
    srv_app.logger.info("Starting ESP32 ingest server -> writing to %s", args.log_path)
    srv_app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
