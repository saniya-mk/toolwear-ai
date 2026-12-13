"""Simulate an ESP32 MPU6050 + Sound Sensor stream by POSTing feature windows to `ingest_server.py`.

Generates burst-window summaries matching the exact JSON and CSV schema of
`firmware/esp32_rig/esp32_rig.ino` and `data/samples/ESP32_SIMULATED_rig_log.csv`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np


def generate_simulated_windows(
    count: int = 30,
    seed: int = 2026,
    step_ms: int = 250,
    drift_start: float = 1.0,
    drift_end: float = 1.48,
) -> list[dict[str, float | int]]:
    """Create `count` synthetic MPU6050 + sound windows transitioning from baseline to elevated."""
    rng = np.random.default_rng(seed)
    windows: list[dict[str, float | int]] = []
    for i in range(count):
        frac = i / float(max(1, count - 1))
        drift = drift_start + (drift_end - drift_start) * frac
        vx = round(max(0.005, float(0.080 * drift + rng.normal(0.0, 0.004))), 5)
        vy = round(max(0.005, float(0.090 * drift + rng.normal(0.0, 0.004))), 5)
        vz = round(max(0.005, float(0.072 * drift + rng.normal(0.0, 0.004))), 5)
        vmag = round(math.sqrt(vx * vx + vy * vy + vz * vz), 5)
        dom_hz = round(max(10.0, float(170.0 + 18.0 * frac + rng.normal(0.0, 2.5))), 2)
        snd = round(min(1.0, max(0.01, float(0.180 * drift + rng.normal(0.0, 0.008)))), 5)
        windows.append(
            {
                "timestamp_ms": int((i + 1) * step_ms),
                "vib_rms_x": vx,
                "vib_rms_y": vy,
                "vib_rms_z": vz,
                "vib_dom_hz": dom_hz,
                "sound_rms": snd,
                "vib_mag_rms": vmag,
            }
        )
    return windows


def post_window(url: str, payload: dict[str, Any], timeout: float = 3.0) -> tuple[int, dict[str, Any]]:
    """POST one JSON window to `url` and return `(http_status, response_json)`."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate ESP32 window POSTs to ToolWearAI ingest server")
    parser.add_argument("--url", default="http://127.0.0.1:5000/ingest", help="Target /ingest endpoint URL.")
    parser.add_argument("--count", type=int, default=30, help="Number of windows to generate and POST.")
    parser.add_argument("--interval", type=float, default=0.02, help="Pause in seconds between POSTs.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    args = parser.parse_args()

    windows = generate_simulated_windows(count=args.count, seed=args.seed)
    print(f"Posting {len(windows)} simulated ESP32 windows to {args.url} ...")
    for idx, win in enumerate(windows, start=1):
        try:
            status, resp = post_window(args.url, win)
            print(
                f"[{idx:02d}/{len(windows):02d}] HTTP {status} | ts={win['timestamp_ms']} ms | "
                f"vib_mag_rms={win['vib_mag_rms']:.5f} g | dom={win['vib_dom_hz']:.2f} Hz | "
                f"sound={win['sound_rms']:.5f} | total_rows={resp.get('total_rows')}"
            )
        except urllib.error.URLError as exc:
            print(f"ERROR posting window {idx}: {exc}")
            raise SystemExit(1) from exc
        if args.interval > 0:
            time.sleep(args.interval)
    print("Done.")


if __name__ == "__main__":
    main()
