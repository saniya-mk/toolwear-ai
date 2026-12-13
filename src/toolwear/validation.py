"""Strict input validation for CNC milling sensor CSVs and batch files.

Rejects malformed, truncated, wrong-column, wrong-sampling-rate, NaN/Inf, or
bad-unit inputs with clear, human-readable ValueError messages naming the file
and exact failure reason. Never silently coerces or repairs invalid data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_CHANNELS = ("Fx", "Fy", "Fz", "Vx", "Vy", "Vz", "AE_rms")
EXPECTED_SAMPLING_RATE_HZ = 50000

# Physical sanity ceilings to catch gross unit errors (e.g. kN/N or m/s^2 vs g)
# without rejecting legitimate high-wear CNC cuts.
MAX_FORCE_ABS_N = 50000.0
MAX_VIB_ABS_G = 1000.0
MAX_AE_ABS_V = 100.0

_BAD_UNIT_HEADER_PATTERN = re.compile(
    r"\((lbf|kn|mm/s|m/s2|m/s\^2|mm|in)\)|_(mm|kn|lbf)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidatedSignal:
    """Validated 7-channel sensor array and metadata."""

    signal: np.ndarray
    n_samples: int
    n_channels: int
    sampling_rate_hz: int
    has_header: bool
    source_name: str


def validate_sampling_rate(sampling_rate_hz: int | float, expected_hz: int = EXPECTED_SAMPLING_RATE_HZ) -> int:
    """Reject non-positive or mismatched sampling rates."""
    if not isinstance(sampling_rate_hz, (int, float)) or isinstance(sampling_rate_hz, bool):
        raise ValueError(f"Invalid sampling rate type: {sampling_rate_hz!r}")
    if sampling_rate_hz <= 0:
        raise ValueError(f"Sampling rate must be positive, got {sampling_rate_hz} Hz")
    if int(round(sampling_rate_hz)) != int(expected_hz):
        raise ValueError(
            f"Wrong sampling rate: got {sampling_rate_hz} Hz, expected {expected_hz} Hz "
            f"(PHM2010 sensor specification)."
        )
    return int(expected_hz)


def _check_header_columns(raw_cols: list[str], source_name: str) -> None:
    """Validate optional CSV header names and units strictly."""
    cleaned = [col.strip() for col in raw_cols]
    for col in cleaned:
        if _BAD_UNIT_HEADER_PATTERN.search(col):
            raise ValueError(
                f"Invalid units in header of '{source_name}' column '{col}'. "
                "Expected PHM2010 units: Fx/Fy/Fz in N, Vx/Vy/Vz in g, AE_rms in V, wear in um."
            )

    if len(cleaned) != len(EXPECTED_CHANNELS):
        raise ValueError(
            f"Wrong channel count in '{source_name}': header has {len(cleaned)} columns {cleaned}, "
            f"expected {len(EXPECTED_CHANNELS)} columns {list(EXPECTED_CHANNELS)}."
        )

    norm_actual = [c.lower().replace(" ", "_") for c in cleaned]
    norm_expected = [c.lower() for c in EXPECTED_CHANNELS]
    if norm_actual != norm_expected:
        raise ValueError(
            f"Wrong column names or order in '{source_name}': got {cleaned}, "
            f"expected {list(EXPECTED_CHANNELS)}."
        )


def _row_looks_like_header(cells: list[str]) -> bool:
    """Return True if any cell in the first row cannot be parsed as a float."""
    for cell in cells:
        try:
            float(cell)
        except ValueError:
            return True
    return False


def validate_signal_array(
    signal: np.ndarray,
    cfg: dict[str, Any],
    source_name: str = "<array>",
    sampling_rate_hz: int | float | None = None,
    min_samples: int | None = None,
) -> ValidatedSignal:
    """Validate an in-memory 2D sensor array `(samples, 7)` strictly."""
    expected_sr = int(cfg["data"]["sampling_rate_hz"])
    sr = validate_sampling_rate(expected_sr if sampling_rate_hz is None else sampling_rate_hz, expected_hz=expected_sr)

    arr = np.asarray(signal)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (samples, 7) for '{source_name}', got shape {arr.shape}")

    n_samples, n_channels = arr.shape
    expected_ch = len(cfg["data"]["channels"])
    if n_channels != expected_ch:
        raise ValueError(
            f"Wrong channel count in '{source_name}': found {n_channels} channels, "
            f"expected {expected_ch} ({', '.join(EXPECTED_CHANNELS)})."
        )

    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Non-numeric data type {arr.dtype} in '{source_name}'")

    arr_f = arr.astype(np.float64, copy=False)
    if np.isnan(arr_f).any() or np.isinf(arr_f).any():
        bad_rows = np.where(~np.isfinite(arr_f).all(axis=1))[0]
        first_bad = int(bad_rows[0]) + 1 if bad_rows.size else 1
        raise ValueError(
            f"Missing, NaN, or Inf values detected in '{source_name}' starting at data row {first_bad}."
        )

    req_samples = int(cfg["segmentation"]["window_samples"]) if min_samples is None else int(min_samples)
    if n_samples < req_samples:
        dur_s = n_samples / float(sr)
        req_s = req_samples / float(sr)
        min_sanity_rows = max(50, req_samples // 10)
        if n_samples < min_sanity_rows:
            raise ValueError(
                f"Recording below minimum signal length in '{source_name}': got {n_samples} rows "
                f"({dur_s:.4f} s at {sr} Hz), below minimum {min_sanity_rows} rows and "
                f"need at least {req_samples} samples ({req_s:.3f} s) for 1 window."
            )
        raise ValueError(
            f"Recording too short for 1 window in '{source_name}': got {n_samples} samples "
            f"({dur_s:.3f} s at {sr} Hz), need at least {req_samples} samples ({req_s:.3f} s)."
        )

    # Sanity check physical magnitudes to catch gross unit mismatches.
    max_f = float(np.max(np.abs(arr_f[:, :3])))
    max_v = float(np.max(np.abs(arr_f[:, 3:6])))
    max_ae = float(np.max(np.abs(arr_f[:, 6])))
    if max_f > MAX_FORCE_ABS_N or max_v > MAX_VIB_ABS_G or max_ae > MAX_AE_ABS_V:
        raise ValueError(
            f"Out-of-range sensor magnitudes (possible unit error) in '{source_name}': "
            f"max|F|={max_f:.1f} N, max|V|={max_v:.1f} g, max|AE|={max_ae:.1f} V."
        )

    return ValidatedSignal(
        signal=arr_f.astype(np.float32),
        n_samples=n_samples,
        n_channels=n_channels,
        sampling_rate_hz=sr,
        has_header=False,
        source_name=source_name,
    )


def validate_cut_csv(
    csv_path: Path,
    cfg: dict[str, Any],
    sampling_rate_hz: int | float | None = None,
    min_samples: int | None = None,
) -> ValidatedSignal:
    """Validate and load a single cut/window CSV file strictly."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"Non-CSV file rejected '{path.name}': expected a .csv file, got '{path.suffix or 'no extension'}'."
        )

    expected_sr = int(cfg["data"]["sampling_rate_hz"])
    sr = validate_sampling_rate(expected_sr if sampling_rate_hz is None else sampling_rate_hz, expected_hz=expected_sr)

    raw_bytes = path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError(f"Non-CSV binary content detected in '{path.name}'.")

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first_non_empty = ""
        for line in handle:
            if line.strip():
                first_non_empty = line.strip()
                break

    if not first_non_empty:
        raise ValueError(f"Empty CSV file: '{path.name}'")

    first_cells = [c.strip() for c in first_non_empty.split(",")]
    has_header = _row_looks_like_header(first_cells)
    if has_header:
        _check_header_columns(first_cells, path.name)
    elif len(first_cells) != len(EXPECTED_CHANNELS):
        raise ValueError(
            f"Wrong channel count in '{path.name}': first row has {len(first_cells)} columns, "
            f"expected {len(EXPECTED_CHANNELS)} ({', '.join(EXPECTED_CHANNELS)})."
        )

    skiprows = 1 if has_header else 0
    try:
        df = pd.read_csv(
            path,
            header=None,
            skiprows=skiprows,
            skipinitialspace=True,
            dtype=str,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV '{path.name}' contains no signal data rows.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV '{path.name}': {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV '{path.name}' contains no signal data rows.")

    expected_ch = len(cfg["data"]["channels"])
    if df.shape[1] != expected_ch:
        raise ValueError(
            f"Wrong channel count in '{path.name}': found {df.shape[1]} columns, "
            f"expected {expected_ch} ({', '.join(EXPECTED_CHANNELS)})."
        )

    arr = np.empty((len(df), expected_ch), dtype=np.float64)
    for col_idx in range(expected_ch):
        col_str = df.iloc[:, col_idx].fillna("").astype(str).str.strip()
        # Reject explicit NaN/Inf strings or non-numeric cells with exact line numbers.
        numeric = pd.to_numeric(col_str, errors="coerce")
        bad_mask = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=np.float64, na_value=np.nan))
        if bad_mask.any():
            bad_idx = int(np.where(bad_mask.to_numpy())[0][0])
            file_line = bad_idx + 1 + skiprows
            raw_val = col_str.iloc[bad_idx]
            raise ValueError(
                f"Invalid or missing value in '{path.name}' at line {file_line}, "
                f"column {col_idx + 1} ({EXPECTED_CHANNELS[col_idx]}): {raw_val!r}."
            )
        arr[:, col_idx] = numeric.to_numpy(dtype=np.float64)

    validated = validate_signal_array(
        arr,
        cfg,
        source_name=path.name,
        sampling_rate_hz=sr,
        min_samples=min_samples,
    )
    return ValidatedSignal(
        signal=validated.signal,
        n_samples=validated.n_samples,
        n_channels=validated.n_channels,
        sampling_rate_hz=validated.sampling_rate_hz,
        has_header=has_header,
        source_name=path.name,
    )


def validate_batch_csv(
    csv_path: Path,
    cfg: dict[str, Any],
    sampling_rate_hz: int | float | None = None,
) -> pd.DataFrame:
    """Validate a multi-cut batch CSV (`cut_id`, 7 sensor channels, optional `true_wear_um`)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch CSV not found: {path}")

    expected_sr = int(cfg["data"]["sampling_rate_hz"])
    validate_sampling_rate(expected_sr if sampling_rate_hz is None else sampling_rate_hz, expected_hz=expected_sr)

    df = pd.read_csv(path, skipinitialspace=True)
    if df.empty:
        raise ValueError(f"Batch CSV '{path.name}' is empty.")

    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if _BAD_UNIT_HEADER_PATTERN.search(col) or col.lower() in {"true_wear_mm", "wear_mm"}:
            raise ValueError(
                f"Invalid units in batch CSV '{path.name}' column '{col}'. Wear must be in micrometres (true_wear_um)."
            )

    required = ["cut_id", *EXPECTED_CHANNELS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Batch CSV '{path.name}' missing required columns {missing}. Expected {required}."
        )

    check_cols = required + (["true_wear_um"] if "true_wear_um" in df.columns else [])
    for col in check_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any() or not np.isfinite(series.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Batch CSV '{path.name}' has missing/NaN/Inf values in column '{col}'.")
        df[col] = series

    if "true_wear_um" in df.columns and (df["true_wear_um"] < 0).any():
        raise ValueError(f"Batch CSV '{path.name}' contains negative wear values in 'true_wear_um'.")

    win_samples = int(cfg["segmentation"]["window_samples"])
    for cut_id, group in df.groupby("cut_id"):
        if len(group) < win_samples:
            raise ValueError(
                f"Cut {cut_id} in '{path.name}' is too short ({len(group)} rows < {win_samples} required)."
            )
    return df
