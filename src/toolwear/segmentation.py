"""Steady-cutting segment detection and non-overlapping window extraction.

PHM2010 recordings include tool entry (air cutting) and tool exit around the
engaged milling pass. This module detects the steady-cutting region using a
rolling RMS of the 3-axis cutting force against a fraction of the cut's median,
falls back to the central 60% if detection fails, and extracts K evenly spread
non-overlapping windows from that steady segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SteadySegment:
    """Result of steady-cutting detection on one multi-channel recording."""

    start_idx: int
    end_idx: int
    used_fallback: bool
    threshold: float
    median_rms: float
    rolling_rms: np.ndarray


def compute_rolling_force_rms(signal: np.ndarray, window: int = 2500) -> np.ndarray:
    """Compute rolling RMS of the 3D cutting force magnitude (Fx, Fy, Fz)."""
    if signal.ndim != 2 or signal.shape[1] < 3:
        raise ValueError(f"Expected 2D signal with >= 3 force columns, got shape {signal.shape}")
    if window < 1:
        raise ValueError(f"rolling_window must be >= 1, got {window}")

    n_samples = signal.shape[0]
    eff_window = min(window, n_samples)
    force_sq = np.sum(signal[:, :3].astype(np.float64) ** 2, axis=1)
    cumsum = np.empty(n_samples + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(force_sq, out=cumsum[1:])
    window_mean_sq = (cumsum[eff_window:] - cumsum[:-eff_window]) / float(eff_window)
    return np.sqrt(np.maximum(window_mean_sq, 0.0))


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    """Return `(start, end)` indices of the longest contiguous True run in mask."""
    if mask.size == 0 or not np.any(mask):
        return None
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    best_idx = int(np.argmax(ends - starts))
    return int(starts[best_idx]), int(ends[best_idx])


def detect_steady_segment(
    signal: np.ndarray,
    rolling_window: int = 2500,
    force_fraction: float = 0.4,
    fallback_central_fraction: float = 0.6,
    min_length: int = 40000,
) -> SteadySegment:
    """Detect the steady-cutting sample interval `[start_idx, end_idx)`.

    Falls back to the central `fallback_central_fraction` (default 60%) if no
    contiguous engaged run meets `min_length`.
    """
    n_samples = signal.shape[0]
    eff_window = min(rolling_window, n_samples)
    rolling_rms = compute_rolling_force_rms(signal, window=eff_window)
    median_rms = float(np.median(rolling_rms)) if rolling_rms.size else 0.0
    threshold = float(force_fraction) * median_rms

    run = _longest_true_run(rolling_rms >= threshold) if median_rms > 0.0 else None
    if run is not None:
        run_start, run_end = run
        start_idx = run_start
        end_idx = min(n_samples, run_end + eff_window - 1)
        if (end_idx - start_idx) >= min_length:
            return SteadySegment(
                start_idx=start_idx,
                end_idx=end_idx,
                used_fallback=False,
                threshold=threshold,
                median_rms=median_rms,
                rolling_rms=rolling_rms,
            )

    # Central 60% fallback when engagement detection fails or is too short.
    central_len = max(1, int(round(n_samples * fallback_central_fraction)))
    fb_start = max(0, (n_samples - central_len) // 2)
    fb_end = min(n_samples, fb_start + central_len)
    return SteadySegment(
        start_idx=fb_start,
        end_idx=fb_end,
        used_fallback=True,
        threshold=threshold,
        median_rms=median_rms,
        rolling_rms=rolling_rms,
    )


def extract_windows(
    signal: np.ndarray,
    start_idx: int,
    end_idx: int,
    window_samples: int = 5000,
    windows_per_cut: int = 8,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract `windows_per_cut` evenly spread non-overlapping windows from `[start_idx, end_idx)`."""
    if window_samples < 1 or windows_per_cut < 1:
        raise ValueError("window_samples and windows_per_cut must be >= 1")
    if start_idx < 0 or end_idx > signal.shape[0] or start_idx >= end_idx:
        raise ValueError(
            f"Invalid steady-segment bounds [{start_idx}, {end_idx}) for signal length {signal.shape[0]}"
        )

    seg_len = end_idx - start_idx
    required = window_samples * windows_per_cut
    if seg_len < required:
        raise ValueError(
            f"Segment length ({seg_len} samples) is too short for {windows_per_cut} "
            f"non-overlapping windows of {window_samples} samples (need {required})."
        )

    # Spread window start offsets uniformly while guaranteeing zero overlap.
    slack = seg_len - required
    if windows_per_cut == 1:
        offsets = [start_idx + slack // 2]
    else:
        gaps = np.linspace(0, slack, num=windows_per_cut, dtype=np.int64)
        offsets = [start_idx + int(gaps[i]) + i * window_samples for i in range(windows_per_cut)]

    windows = np.stack(
        [signal[pos : pos + window_samples, :] for pos in offsets],
        axis=0,
    )
    spans = [(pos, pos + window_samples) for pos in offsets]
    return windows, spans


def segment_and_window_cut(
    signal: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, SteadySegment, list[tuple[int, int]]]:
    """Run steady-cut detection and window extraction using `config.yaml` settings."""
    seg_cfg = cfg["segmentation"]
    window_samples = int(seg_cfg["window_samples"])
    windows_per_cut = int(seg_cfg["windows_per_cut"])
    min_required = window_samples * windows_per_cut

    segment = detect_steady_segment(
        signal,
        rolling_window=int(seg_cfg["rolling_rms_window_samples"]),
        force_fraction=float(seg_cfg["steady_force_fraction"]),
        fallback_central_fraction=float(seg_cfg["fallback_central_fraction"]),
        min_length=min_required,
    )
    # If the detected steady segment fits fewer than K windows, fall back to central 60%
    # or the full signal if even central 60% is slightly smaller than K * window_samples.
    if (segment.end_idx - segment.start_idx) < min_required and signal.shape[0] >= min_required:
        segment = SteadySegment(
            start_idx=0,
            end_idx=signal.shape[0],
            used_fallback=True,
            threshold=segment.threshold,
            median_rms=segment.median_rms,
            rolling_rms=segment.rolling_rms,
        )

    windows, spans = extract_windows(
        signal,
        start_idx=segment.start_idx,
        end_idx=segment.end_idx,
        window_samples=window_samples,
        windows_per_cut=windows_per_cut,
    )
    return windows, segment, spans
