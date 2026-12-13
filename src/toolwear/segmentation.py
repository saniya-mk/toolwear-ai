"""Steady-cutting segment detection and non-overlapping window extraction.

PHM2010 recordings include tool entry (air cutting) and tool exit around the
engaged milling pass. This module detects the steady-cutting region using a
rolling RMS of the 3-axis cutting force against a fraction of the cut's median,
falls back to the central 60% if detection fails, trims a configurable margin at
each end (default 10%), extracts K evenly spread non-overlapping windows, and
drops any window whose force RMS is below 80% of the steady median or that
contains a spike above the configured limit.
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
    inner_start_idx: int
    inner_end_idx: int
    used_fallback: bool
    threshold: float
    median_rms: float
    steady_median_rms: float
    rolling_rms: np.ndarray


@dataclass(frozen=True)
class WindowQualityStats:
    """Window quality filtering summary for one cut."""

    candidate_windows: int
    kept_windows: int
    dropped_low_rms: int
    dropped_spike: int

    @property
    def dropped_total(self) -> int:
        return self.dropped_low_rms + self.dropped_spike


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


def _apply_steady_margin(
    start_idx: int,
    end_idx: int,
    margin_fraction: float,
    min_inner_length: int,
) -> tuple[int, int]:
    """Skip at least `margin_fraction` of `[start_idx, end_idx)` at both ends."""
    seg_len = end_idx - start_idx
    margin = int(np.ceil(float(margin_fraction) * seg_len)) if margin_fraction > 0.0 else 0
    inner_start = start_idx + margin
    inner_end = end_idx - margin
    if (inner_end - inner_start) >= min_inner_length:
        return inner_start, inner_end
    return start_idx, end_idx


def detect_steady_segment(
    signal: np.ndarray,
    rolling_window: int = 2500,
    force_fraction: float = 0.4,
    fallback_central_fraction: float = 0.6,
    min_length: int = 40000,
    margin_fraction: float = 0.10,
) -> SteadySegment:
    """Detect the steady-cutting sample interval and its trimmed inner span.

    Falls back to the central `fallback_central_fraction` (default 60%) if no
    contiguous engaged run meets `min_length` after the end margins are applied.
    """
    n_samples = signal.shape[0]
    eff_window = min(rolling_window, n_samples)
    rolling_rms = compute_rolling_force_rms(signal, window=eff_window)
    median_rms = float(np.median(rolling_rms)) if rolling_rms.size else 0.0
    threshold = float(force_fraction) * median_rms

    min_engaged = int(np.ceil(min_length / max(1e-6, 1.0 - 2.0 * margin_fraction)))
    run = _longest_true_run(rolling_rms >= threshold) if median_rms > 0.0 else None
    used_fallback = True
    start_idx = 0
    end_idx = n_samples

    if run is not None:
        run_start, run_end = run
        cand_start = run_start
        cand_end = min(n_samples, run_end + eff_window - 1)
        if (cand_end - cand_start) >= max(min_length, min_engaged):
            start_idx = cand_start
            end_idx = cand_end
            used_fallback = False

    if used_fallback:
        central_len = max(min_length, int(round(n_samples * fallback_central_fraction)))
        central_len = min(n_samples, central_len)
        start_idx = max(0, (n_samples - central_len) // 2)
        end_idx = min(n_samples, start_idx + central_len)

    inner_start, inner_end = _apply_steady_margin(
        start_idx,
        end_idx,
        margin_fraction=margin_fraction,
        min_inner_length=min_length,
    )

    rms_slice_end = max(inner_start + 1, min(rolling_rms.size, inner_end - eff_window + 1))
    rms_slice = rolling_rms[inner_start:rms_slice_end]
    steady_median_rms = float(np.median(rms_slice)) if rms_slice.size else median_rms

    return SteadySegment(
        start_idx=start_idx,
        end_idx=end_idx,
        inner_start_idx=inner_start,
        inner_end_idx=inner_end,
        used_fallback=used_fallback,
        threshold=threshold,
        median_rms=median_rms,
        steady_median_rms=steady_median_rms,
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


def filter_quality_windows(
    windows: np.ndarray,
    spans: list[tuple[int, int]],
    steady_median_rms: float,
    min_force_rms_fraction: float = 0.80,
    max_spike_factor: float = 5.0,
) -> tuple[np.ndarray, list[tuple[int, int]], WindowQualityStats]:
    """Drop windows with low force RMS or excessive spikes relative to steady median."""
    if len(windows) != len(spans):
        raise ValueError("windows and spans must have the same length")

    # Skip filtering if steady median RMS is zero (e.g. uncalibrated synthetic zeros).
    if steady_median_rms <= 0.0:
        stats = WindowQualityStats(
            candidate_windows=len(windows),
            kept_windows=len(windows),
            dropped_low_rms=0,
            dropped_spike=0,
        )
        return windows, spans, stats

    min_rms = float(min_force_rms_fraction) * float(steady_median_rms)
    max_peak = float(max_spike_factor) * float(steady_median_rms)

    kept_indices: list[int] = []
    dropped_low_rms = 0
    dropped_spike = 0

    for idx in range(len(windows)):
        f_mag = np.sqrt(np.sum(windows[idx, :, :3].astype(np.float64) ** 2, axis=1))
        w_rms = float(np.sqrt(np.mean(f_mag ** 2)))
        w_peak = float(np.max(f_mag))
        if w_rms < min_rms:
            dropped_low_rms += 1
            continue
        if w_peak > max_peak:
            dropped_spike += 1
            continue
        kept_indices.append(idx)

    if kept_indices:
        filtered_windows = windows[kept_indices]
        filtered_spans = [spans[i] for i in kept_indices]
    else:
        filtered_windows = windows[:0]
        filtered_spans = []

    stats = WindowQualityStats(
        candidate_windows=len(windows),
        kept_windows=len(kept_indices),
        dropped_low_rms=dropped_low_rms,
        dropped_spike=dropped_spike,
    )
    return filtered_windows, filtered_spans, stats


def segment_and_window_cut(
    signal: np.ndarray,
    cfg: dict[str, Any],
    return_stats: bool = False,
) -> tuple[Any, ...]:
    """Run steady-cut detection, 10% end-margin skip, windowing, and quality filtering."""
    seg_cfg = cfg["segmentation"]
    window_samples = int(seg_cfg["window_samples"])
    windows_per_cut = int(seg_cfg["windows_per_cut"])
    margin_fraction = float(seg_cfg.get("steady_margin_fraction", 0.10))
    min_rms_frac = float(seg_cfg.get("min_window_force_rms_fraction", 0.80))
    max_spike_factor = float(seg_cfg.get("max_window_spike_factor", 5.0))
    min_required = window_samples * windows_per_cut

    segment = detect_steady_segment(
        signal,
        rolling_window=int(seg_cfg["rolling_rms_window_samples"]),
        force_fraction=float(seg_cfg["steady_force_fraction"]),
        fallback_central_fraction=float(seg_cfg["fallback_central_fraction"]),
        min_length=min_required,
        margin_fraction=margin_fraction,
    )

    if (segment.inner_end_idx - segment.inner_start_idx) < min_required and signal.shape[0] >= min_required:
        inner_start, inner_end = _apply_steady_margin(
            0, signal.shape[0], margin_fraction=margin_fraction, min_inner_length=min_required
        )
        segment = SteadySegment(
            start_idx=0,
            end_idx=signal.shape[0],
            inner_start_idx=inner_start,
            inner_end_idx=inner_end,
            used_fallback=True,
            threshold=segment.threshold,
            median_rms=segment.median_rms,
            steady_median_rms=segment.steady_median_rms,
            rolling_rms=segment.rolling_rms,
        )

    windows, spans = extract_windows(
        signal,
        start_idx=segment.inner_start_idx,
        end_idx=segment.inner_end_idx,
        window_samples=window_samples,
        windows_per_cut=windows_per_cut,
    )
    filtered_windows, filtered_spans, stats = filter_quality_windows(
        windows,
        spans,
        steady_median_rms=segment.steady_median_rms,
        min_force_rms_fraction=min_rms_frac,
        max_spike_factor=max_spike_factor,
    )

    if return_stats:
        return filtered_windows, segment, filtered_spans, stats
    return filtered_windows, segment, filtered_spans
