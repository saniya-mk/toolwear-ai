"""Clearly labelled synthetic fallback dataset generator (Rule R2).

Used ONLY when real PHM2010 files are absent from `data/raw/`, or in fast
end-to-end tests. Every output produced from this generator carries
`data_source = "synthetic"`, and synthetic metrics must never be reported as
real PHM2010 accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_SOURCE = "synthetic"


@dataclass(frozen=True)
class SyntheticCutterData:
    """In-memory synthetic run-to-failure cutter recording."""

    cutter: str
    data_source: str
    wear_df: pd.DataFrame | None
    signals_by_cut: dict[int, np.ndarray]


def generate_synthetic_cut_signal(
    wear_um: float,
    n_samples: int = 80000,
    sampling_rate_hz: int = 50000,
    seed: int = 42,
    include_air_gaps: bool = True,
) -> np.ndarray:
    """Synthesize a 7-channel CNC milling cut `(Fx, Fy, Fz, Vx, Vy, Vz, AE_rms)`.

    Simulates brief tool entry/exit air regions at the start and end when
    `include_air_gaps=True`, plus wear-modulated tooth-passing harmonics.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(sampling_rate_hz)
    wear_scale = max(0.2, float(wear_um) / 100.0)

    # Spindle / tooth-passing tones plus higher-frequency chatter/AE activity.
    f_tooth = 173.0
    envelope = np.ones(n_samples, dtype=np.float64)
    if include_air_gaps and n_samples >= 20000:
        air_len = max(2500, n_samples // 10)
        envelope[:air_len] = 0.05
        envelope[-air_len:] = 0.05

    fx = envelope * (8.0 * wear_scale * np.sin(2 * np.pi * f_tooth * t) + 2.5 * wear_scale * np.sin(2 * np.pi * 2 * f_tooth * t))
    fy = envelope * (10.0 * wear_scale * np.cos(2 * np.pi * f_tooth * t) + 3.0 * wear_scale * np.sin(2 * np.pi * 3 * f_tooth * t))
    fz = envelope * (14.0 * wear_scale + 5.0 * wear_scale * np.sin(2 * np.pi * f_tooth * t + 0.4))

    vx = envelope * (0.08 * wear_scale * np.sin(2 * np.pi * 420.0 * t)) + rng.normal(0.0, 0.02 * wear_scale, n_samples)
    vy = envelope * (0.09 * wear_scale * np.cos(2 * np.pi * 510.0 * t)) + rng.normal(0.0, 0.02 * wear_scale, n_samples)
    vz = envelope * (0.07 * wear_scale * np.sin(2 * np.pi * 630.0 * t)) + rng.normal(0.0, 0.02 * wear_scale, n_samples)
    ae = envelope * (0.015 * wear_scale + 0.004 * np.abs(np.sin(2 * np.pi * 1200.0 * t))) + rng.normal(0.0, 0.002, n_samples)

    fx += rng.normal(0.0, 0.4, n_samples)
    fy += rng.normal(0.0, 0.4, n_samples)
    fz += rng.normal(0.0, 0.5, n_samples)

    return np.column_stack([fx, fy, fz, vx, vy, vz, ae]).astype(np.float32)


def generate_synthetic_wear_table(
    cutter: str,
    n_cuts: int = 315,
    mode: str = "mean",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a monotonic synthetic 3-flute wear curve for a cutter."""
    rng = np.random.default_rng(seed)
    cuts = np.arange(1, n_cuts + 1, dtype=int)
    progress = np.linspace(0.0, 1.0, n_cuts)
    base = 30.0 + 145.0 * (0.55 * progress + 0.45 * (progress ** 2))
    flute_1 = np.maximum.accumulate(base + rng.normal(0.0, 1.5, n_cuts))
    flute_2 = np.maximum.accumulate(base * 1.03 + rng.normal(0.0, 1.5, n_cuts))
    flute_3 = np.maximum.accumulate(base * 0.97 + rng.normal(0.0, 1.5, n_cuts))

    df = pd.DataFrame(
        {
            "cut": cuts,
            "flute_1": flute_1,
            "flute_2": flute_2,
            "flute_3": flute_3,
        }
    )
    flutes = df[["flute_1", "flute_2", "flute_3"]]
    df["wear_mean_um"] = flutes.mean(axis=1)
    df["wear_max_um"] = flutes.max(axis=1)
    df["wear_um"] = df["wear_mean_um"] if mode == "mean" else df["wear_max_um"]
    df["data_source"] = DATA_SOURCE
    df["cutter"] = cutter
    return df


def generate_synthetic_cutter(
    cutter: str,
    n_cuts: int = 30,
    n_samples: int = 60000,
    sampling_rate_hz: int = 50000,
    labelled: bool = True,
    mode: str = "mean",
    seed: int = 42,
) -> SyntheticCutterData:
    """Generate a compact synthetic cutter dataset for offline/fallback testing."""
    wear_df = generate_synthetic_wear_table(cutter, n_cuts=n_cuts, mode=mode, seed=seed)
    signals: dict[int, np.ndarray] = {}
    for row in wear_df.itertuples(index=False):
        signals[int(row.cut)] = generate_synthetic_cut_signal(
            wear_um=float(row.wear_um),
            n_samples=n_samples,
            sampling_rate_hz=sampling_rate_hz,
            seed=seed + int(row.cut),
        )
    return SyntheticCutterData(
        cutter=cutter,
        data_source=DATA_SOURCE,
        wear_df=wear_df if labelled else None,
        signals_by_cut=signals,
    )
