"""Streaming, tolerant loader and file discovery for the PHM2010 dataset.

Supports both the nested archive layout (`data/raw/c1/c1/c_1_001.csv` +
`data/raw/c1/c1_wear.csv`) and the flat layout (`data/raw/c1/c_1_001.csv` +
`data/raw/c1/c1_wear.csv`). Processes one cut CSV at a time so full cutters load
well within laptop RAM limits (Rule R6).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

LABELLED_CUTTERS = ("c1", "c4", "c6")
UNLABELLED_CUTTERS = ("c2", "c3", "c5")
ALL_CUTTERS = ("c1", "c2", "c3", "c4", "c5", "c6")
EXPECTED_CUTS = 315
EXPECTED_CHANNELS = 7
CHANNEL_NAMES = ("Fx", "Fy", "Fz", "Vx", "Vy", "Vz", "AE_rms")

_CUT_ALIASES = {"cut", "cut_id", "cut_no", "cut_number", "id"}
_FLUTE1_ALIASES = {"flute_1", "flute1", "f1", "flute_one"}
_FLUTE2_ALIASES = {"flute_2", "flute2", "f2", "flute_two"}
_FLUTE3_ALIASES = {"flute_3", "flute3", "f3", "flute_three"}


@dataclass(frozen=True)
class CutterDiscovery:
    """Resolved paths and validation summary for one PHM2010 cutter."""

    cutter: str
    layout: str  # "nested", "flat", or "missing"
    cut_dir: Path | None
    cut_files: tuple[Path, ...]
    wear_file: Path | None
    wear_rows: int | None
    wear_header: tuple[str, ...] | None
    sample_cols: int | None
    errors: tuple[str, ...]


def _cut_number_key(path: Path) -> tuple[int, str]:
    """Sort cut files numerically by the trailing index in c_<id>_<num>.csv."""
    match = re.search(r"_(\d+)\.csv$", path.name, flags=re.IGNORECASE)
    return (int(match.group(1)) if match else -1, path.name)


def extract_cut_id(path: Path) -> int:
    """Parse the integer cut index (1..315) from a filename like c_1_042.csv."""
    match = re.search(r"_(\d+)\.csv$", path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot extract cut number from filename: {path}")
    return int(match.group(1))


def discover_cutter_files(
    raw_dir: Path,
    cutter: str,
    require_wear_for_labelled: bool = True,
) -> CutterDiscovery:
    """Locate cut CSVs and optional wear CSV for a cutter in nested or flat layout."""
    cutter_root = Path(raw_dir) / cutter
    errors: list[str] = []

    if not cutter_root.is_dir():
        return CutterDiscovery(
            cutter=cutter,
            layout="missing",
            cut_dir=None,
            cut_files=(),
            wear_file=None,
            wear_rows=None,
            wear_header=None,
            sample_cols=None,
            errors=(f"Missing cutter folder: {cutter_root}",),
        )

    cutter_num = cutter.lstrip("c")
    cut_pattern = re.compile(rf"^c_{re.escape(cutter_num)}_\d+\.csv$", re.IGNORECASE)

    nested_dir = cutter_root / cutter
    nested_files = (
        sorted(
            (p for p in nested_dir.iterdir() if p.is_file() and cut_pattern.match(p.name)),
            key=_cut_number_key,
        )
        if nested_dir.is_dir()
        else []
    )
    flat_files = sorted(
        (p for p in cutter_root.iterdir() if p.is_file() and cut_pattern.match(p.name)),
        key=_cut_number_key,
    )

    if nested_files:
        layout = "nested"
        cut_dir: Path | None = nested_dir
        cut_files = tuple(nested_files)
    elif flat_files:
        layout = "flat"
        cut_dir = cutter_root
        cut_files = tuple(flat_files)
    else:
        layout = "missing"
        cut_dir = None
        cut_files = ()
        errors.append(
            f"No cut CSVs matching c_{cutter_num}_*.csv found in {nested_dir} or {cutter_root}"
        )

    wear_candidates = [
        cutter_root / f"{cutter}_wear.csv",
        nested_dir / f"{cutter}_wear.csv",
    ]
    wear_file = next((p for p in wear_candidates if p.is_file()), None)

    wear_rows: int | None = None
    wear_header: tuple[str, ...] | None = None
    if wear_file is not None:
        try:
            with wear_file.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                rows = [row for row in reader if any(cell.strip() for cell in row)]
            if not rows:
                errors.append(f"Wear file is empty: {wear_file}")
            else:
                wear_header = tuple(col.strip() for col in rows[0])
                wear_rows = len(rows) - 1
                if len(wear_header) < 4:
                    errors.append(
                        f"Expected at least 4 columns (cut + 3 flutes) in {wear_file}, got {wear_header}"
                    )
        except OSError as exc:
            errors.append(f"Failed to read wear file {wear_file}: {exc}")
    elif require_wear_for_labelled and cutter in LABELLED_CUTTERS:
        errors.append(f"Missing required wear file for labelled cutter {cutter}: {wear_candidates[0]}")

    if cut_files and len(cut_files) != EXPECTED_CUTS:
        errors.append(
            f"Expected {EXPECTED_CUTS} cut files for {cutter}, found {len(cut_files)} in {cut_dir}"
        )
    if wear_rows is not None and cut_files and wear_rows != len(cut_files):
        errors.append(
            f"Wear row count ({wear_rows}) does not match cut file count ({len(cut_files)}) for {cutter}"
        )

    # Spot-check first and last cut CSV without loading full files into RAM.
    sample_cols: int | None = None
    if cut_files:
        for sample_path in (cut_files[0], cut_files[-1]):
            try:
                with sample_path.open("r", encoding="utf-8") as handle:
                    first_line = handle.readline().strip()
                    second_line = handle.readline().strip()
                if not first_line:
                    errors.append(f"First line is empty in {sample_path}")
                    continue
                first_parts = [item.strip() for item in first_line.split(",")]
                sample_cols = len(first_parts)
                if sample_cols != EXPECTED_CHANNELS:
                    errors.append(
                        f"Expected {EXPECTED_CHANNELS} columns in {sample_path}, got {sample_cols}"
                    )
                # Accept an optional text header if the second line is numeric.
                try:
                    for val in first_parts:
                        float(val)
                except ValueError:
                    if not second_line:
                        errors.append(f"Header only with no data rows in {sample_path}")
                    else:
                        second_parts = [item.strip() for item in second_line.split(",")]
                        for val in second_parts:
                            float(val)
            except (OSError, ValueError) as exc:
                errors.append(f"Invalid cut file {sample_path}: {exc}")

    return CutterDiscovery(
        cutter=cutter,
        layout=layout,
        cut_dir=cut_dir,
        cut_files=cut_files,
        wear_file=wear_file,
        wear_rows=wear_rows,
        wear_header=wear_header,
        sample_cols=sample_cols,
        errors=tuple(errors),
    )


def validate_raw_dataset(raw_dir: Path) -> list[CutterDiscovery]:
    """Inspect all six PHM2010 cutter folders under raw_dir."""
    return [discover_cutter_files(raw_dir, cutter) for cutter in ALL_CUTTERS]


def _resolve_wear_columns(columns: list[str], wear_file: Path) -> dict[str, str]:
    """Map raw CSV column names (stripped, case-insensitive) to canonical names."""
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    mapping: dict[str, str] = {}

    for target, aliases in (
        ("cut", _CUT_ALIASES),
        ("flute_1", _FLUTE1_ALIASES),
        ("flute_2", _FLUTE2_ALIASES),
        ("flute_3", _FLUTE3_ALIASES),
    ):
        found = next((orig for norm, orig in normalized.items() if norm in aliases), None)
        if found is None:
            raise ValueError(
                f"Wear file {wear_file} is missing '{target}' column "
                f"(accepted aliases: {sorted(aliases)}; found headers: {columns})"
            )
        mapping[found] = target
    return mapping


def load_wear_table(wear_file: Path, mode: str = "mean") -> pd.DataFrame:
    """Load and validate a PHM2010 wear CSV, storing both mean and max flute wear.

    Parameters
    ----------
    wear_file:
        Path to `c1_wear.csv`, `c4_wear.csv`, or `c6_wear.csv`.
    mode:
        `"mean"` (default) or `"max"` across the three flutes for `wear_um`.
    """
    if mode not in {"mean", "max"}:
        raise ValueError(f"wear_target_mode must be 'mean' or 'max', got {mode!r}")
    if not wear_file.is_file():
        raise FileNotFoundError(f"Wear file not found: {wear_file}")

    try:
        df = pd.read_csv(wear_file, skipinitialspace=True)
    except Exception as exc:
        raise ValueError(f"Failed to parse wear CSV {wear_file}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Wear file {wear_file} contains no data rows")

    df.columns = [str(col).strip() for col in df.columns]
    col_map = _resolve_wear_columns(list(df.columns), wear_file)
    df = df.rename(columns=col_map)[["cut", "flute_1", "flute_2", "flute_3"]].copy()

    for col in ("cut", "flute_1", "flute_2", "flute_3"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            bad_rows = df.index[df[col].isna()].tolist()[:5]
            raise ValueError(
                f"Wear file {wear_file} has non-numeric or missing values in column '{col}' "
                f"at row indices {bad_rows}"
            )

    df["cut"] = df["cut"].astype(int)
    if (df[["flute_1", "flute_2", "flute_3"]] < 0).any().any():
        raise ValueError(f"Wear file {wear_file} contains negative wear values")
    if df["cut"].duplicated().any():
        raise ValueError(f"Wear file {wear_file} contains duplicate cut IDs")

    flute_vals = df[["flute_1", "flute_2", "flute_3"]]
    df["wear_mean_um"] = flute_vals.mean(axis=1)
    df["wear_max_um"] = flute_vals.max(axis=1)
    df["wear_um"] = df["wear_mean_um"] if mode == "mean" else df["wear_max_um"]
    return df.sort_values("cut").reset_index(drop=True)


def _first_row_is_header(first_line: str) -> bool:
    """Return True if the first non-empty CSV line contains non-numeric text headers."""
    parts = [cell.strip() for cell in first_line.split(",")]
    try:
        for cell in parts:
            float(cell)
        return False
    except ValueError:
        return True


def load_cut_csv(
    cut_path: Path,
    expected_channels: int = EXPECTED_CHANNELS,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Load one PHM2010 cut CSV tolerantly (with or without a header) into NumPy.

    Stores values in `float32` by default to keep memory consumption well under
    2 GB when iterating across 315 cuts. Fails with a message naming `cut_path`.
    """
    if not cut_path.is_file():
        raise FileNotFoundError(f"Cut CSV not found: {cut_path}")

    with cut_path.open("r", encoding="utf-8") as handle:
        first_line = ""
        for raw_line in handle:
            if raw_line.strip():
                first_line = raw_line.strip()
                break

    if not first_line:
        raise ValueError(f"Cut CSV is empty: {cut_path}")

    has_header = _first_row_is_header(first_line)
    skiprows = 1 if has_header else 0

    # Fast C-engine float32 path for valid numeric CSVs; falls back to string-level
    # diagnostics only when parsing fails so bad-file error messages remain precise.
    try:
        df_num = pd.read_csv(
            cut_path,
            header=None,
            skiprows=skiprows,
            skipinitialspace=True,
            dtype=dtype,
            engine="c",
        )
    except Exception:
        df_num = None

    if df_num is not None:
        if df_num.empty:
            raise ValueError(f"Cut CSV contains no signal rows: {cut_path}")
        if df_num.shape[1] != expected_channels:
            raise ValueError(
                f"Cut CSV {cut_path} has {df_num.shape[1]} columns, expected {expected_channels}"
            )
        out = df_num.to_numpy(dtype=dtype, copy=False)
        if np.isfinite(out).all():
            return out

    try:
        df = pd.read_csv(
            cut_path,
            header=None,
            skiprows=skiprows,
            skipinitialspace=True,
            dtype=str,
        )
    except Exception as exc:
        raise ValueError(f"Failed to read cut CSV {cut_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Cut CSV contains no signal rows: {cut_path}")
    if df.shape[1] != expected_channels:
        raise ValueError(
            f"Cut CSV {cut_path} has {df.shape[1]} columns, expected {expected_channels}"
        )

    # Convert column-by-column so non-numeric cells produce an explicit file + column error.
    out = np.empty((len(df), expected_channels), dtype=dtype)
    for col_idx in range(expected_channels):
        series = pd.to_numeric(df.iloc[:, col_idx].str.strip(), errors="coerce")
        if series.isna().any():
            bad_row = int(series.isna().idxmax()) + 1 + skiprows
            raise ValueError(
                f"Cut CSV {cut_path} has missing or non-numeric value at row {bad_row}, "
                f"column {col_idx + 1}"
            )
        out[:, col_idx] = series.to_numpy(dtype=dtype)

    if not np.isfinite(out).all():
        raise ValueError(f"Cut CSV {cut_path} contains NaN or Inf values")
    return out


def iter_cutter_cuts(
    raw_dir: Path,
    cutter: str,
    wear_mode: str = "mean",
    use_extra_labelled_cutters: bool = False,
) -> Iterator[tuple[int, Path, np.ndarray, dict[str, float] | None]]:
    """Stream one cut file at a time for a cutter, yielding `(cut_id, path, signal, wear)`.

    Cutters c1, c4, c6 yield wear dictionaries (`wear_um`, `wear_mean_um`,
    `wear_max_um`, `flute_1`, `flute_2`, `flute_3`). Unlabelled cutters c2, c3, c5
    yield `wear=None` unless `use_extra_labelled_cutters=True` and wear CSVs exist.
    """
    discovery = discover_cutter_files(raw_dir, cutter)
    if discovery.errors:
        raise ValueError(
            f"Cannot load cutter {cutter} from {raw_dir}: " + "; ".join(discovery.errors)
        )

    wear_lookup: dict[int, dict[str, float]] = {}
    should_load_wear = (
        discovery.wear_file is not None
        and (cutter in LABELLED_CUTTERS or use_extra_labelled_cutters)
    )
    if should_load_wear and discovery.wear_file is not None:
        wear_df = load_wear_table(discovery.wear_file, mode=wear_mode)
        for row in wear_df.itertuples(index=False):
            wear_lookup[int(row.cut)] = {
                "wear_um": float(row.wear_um),
                "wear_mean_um": float(row.wear_mean_um),
                "wear_max_um": float(row.wear_max_um),
                "flute_1": float(row.flute_1),
                "flute_2": float(row.flute_2),
                "flute_3": float(row.flute_3),
            }

    for cut_path in discovery.cut_files:
        cut_id = extract_cut_id(cut_path)
        if should_load_wear and cut_id not in wear_lookup:
            raise ValueError(
                f"Cut {cut_id} from {cut_path} has no matching row in {discovery.wear_file}"
            )
        signal = load_cut_csv(cut_path)
        yield cut_id, cut_path, signal, wear_lookup.get(cut_id)
