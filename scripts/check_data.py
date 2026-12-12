"""Validate the PHM2010 dataset folder in data/raw/ before running the pipeline.

Reuses the single cutter/file discovery logic in `src/toolwear/io_phm2010.py`
supporting both nested (`data/raw/c1/c1/c_1_001.csv` + `data/raw/c1/c1_wear.csv`)
and flat (`data/raw/c1/c_1_001.csv` + `data/raw/c1/c1_wear.csv`) layouts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from toolwear.io_phm2010 import (  # noqa: E402
    ALL_CUTTERS,
    EXPECTED_CUTS,
    LABELLED_CUTTERS,
    UNLABELLED_CUTTERS,
    CutterDiscovery,
    discover_cutter_files,
    validate_raw_dataset,
)

__all__ = [
    "ALL_CUTTERS",
    "EXPECTED_CUTS",
    "LABELLED_CUTTERS",
    "UNLABELLED_CUTTERS",
    "CutterDiscovery",
    "discover_cutter_files",
    "validate_raw_dataset",
    "main",
]


def _print_instructions(raw_dir: Path) -> None:
    """Print friendly manual download instructions when data/raw/ is incomplete."""
    print("\nHow to provide the PHM2010 dataset:")
    print("  1. Download the 2010 PHM Society Conference Data Challenge manually from:")
    print("     - https://www.phmsociety.org/competition/phm/10")
    print("     - or IEEE DataPort (DOI: 10.21227/jdxd-yy51)")
    print(f"  2. Extract c1..c6 archives into: {raw_dir.resolve()}")
    print("  3. Both layouts are supported:")
    print("     - Nested: data/raw/c1/c1/c_1_001.csv ... + data/raw/c1/c1_wear.csv")
    print("     - Flat:   data/raw/c1/c_1_001.csv ...    + data/raw/c1/c1_wear.csv")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for validating data/raw/."""
    parser = argparse.ArgumentParser(description="Validate PHM2010 dataset layout in data/raw/.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to raw PHM2010 directory (default: data/raw).",
    )
    args = parser.parse_args(argv)

    raw_dir: Path = args.raw_dir
    if not raw_dir.is_dir():
        print(f"[ERROR] Raw data directory does not exist: {raw_dir}")
        _print_instructions(raw_dir)
        return 1

    results = validate_raw_dataset(raw_dir)
    print(f"PHM2010 dataset check in: {raw_dir.resolve()}")
    print("-" * 72)

    all_ok = True
    for item in results:
        role = "labelled" if item.cutter in LABELLED_CUTTERS else "unlabelled demo"
        wear_desc = (
            f"{item.wear_file.name} ({item.wear_rows} rows, header={list(item.wear_header or ())})"
            if item.wear_file is not None
            else "none (expected for unlabelled)" if item.cutter in UNLABELLED_CUTTERS else "MISSING"
        )
        range_desc = (
            f"{item.cut_files[0].name} .. {item.cut_files[-1].name}"
            if item.cut_files
            else "none"
        )
        status = "OK" if not item.errors else "ERROR"
        if item.errors:
            all_ok = False
        print(
            f"[{status:5s}] {item.cutter} ({role:15s}) | layout={item.layout:6s} | "
            f"cuts={len(item.cut_files):3d} ({range_desc}) | cols={item.sample_cols} | wear={wear_desc}"
        )
        for err in item.errors:
            print(f"         -> {err}")

    print("-" * 72)
    if all_ok:
        print("Summary: All 6 cutters (c1, c4, c6 labelled; c2, c3, c5 unlabelled) verified.")
        return 0

    print("Summary: Dataset validation found missing or invalid files.")
    _print_instructions(raw_dir)
    return 1


if __name__ == "__main__":
    sys.exit(main())
