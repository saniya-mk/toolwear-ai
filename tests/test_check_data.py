"""Tests for scripts/check_data.py covering both nested and flat PHM2010 layouts."""

from __future__ import annotations

from pathlib import Path

from scripts.check_data import ALL_CUTTERS, EXPECTED_CUTS, LABELLED_CUTTERS, discover_cutter_files, main


def _create_mock_dataset(raw_dir: Path, nested: bool) -> None:
    """Create a complete lightweight PHM2010 directory tree in tmp_path."""
    for cutter in ALL_CUTTERS:
        cutter_num = cutter.lstrip("c")
        cutter_root = raw_dir / cutter
        cut_dir = (cutter_root / cutter) if nested else cutter_root
        cut_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(1, EXPECTED_CUTS + 1):
            cut_file = cut_dir / f"c_{cutter_num}_{idx:03d}.csv"
            cut_file.write_text("0.1,0.2,0.3,0.01,0.02,0.03,-0.004\n", encoding="utf-8")

        if cutter in LABELLED_CUTTERS:
            wear_lines = ["cut,flute_1,flute_2,flute_3"]
            wear_lines.extend(f"{idx},30.0,32.0,31.0" for idx in range(1, EXPECTED_CUTS + 1))
            (cutter_root / f"{cutter}_wear.csv").write_text("\n".join(wear_lines) + "\n", encoding="utf-8")


def test_discover_nested_layout(tmp_path: Path) -> None:
    """Verify nested layout (c1/c1/c_1_001.csv + c1/c1_wear.csv) passes validation."""
    _create_mock_dataset(tmp_path, nested=True)
    c1 = discover_cutter_files(tmp_path, "c1")
    assert c1.layout == "nested"
    assert len(c1.cut_files) == EXPECTED_CUTS
    assert c1.wear_file == tmp_path / "c1" / "c1_wear.csv"
    assert c1.wear_rows == EXPECTED_CUTS
    assert c1.sample_cols == 7
    assert c1.errors == ()
    assert main(["--raw-dir", str(tmp_path)]) == 0


def test_discover_flat_layout(tmp_path: Path) -> None:
    """Verify flat Section 3 layout (c1/c_1_001.csv + c1/c1_wear.csv) passes validation."""
    _create_mock_dataset(tmp_path, nested=False)
    c4 = discover_cutter_files(tmp_path, "c4")
    assert c4.layout == "flat"
    assert len(c4.cut_files) == EXPECTED_CUTS
    assert c4.wear_file == tmp_path / "c4" / "c4_wear.csv"
    assert c4.errors == ()
    assert main(["--raw-dir", str(tmp_path)]) == 0


def test_missing_raw_dir_returns_nonzero(tmp_path: Path) -> None:
    """Verify check_data returns exit code 1 when data/raw does not exist."""
    missing = tmp_path / "does_not_exist"
    assert main(["--raw-dir", str(missing)]) == 1
