"""Configuration loader and single source of truth for wear thresholds & alerts.

Rule R4 requires that wear class boundaries (`fresh`, `moderate`, `worn`), the
replacement limit, and the UI/inference alert status (`healthy`, `monitor`,
`replace`) live in one config file and one decision function so they can never
contradict each other.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"

CLASS_TO_STATUS = {
    "fresh": "healthy",
    "moderate": "monitor",
    "worn": "replace",
}


@dataclass(frozen=True)
class WearDecision:
    """Consistent wear class and replacement alert derived from one wear value."""

    wear_um: float
    wear_class: str
    alert_status: str
    replacement_limit_um: float
    exceeds_replacement_limit: bool


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load config.yaml into a plain dictionary."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML root in configuration file: {path}")
    return cfg


def resolve_path(path_value: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve a path from config relative to the repository root."""
    candidate = Path(path_value)
    return candidate if candidate.is_absolute() else (repo_root / candidate)


def get_config_hash(cfg: dict[str, Any]) -> str:
    """Compute a short deterministic SHA-256 prefix for full config tracking."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def get_feature_config_hash(cfg: dict[str, Any]) -> str:
    """Compute a deterministic hash covering only data, segmentation, feature, and label settings."""
    relevant = {
        "data": cfg.get("data", {}),
        "segmentation": cfg.get("segmentation", {}),
        "features": cfg.get("features", {}),
        "labels": cfg.get("labels", {}),
    }
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def validate_config_consistency(cfg: dict[str, Any]) -> tuple[float, float]:
    """Verify wear thresholds and replacement limit follow Rule R4.

    Returns `(fresh_max, moderate_max)` in micrometres as floats.
    """
    labels_cfg = cfg.get("labels", {})
    classes = list(labels_cfg.get("classes", []))
    expected_classes = ["fresh", "moderate", "worn"]
    if classes != expected_classes:
        raise ValueError(f"labels.classes must be {expected_classes}, got {classes}")

    thresholds = labels_cfg.get("thresholds_um", {})
    fresh_max = thresholds.get("fresh_max")
    moderate_max = thresholds.get("moderate_max")
    replacement_limit = labels_cfg.get("replacement_limit_um")

    if fresh_max is None or moderate_max is None or replacement_limit is None:
        raise ValueError(
            "Wear thresholds and replacement_limit_um are not set yet in config.yaml. "
            "Run `python scripts/inspect_wear.py` first."
        )

    fresh_val = float(fresh_max)
    moderate_val = float(moderate_max)
    limit_val = float(replacement_limit)

    if not (0.0 < fresh_val < moderate_val):
        raise ValueError(
            f"Thresholds must satisfy 0 < fresh_max ({fresh_val}) < moderate_max ({moderate_val})"
        )
    if limit_val != moderate_val:
        raise ValueError(
            f"Rule R4 violation: replacement_limit_um ({limit_val}) must equal "
            f"moderate_max ({moderate_val}) where the 'worn' class begins."
        )
    return fresh_val, moderate_val


def classify_wear_um(wear_um: float, cfg: dict[str, Any]) -> WearDecision:
    """Map a predicted or measured wear value (um) to its class and alert status.

    This is the single source of truth used by labels, training, inference, and UI.
    """
    fresh_max, moderate_max = validate_config_consistency(cfg)
    value = float(wear_um)
    if value <= fresh_max:
        wear_class = "fresh"
    elif value <= moderate_max:
        wear_class = "moderate"
    else:
        wear_class = "worn"

    return WearDecision(
        wear_um=value,
        wear_class=wear_class,
        alert_status=CLASS_TO_STATUS[wear_class],
        replacement_limit_um=moderate_max,
        exceeds_replacement_limit=value > moderate_max,
    )
