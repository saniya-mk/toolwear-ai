"""Wear target labelling and per-cutter class-distribution summaries.

Delegates all threshold and alert decisions to `toolwear.config.classify_wear_um`
so class labels and replacement alerts strictly share one source of truth (Rule R4).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from toolwear.config import classify_wear_um


def assign_wear_labels(wear_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Attach `wear_class` and `alert_status` columns to a wear DataFrame."""
    if "wear_um" not in wear_df.columns:
        raise ValueError("wear_df must contain a 'wear_um' column")

    out = wear_df.copy()
    decisions = [classify_wear_um(float(val), cfg) for val in out["wear_um"]]
    out["wear_class"] = [d.wear_class for d in decisions]
    out["alert_status"] = [d.alert_status for d in decisions]
    return out


def summarize_class_counts(
    wear_by_cutter: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Count cuts in `fresh`, `moderate`, and `worn` for each cutter and pooled."""
    rows: list[dict[str, Any]] = []
    pooled_counts = {"fresh": 0, "moderate": 0, "worn": 0}

    for cutter, df in wear_by_cutter.items():
        labelled = assign_wear_labels(df, cfg)
        counts = labelled["wear_class"].value_counts().to_dict()
        row = {
            "cutter": cutter,
            "fresh": int(counts.get("fresh", 0)),
            "moderate": int(counts.get("moderate", 0)),
            "worn": int(counts.get("worn", 0)),
            "total": int(len(labelled)),
            "min_um": round(float(labelled["wear_um"].min()), 2),
            "median_um": round(float(labelled["wear_um"].median()), 2),
            "max_um": round(float(labelled["wear_um"].max()), 2),
        }
        for cls_name in ("fresh", "moderate", "worn"):
            pooled_counts[cls_name] += row[cls_name]
        rows.append(row)

    pooled_total = sum(pooled_counts.values())
    all_wear = pd.concat([df["wear_um"] for df in wear_by_cutter.values()], ignore_index=True)
    rows.append(
        {
            "cutter": "POOLED",
            "fresh": pooled_counts["fresh"],
            "moderate": pooled_counts["moderate"],
            "worn": pooled_counts["worn"],
            "total": pooled_total,
            "min_um": round(float(all_wear.min()), 2),
            "median_um": round(float(all_wear.median()), 2),
            "max_um": round(float(all_wear.max()), 2),
        }
    )
    return pd.DataFrame(rows)
