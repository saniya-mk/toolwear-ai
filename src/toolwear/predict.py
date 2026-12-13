"""CLI entry point for single-file tool wear prediction (`python -m toolwear.predict`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from toolwear.config import load_config
from toolwear.inference import predict_from_csv


def main(argv: list[str] | None = None) -> int:
    """Run inference on a single cut/window CSV and print a clear diagnostic report."""
    parser = argparse.ArgumentParser(
        prog="python -m toolwear.predict",
        description="Predict CNC flank wear (um), class, and replacement alert from a 7-channel CSV.",
    )
    parser.add_argument("file", type=Path, help="Path to 7-channel cut or window CSV file.")
    parser.add_argument(
        "--bundle",
        default=None,
        help="Model bundle name in models/ (default: demo_c6 held-out model; or 'production').",
    )
    parser.add_argument(
        "--cutter",
        default=None,
        help="Optional cutter tag (e.g. c2, c3, c5 -> tagged 'no ground truth'; c6 -> held-out).",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=None,
        help="Sampling rate in Hz (validated against 50000 Hz).",
    )
    parser.add_argument(
        "--true-wear",
        type=float,
        default=None,
        help="Optional measured flank wear in um for error comparison.",
    )
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = parser.parse_args(argv)

    cfg = load_config()
    try:
        res = predict_from_csv(
            args.file,
            cfg=cfg,
            bundle_name=args.bundle,
            sampling_rate_hz=args.sampling_rate,
            cutter=args.cutter,
            true_wear_um=args.true_wear,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[REJECTED] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(asdict(res), indent=2))
        return 0

    print("=" * 72)
    print(f"ToolWearAI Prediction : {res.source_name}")
    print(f"Data source / Bundle  : {res.data_source} | bundle={res.bundle_name} (is_production={res.is_production})")
    if res.is_production:
        print("  [WARNING] Production bundle was trained on all 3 labelled cutters (not an unbiased test).")
    print(f"Ground truth status   : {res.ground_truth_status}")
    print("-" * 72)
    print(f"Predicted Flank Wear  : {res.wear_um:.2f} um (decision regressor: {res.decision_regressor})")
    print(f"Wear Class & Alert    : class={res.wear_class.upper()} | status={res.alert_status.upper()} (limit={res.replacement_limit_um:.1f} um)")
    conf_tag = ", low confidence" if res.second_opinion_low_confidence else ""
    print(
        f"Second Opinion (SVC)  : {res.second_opinion_class.upper()} "
        f"(top_prob={res.second_opinion_top_prob:.3f}{conf_tag}; "
        f"probs={ {k: round(v, 3) for k, v in res.second_opinion_probabilities.items()} }) | "
        f"agrees={res.second_opinion_agrees}"
    )
    print(f"RF Tree Uncertainty   : +/- {res.rf_tree_uncertainty_um:.2f} um | Model agreement: {res.model_agreement_count}/{res.model_total_count}")
    if res.true_wear_um is not None and res.error_um is not None:
        print(f"Measured Ground Truth : {res.true_wear_um:.2f} um | Error: {res.error_um:+.2f} um")
    if res.extrapolation_warning:
        print(f"[NOTE] {res.extrapolation_warning}")
    print(
        f"Windows & Timings     : {res.n_windows} windows ({res.n_samples} samples) | "
        f"validate={res.stage_timings_ms['validate_ms']}ms, window={res.stage_timings_ms['window_ms']}ms, "
        f"features={res.stage_timings_ms['features_ms']}ms, models={res.stage_timings_ms['models_ms']}ms, "
        f"total={res.stage_timings_ms['total_ms']}ms"
    )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
