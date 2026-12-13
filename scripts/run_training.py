"""Run Phase 3 LOCO training, variant comparison, ablation, and importance analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from toolwear.config import REPO_ROOT, load_config  # noqa: E402
from toolwear.train import run_phase3_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Phase 3 training and evaluation."""
    parser = argparse.ArgumentParser(description="Run Phase 3 LOCO training and evaluation.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "config.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Force clearly tagged synthetic fallback.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="joblib parallel workers for GridSearchCV.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    res = run_phase3_pipeline(cfg, force_synthetic=args.synthetic, n_jobs=args.n_jobs)
    dec = res["decision_info"]

    print("\n" + "=" * 78)
    print(f"PHASE 3 COMPLETE | source={dec['data_source']} | runtime={dec['runtime_seconds']}s")
    print(f"Winning variant : {dec['winning_variant']}")
    print(f"Best regressor  : {dec['best_regressor']} (cut MAE={dec['best_reg_cut_mae_um']:.2f} um, R2={dec['best_reg_cut_r2']:+.3f})")
    print(f"Best classifier : {dec['best_classifier']} (cut Macro F1={dec['best_cls_cut_macro_f1']:.3f}, Acc={dec['best_cls_cut_accuracy']:.3f})")
    print("\nRegression Summary (Cut-Level LOCO):")
    print(res["reg_summary"][["variant", "model", "cut_mae_mean", "cut_mae_std", "cut_rmse_mean", "cut_r2_mean", "win_mae_mean"]].to_string(index=False))
    print("\nClassification Summary (Cut-Level LOCO):")
    print(res["cls_summary"][["variant", "model", "cut_macro_f1_mean", "cut_accuracy_mean", "cut_adjacent_errors_sum", "cut_two_class_jumps_sum", "win_macro_f1_mean"]].to_string(index=False))
    print("\nSensor Ablation:")
    print(res["ablation_summary"][["sensor_group", "n_features", "cut_mae_mean", "cut_macro_f1_mean", "cut_accuracy_mean"]].to_string(index=False))
    print("\nTop 15 Features (RF Impurity):")
    print(res["feature_importance"][["feature", "plain_name", "rf_impurity_importance", "perm_importance_heldout_mae_increase"]].head(15).to_string(index=False))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
