"""
SentinelGuard — Model Training & Leakage-Free Benchmarking CLI.

Baseline comparative architecture reference:
    Adapted from Axel Zaragoza (2025):
    https://www.kaggle.com/code/axelzar/credit-card-fraud-detection-rf-xgb-nn

Leakage-free Scikit-learn Pipeline refactoring, evaluation export, and serving artifacts:
    Maintained by SHIVANSHI-27 for SentinelGuard.
"""

import argparse
from pathlib import Path
import sys
import pandas as pd

from pipeline.trainer import run_training_pipeline


def main() -> None:
    """Parse CLI arguments, execute training pipeline, and print real test-split evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate SentinelGuard fraud detection models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional explicit path to creditcard.csv (auto-detects data/creditcard.csv or kagglehub cache).",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("SentinelGuard — Leakage-Free ML Training & Evaluation Pipeline")
    print("=" * 68)

    try:
        report = run_training_pipeline(dataset_path=args.data)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    ds = report["dataset_summary"]
    sa = report["scaler_audit"]
    print(f"Dataset source      : {report['dataset_source']}")
    print(f"Raw rows            : {ds['raw_rows']:,} ({ds['raw_fraud_rows']:,} fraud)")
    print(f"Duplicates removed  : {ds['duplicates_removed']:,}")
    print(f"Clean rows          : {ds['clean_rows']:,} ({ds['clean_fraud_rows']:,} fraud, {ds['clean_fraud_rate_pct']:.3f}%)")
    print(f"Train / Test split  : {ds['train_rows']:,} / {ds['test_rows']:,} (stratified, seed={ds['random_state']})")
    print(f"Train Amount scaler : mean={sa['train_only_amount_mean']:.4f}, std={sa['train_only_amount_std']:.4f}")
    print(f"TensorFlow DNN      : {report['tensorflow_status']}\n")

    summary_rows = [
        {
            "Model": m["model"],
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-Score": round(m["f1_score"], 4),
            "ROC-AUC": round(m["roc_auc"], 4),
            "PR-AUC": round(m["pr_auc"], 4),
            "Time (s)": m["train_seconds"],
        }
        for m in report["models"]
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(
        f"\nSelected Production Pipeline: {report['selected_model']} "
        f"(F1={report['selected_metrics']['f1_score']:.4f}, "
        f"Precision={report['selected_metrics']['precision']:.4f}, "
        f"Recall={report['selected_metrics']['recall']:.4f})"
    )
    print(f"Saved artifacts: {report['artifacts']}")


if __name__ == "__main__":
    main()
