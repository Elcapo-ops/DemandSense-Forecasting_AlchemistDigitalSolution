"""Train and compare the baseline, XGBoost and LightGBM forecast models, then save artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demandsense.config import Settings  # noqa: E402
from demandsense.forecasting import train_from_csv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Raw sales CSV to train from (default: data/raw/sales.csv).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for XGBoost and LightGBM.")
    args = parser.parse_args()

    settings = Settings.from_env()
    csv_path = args.csv or settings.raw_sales_path
    if not csv_path.is_file():
        print(f"ERROR: sales file not found: {csv_path}", file=sys.stderr)
        print("Run `python scripts/generate_data.py` first, or pass --csv with your own file.", file=sys.stderr)
        return 1

    print(f"Training on {csv_path} ...")
    try:
        bundle, metrics = train_from_csv(csv_path, settings, seed=args.seed)
    except Exception as exc:
        print(f"ERROR: training failed: {exc}", file=sys.stderr)
        return 1

    split = metrics["split"]
    data = metrics["data"]
    print("")
    print(f"Data: {data['sku_count']} SKUs, {data['start_date']} to {data['end_date']}, {data['clean_rows']} cleaned daily rows")
    print(f"Chronological holdout: {split['test_start']} to {split['test_end']} ({split['evaluation_rows']} forecast points, 30-day windows)")
    print("")
    print(f"{'Model':<42}{'MAE':>9}{'RMSE':>9}{'MAPE %':>10}{'80% cov':>10}")
    print("-" * 80)
    for key, values in metrics["models"].items():
        coverage = values.get("coverage_80")
        coverage_text = f"{coverage * 100:.1f}%" if coverage is not None else "n/a"
        print(f"{values['label']:<42}{values['mae']:>9.3f}{values['rmse']:>9.3f}{values['mape']:>10.3f}{coverage_text:>10}")
    print("")
    print(f"Best model (lowest 30-day RMSE): {metrics['best_model_label']}")
    print(f"Saved model bundle: {settings.bundle_path}")
    print(f"Saved metrics:      {settings.metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
