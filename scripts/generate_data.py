"""Generate the synthetic DemandSense sales and inventory CSV files."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demandsense.config import Settings  # noqa: E402
from demandsense.data_generator import write_synthetic_data  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1), help="First sales date (YYYY-MM-DD).")
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 13), help="Last sales date (YYYY-MM-DD).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data.")
    parser.add_argument("--force", action="store_true", help="Replace existing sales.csv and inventory.csv files.")
    args = parser.parse_args()

    settings = Settings.from_env()
    result = write_synthetic_data(settings, start=args.start, end=args.end, seed=args.seed, force=args.force)
    print(json.dumps(result, indent=2))
    if not result.get("written"):
        print("No files changed. Add --force to replace the existing files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
