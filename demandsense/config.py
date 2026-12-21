"""Application settings and shared constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_HORIZONS = (14, 30)
DEFAULT_HORIZON = 14
FORECAST_HORIZONS = (14, 30)

MIN_HISTORY_DAYS = 120
HOLDOUT_DAYS = 60
EVAL_HORIZON = 30
ROLLING_WINDOW_DAYS = 30
DEFAULT_ORDER_CYCLE_DAYS = 14
DEFAULT_HORIZON_FOR_ALERTS = 14

UPLOAD_MAX_BYTES = 10 * 1024 * 1024
HISTORY_DISPLAY_DAYS = 90

EPOCH = "2020-01-01"
LAGS = (1, 7, 14, 28)
RANDOM_SEED = 42

# Default settings for a SKU that has no saved inventory record yet.
DEFAULT_CURRENT_STOCK = 0
DEFAULT_LEAD_TIME_DAYS = 7
DEFAULT_SAFETY_STOCK_DAYS = 3


@dataclass(frozen=True)
class Settings:
    """File locations and connection settings for one DemandSense deployment."""

    data_dir: Path
    artifacts_dir: Path
    api_base_url: str = "http://127.0.0.1:8000"

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = os.getenv("DEMANDSENSE_DATA_DIR", str(PROJECT_ROOT / "data"))
        artifacts_dir = os.getenv("DEMANDSENSE_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))
        api_base_url = os.getenv("DEMANDSENSE_API_URL", "http://127.0.0.1:8000")
        return cls(
            data_dir=Path(data_dir).expanduser().resolve(),
            artifacts_dir=Path(artifacts_dir).expanduser().resolve(),
            api_base_url=api_base_url.rstrip("/"),
        )

    @property
    def raw_sales_path(self) -> Path:
        return self.data_dir / "raw" / "sales.csv"

    @property
    def inventory_path(self) -> Path:
        return self.data_dir / "inventory.csv"

    @property
    def inventory_seed_path(self) -> Path:
        return self.data_dir / "inventory.seed.csv"

    @property
    def bundle_path(self) -> Path:
        return self.artifacts_dir / "model_bundle.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    @property
    def clean_sales_path(self) -> Path:
        return self.artifacts_dir / "clean_sales.csv"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_sales_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
