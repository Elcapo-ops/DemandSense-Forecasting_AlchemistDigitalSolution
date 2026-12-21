"""Reproducible synthetic retail sales generator for 15 SKUs.

The data has trend, weekly and yearly seasonality, promotions, US retail holidays,
zero-sales days, occasional bulk-order spikes and a few missing dates. The missing
dates and spikes exist so the cleaning pipeline has something real to handle.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .config import RANDOM_SEED, Settings
from .inventory import INVENTORY_COLUMNS
from .preprocessing import holiday_flags

# base = average daily units before seasonality and trend.
# weekend_lift > 0 boosts Fri/Sat and lowers weekdays; < 0 does the opposite.
# season_peak_doy: 200 = mid-July (summer), 15 = mid-January (winter), 350 = mid-December.
PRODUCTS: list[dict[str, Any]] = [
    {
        "sku": "BEV-001", "product_name": "Sparkling Water 500ml", "category": "Beverages",
        "base_demand": 42, "trend_per_day": 0.00020, "season_peak_doy": 200, "season_amplitude": 0.22,
        "weekend_lift": 0.10, "promo_freq": 0.06, "promo_lift": 0.35, "holiday_lift": 0.12,
        "noise": 0.10, "zero_prob": 0.0, "lead_time_days": 5, "safety_stock_days": 3, "cover_days": 2.0,
    },
    {
        "sku": "BEV-002", "product_name": "Cold Brew Coffee 250ml", "category": "Beverages",
        "base_demand": 29, "trend_per_day": 0.00045, "season_peak_doy": 190, "season_amplitude": 0.26,
        "weekend_lift": -0.18, "promo_freq": 0.05, "promo_lift": 0.30, "holiday_lift": 0.05,
        "noise": 0.12, "zero_prob": 0.0, "lead_time_days": 7, "safety_stock_days": 4, "cover_days": 9.0,
    },
    {
        "sku": "BEV-003", "product_name": "Energy Drink 330ml", "category": "Beverages",
        "base_demand": 36, "trend_per_day": 0.00015, "season_peak_doy": 180, "season_amplitude": 0.12,
        "weekend_lift": -0.12, "promo_freq": 0.07, "promo_lift": 0.40, "holiday_lift": 0.08,
        "noise": 0.11, "zero_prob": 0.0, "lead_time_days": 6, "safety_stock_days": 3, "cover_days": 28.0,
    },
    {
        "sku": "BEV-004", "product_name": "Herbal Tea Box", "category": "Beverages",
        "base_demand": 19, "trend_per_day": 0.00010, "season_peak_doy": 15, "season_amplitude": 0.30,
        "weekend_lift": 0.06, "promo_freq": 0.05, "promo_lift": 0.25, "holiday_lift": 0.18,
        "noise": 0.13, "zero_prob": 0.01, "lead_time_days": 10, "safety_stock_days": 5, "cover_days": 15.0,
    },
    {
        "sku": "SNK-001", "product_name": "Sea Salt Chips 150g", "category": "Snacks",
        "base_demand": 35, "trend_per_day": 0.00008, "season_peak_doy": 210, "season_amplitude": 0.10,
        "weekend_lift": 0.16, "promo_freq": 0.06, "promo_lift": 0.38, "holiday_lift": 0.20,
        "noise": 0.11, "zero_prob": 0.0, "lead_time_days": 4, "safety_stock_days": 3, "cover_days": 24.0,
    },
    {
        "sku": "SNK-002", "product_name": "Dark Chocolate Bar", "category": "Snacks",
        "base_demand": 25, "trend_per_day": 0.00018, "season_peak_doy": 350, "season_amplitude": 0.20,
        "weekend_lift": 0.12, "promo_freq": 0.05, "promo_lift": 0.30, "holiday_lift": 0.30,
        "noise": 0.12, "zero_prob": 0.0, "lead_time_days": 7, "safety_stock_days": 4, "cover_days": 2.6,
    },
    {
        "sku": "SNK-003", "product_name": "Trail Mix 200g", "category": "Snacks",
        "base_demand": 16, "trend_per_day": 0.00020, "season_peak_doy": 200, "season_amplitude": 0.14,
        "weekend_lift": 0.14, "promo_freq": 0.04, "promo_lift": 0.28, "holiday_lift": 0.15,
        "noise": 0.15, "zero_prob": 0.02, "lead_time_days": 8, "safety_stock_days": 4, "cover_days": 35.0,
    },
    {
        "sku": "PNT-001", "product_name": "Whole Wheat Pasta 500g", "category": "Pantry",
        "base_demand": 23, "trend_per_day": 0.00005, "season_peak_doy": 15, "season_amplitude": 0.08,
        "weekend_lift": 0.07, "promo_freq": 0.05, "promo_lift": 0.25, "holiday_lift": 0.14,
        "noise": 0.11, "zero_prob": 0.0, "lead_time_days": 5, "safety_stock_days": 2, "cover_days": 6.2,
    },
    {
        "sku": "PNT-002", "product_name": "Instant Noodle Cup", "category": "Pantry",
        "base_demand": 41, "trend_per_day": 0.00010, "season_peak_doy": 20, "season_amplitude": 0.10,
        "weekend_lift": 0.08, "promo_freq": 0.05, "promo_lift": 0.30, "holiday_lift": 0.10,
        "noise": 0.10, "zero_prob": 0.0, "lead_time_days": 6, "safety_stock_days": 3, "cover_days": 26.0,
    },
    {
        "sku": "HHD-001", "product_name": "Dish Soap 750ml", "category": "Household",
        "base_demand": 20, "trend_per_day": 0.00006, "season_peak_doy": None, "season_amplitude": 0.0,
        "weekend_lift": 0.08, "promo_freq": 0.05, "promo_lift": 0.22, "holiday_lift": 0.08,
        "noise": 0.11, "zero_prob": 0.0, "lead_time_days": 9, "safety_stock_days": 4, "cover_days": 4.0,
    },
    {
        "sku": "HHD-002", "product_name": "Paper Towels 2-pack", "category": "Household",
        "base_demand": 15, "trend_per_day": 0.00005, "season_peak_doy": None, "season_amplitude": 0.0,
        "weekend_lift": 0.10, "promo_freq": 0.05, "promo_lift": 0.25, "holiday_lift": 0.10,
        "noise": 0.15, "zero_prob": 0.05, "lead_time_days": 7, "safety_stock_days": 5, "cover_days": 32.0,
    },
    {
        "sku": "HHD-003", "product_name": "AA Batteries 4-pack", "category": "Household",
        "base_demand": 12, "trend_per_day": 0.00008, "season_peak_doy": 350, "season_amplitude": 0.12,
        "weekend_lift": 0.10, "promo_freq": 0.04, "promo_lift": 0.20, "holiday_lift": 0.35,
        "noise": 0.17, "zero_prob": 0.07, "lead_time_days": 10, "safety_stock_days": 4, "cover_days": 11.0,
    },
    {
        "sku": "PCP-001", "product_name": "Daily Shampoo 400ml", "category": "Personal Care",
        "base_demand": 14, "trend_per_day": 0.00010, "season_peak_doy": None, "season_amplitude": 0.0,
        "weekend_lift": 0.09, "promo_freq": 0.04, "promo_lift": 0.25, "holiday_lift": 0.10,
        "noise": 0.16, "zero_prob": 0.06, "lead_time_days": 8, "safety_stock_days": 4, "cover_days": 40.0,
    },
    {
        "sku": "PCP-002", "product_name": "Toothpaste 100ml", "category": "Personal Care",
        "base_demand": 22, "trend_per_day": 0.00007, "season_peak_doy": None, "season_amplitude": 0.0,
        "weekend_lift": 0.08, "promo_freq": 0.05, "promo_lift": 0.22, "holiday_lift": 0.10,
        "noise": 0.12, "zero_prob": 0.0, "lead_time_days": 5, "safety_stock_days": 3, "cover_days": 25.0,
    },
    {
        "sku": "WEL-001", "product_name": "Vitamin C Tablets", "category": "Wellness",
        "base_demand": 18, "trend_per_day": 0.00030, "season_peak_doy": 25, "season_amplitude": 0.32,
        "weekend_lift": 0.07, "promo_freq": 0.05, "promo_lift": 0.25, "holiday_lift": 0.12,
        "noise": 0.13, "zero_prob": 0.01, "lead_time_days": 7, "safety_stock_days": 5, "cover_days": 10.0,
    },
]


def _daily_sales_for_product(
    product: dict[str, Any],
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return units sold and the promotion flag for each day."""
    n = len(dates)
    t = np.arange(n, dtype=float)
    doy = dates.day_of_year.to_numpy(dtype=float)
    dow = dates.day_of_week.to_numpy()
    holiday = holiday_flags(dates).astype(float)

    level = product["base_demand"] * (1.0 + product["trend_per_day"] * t)

    weekend_lift = product["weekend_lift"]
    dow_factor = np.ones(n, dtype=float)
    dow_factor[np.isin(dow, (4, 5))] += weekend_lift
    dow_factor[dow == 6] += weekend_lift * 0.55
    dow_factor[dow <= 3] -= weekend_lift * 0.35

    if product["season_peak_doy"] is None or product["season_amplitude"] == 0:
        season_factor = np.ones(n, dtype=float)
    else:
        season_factor = 1.0 + product["season_amplitude"] * np.cos(
            2.0 * np.pi * (doy - product["season_peak_doy"]) / 365.25
        )

    promotion = (rng.random(n) < product["promo_freq"]).astype(float)
    # Avoid a promotion on most holidays so the holiday lift stays identifiable.
    promotion = promotion * (1.0 - holiday)
    promo_factor = 1.0 + product["promo_lift"] * promotion

    holiday_factor = 1.0 + product["holiday_lift"] * holiday

    noise = np.clip(rng.normal(1.0, product["noise"], n), 0.40, 1.90)
    spikes = np.where(rng.random(n) < 0.004, rng.uniform(1.75, 2.40, n), 1.0)

    expected = level * dow_factor * season_factor * promo_factor * holiday_factor * noise * spikes
    units = np.maximum(0, np.rint(expected))

    zero_mask = rng.random(n) < product["zero_prob"]
    zero_mask &= (promotion == 0) & (holiday == 0)
    units[zero_mask] = 0
    return units.astype(int), promotion.astype(int)


def generate_sales(
    start: date | str = date(2025, 1, 1),
    end: date | str = date(2026, 12, 13),
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw daily sales and matching inventory settings for all synthetic SKUs."""
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts <= start_ts:
        raise ValueError("The end date must be after the start date.")
    dates = pd.date_range(start_ts, end_ts, freq="D")
    rng = np.random.default_rng(seed)

    frames: list[pd.DataFrame] = []
    inventory_rows: list[dict[str, Any]] = []
    inventory_timestamp = end_ts.strftime("%Y-%m-%d")

    for product in PRODUCTS:
        units, promotion = _daily_sales_for_product(product, dates, rng)
        frame = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "sku": product["sku"],
                "product_name": product["product_name"],
                "category": product["category"],
                "units_sold": units,
                "promotion": promotion,
            }
        )
        # Drop about 1.2% of rows to simulate missing daily records. Keep the first and last week.
        drop = rng.random(len(frame)) < 0.012
        drop[:7] = False
        drop[-7:] = False
        frames.append(frame.loc[~drop].reset_index(drop=True))

        expected_recent = product["base_demand"] * (1.0 + product["trend_per_day"] * len(dates))
        stock = int(round(expected_recent * product["cover_days"] / 5.0) * 5)
        inventory_rows.append(
            {
                "sku": product["sku"],
                "current_stock": max(0, stock),
                "lead_time_days": product["lead_time_days"],
                "safety_stock_days": product["safety_stock_days"],
                "updated_at": inventory_timestamp,
            }
        )

    sales = pd.concat(frames, ignore_index=True)
    inventory = pd.DataFrame(inventory_rows, columns=INVENTORY_COLUMNS)
    return sales, inventory


def write_synthetic_data(
    settings: Settings,
    start: date | str = date(2025, 1, 1),
    end: date | str = date(2026, 12, 13),
    seed: int = RANDOM_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """Write raw sales and inventory CSV files. Existing files are kept unless force=True."""
    settings.ensure_directories()
    sales_path = settings.raw_sales_path
    inventory_path = settings.inventory_path
    if sales_path.exists() and inventory_path.exists() and not force:
        return {
            "written": False,
            "message": f"Files already exist: {sales_path} and {inventory_path}. Use --force to replace them.",
        }

    sales, inventory = generate_sales(start=start, end=end, seed=seed)
    sales.to_csv(sales_path, index=False)
    inventory.to_csv(inventory_path, index=False)
    return {
        "written": True,
        "message": "Synthetic sales and inventory files written.",
        "sales_path": str(sales_path),
        "inventory_path": str(inventory_path),
        "rows": int(len(sales)),
        "skus": int(sales["sku"].nunique()),
        "start_date": str(start),
        "end_date": str(end),
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
