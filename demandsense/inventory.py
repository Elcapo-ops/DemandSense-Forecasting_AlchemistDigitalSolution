"""Reorder-point calculations, stockout statuses and inventory persistence."""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import (
    DEFAULT_CURRENT_STOCK,
    DEFAULT_LEAD_TIME_DAYS,
    DEFAULT_ORDER_CYCLE_DAYS,
    DEFAULT_SAFETY_STOCK_DAYS,
)

STATUS_CRITICAL = "Critical Stockout Risk"
STATUS_LOW = "Low Stock (Order Soon)"
STATUS_HEALTHY = "Healthy Stock"
STATUS_CODES = {
    STATUS_CRITICAL: "critical",
    STATUS_LOW: "low",
    STATUS_HEALTHY: "healthy",
}
STATUS_RANK = {"critical": 0, "low": 1, "healthy": 2}
INVENTORY_COLUMNS = [
    "sku",
    "current_stock",
    "lead_time_days",
    "safety_stock_days",
    "updated_at",
]


class InventoryDataError(ValueError):
    """Raised when a saved inventory file has an invalid shape."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_inventory_record(sku: str) -> dict[str, Any]:
    return {
        "sku": sku,
        "current_stock": DEFAULT_CURRENT_STOCK,
        "lead_time_days": DEFAULT_LEAD_TIME_DAYS,
        "safety_stock_days": DEFAULT_SAFETY_STOCK_DAYS,
        "updated_at": _utc_now(),
    }


def load_inventory(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load saved inventory settings keyed by SKU. A missing file returns an empty map."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    try:
        frame = pd.read_csv(file_path)
    except Exception as exc:  # pragma: no cover - defensive path for a corrupt local file
        raise InventoryDataError(f"Could not read inventory file {file_path}: {exc}") from exc
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    missing = [col for col in INVENTORY_COLUMNS if col not in frame.columns]
    if missing:
        raise InventoryDataError(
            f"Inventory file {file_path} is missing column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(INVENTORY_COLUMNS)}."
        )
    records: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        sku = str(row["sku"]).strip().upper()
        if not sku:
            continue
        try:
            record = {
                "sku": sku,
                "current_stock": int(float(row["current_stock"])),
                "lead_time_days": int(float(row["lead_time_days"])),
                "safety_stock_days": int(float(row["safety_stock_days"])),
                "updated_at": str(row["updated_at"]) if not pd.isna(row["updated_at"]) else _utc_now(),
            }
        except (TypeError, ValueError) as exc:
            raise InventoryDataError(
                f"Inventory file {file_path} has a non-numeric stock or lead-time value for SKU {sku}."
            ) from exc
        if record["current_stock"] < 0 or record["lead_time_days"] < 0 or record["safety_stock_days"] < 0:
            raise InventoryDataError(
                f"Inventory file {file_path} has a negative stock or lead-time value for SKU {sku}."
            )
        records[sku] = record
    return records


def save_inventory(path: str | Path, records: dict[str, dict[str, Any]]) -> None:
    """Write inventory settings atomically so a crash cannot leave a half-written file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [{key: record.get(key) for key in INVENTORY_COLUMNS} for record in records.values()],
        columns=INVENTORY_COLUMNS,
    ).sort_values("sku")
    temp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    frame.to_csv(temp_path, index=False)
    os.replace(temp_path, file_path)


def demand_over_next_days(
    daily_forecast: Iterable[float],
    days: int,
    tail_average: float | None = None,
) -> float:
    """Sum forecast demand for the next `days`, extending past the horizon at a steady rate."""
    daily = [max(0.0, float(value)) for value in daily_forecast]
    if days <= 0 or not daily:
        return 0.0
    horizon = len(daily)
    if days <= horizon:
        return float(sum(daily[:days]))
    avg = float(tail_average) if tail_average is not None else float(sum(daily[-14:]) / len(daily[-14:]))
    return float(sum(daily) + (days - horizon) * max(0.0, avg))


def _days_until_stockout(daily: list[float], current_stock: float, horizon: int) -> float:
    """Estimate when stock reaches zero by walking through the daily forecast."""
    if current_stock <= 0:
        return 0.0
    cumulative = 0.0
    for index, demand in enumerate(daily, start=1):
        if demand <= 0:
            continue
        if cumulative + demand >= current_stock:
            fraction = max(0.0, current_stock - cumulative) / demand
            return round((index - 1) + fraction, 1)
        cumulative += demand

    tail = daily[-14:]
    tail_average = sum(tail) / len(tail) if tail else 0.0
    if tail_average <= 0:
        return 999.0
    return round(horizon + max(0.0, current_stock - cumulative) / tail_average, 1)


def build_inventory_decision(
    forecast_rows: list[dict[str, Any]],
    current_stock: int,
    lead_time_days: int,
    safety_stock_days: int,
    order_cycle_days: int = DEFAULT_ORDER_CYCLE_DAYS,
) -> dict[str, Any]:
    """Convert one SKU forecast into a reorder point, order quantity and stockout status.

    Policy:
      - Reorder point = ceil(forecast demand during lead time + safety stock units)
      - Safety stock units = safety_stock_days x average daily forecast during lead time
      - Order-up-to level = lead-time demand + order-cycle demand + safety stock units
      - Recommended order quantity = order-up-to level - on-hand stock (only when at/below ROP)
      - Critical: stock runs out within lead time, or stock is at/below the safety buffer
      - Low: on-hand stock is at/below the reorder point
      - Healthy: on-hand stock is above the reorder point
    """
    for name, value in (
        ("current_stock", current_stock),
        ("lead_time_days", lead_time_days),
        ("safety_stock_days", safety_stock_days),
        ("order_cycle_days", order_cycle_days),
    ):
        if int(value) < 0:
            raise ValueError(f"{name} cannot be negative.")

    daily = [max(0.0, float(row["predicted_units"])) for row in forecast_rows]
    if not daily:
        raise ValueError("At least one forecast row is required.")
    horizon = len(daily)
    tail = daily[-14:]
    tail_average = sum(tail) / len(tail)
    stock = int(current_stock)

    lead_demand = demand_over_next_days(daily, int(lead_time_days), tail_average)
    average_for_lead = (lead_demand / lead_time_days) if lead_time_days > 0 else tail_average
    safety_units = float(max(0, safety_stock_days) * average_for_lead)
    reorder_point = int(math.ceil(lead_demand + safety_units - 1e-9))
    order_up_to = int(
        math.ceil(
            demand_over_next_days(daily, int(lead_time_days) + int(order_cycle_days), tail_average)
            + safety_units
            - 1e-9
        )
    )

    days_until = _days_until_stockout(daily, float(stock), horizon)
    if stock <= 0 or stock <= safety_units or days_until <= lead_time_days:
        status_code = "critical"
    elif stock <= reorder_point:
        status_code = "low"
    else:
        status_code = "healthy"

    if status_code == "healthy":
        order_quantity = 0
    else:
        order_quantity = max(0, int(math.ceil(order_up_to - stock - 1e-9)))

    first_forecast_date = pd.Timestamp(forecast_rows[0]["date"])
    stockout_date = (first_forecast_date + pd.Timedelta(days=int(math.floor(days_until)))).strftime(
        "%Y-%m-%d"
    )
    status = {value: key for key, value in STATUS_CODES.items()}[status_code]

    return {
        "current_stock": stock,
        "lead_time_days": int(lead_time_days),
        "safety_stock_days": int(safety_stock_days),
        "order_cycle_days": int(order_cycle_days),
        "lead_time_demand": round(lead_demand, 2),
        "safety_stock_units": round(safety_units, 2),
        "reorder_point": reorder_point,
        "order_up_to": order_up_to,
        "recommended_order_quantity": int(order_quantity),
        "days_until_stockout": float(days_until),
        "stockout_within_lead_time": bool(days_until <= lead_time_days),
        "estimated_stockout_date": stockout_date,
        "status": status,
        "status_code": status_code,
    }


def sort_alerts(alerts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort the most urgent products first: critical, then low, then healthy."""
    return sorted(
        alerts,
        key=lambda item: (
            STATUS_RANK.get(item["status_code"], 9),
            float(item["days_until_stockout"]),
            item["sku"],
        ),
    )
