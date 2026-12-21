"""Tests for reorder-point, order-quantity and stockout-status logic."""

from __future__ import annotations

import pandas as pd
import pytest

from demandsense.inventory import (
    build_inventory_decision,
    default_inventory_record,
    load_inventory,
    save_inventory,
    sort_alerts,
)


def _flat_forecast(units: float = 10.0, horizon: int = 30) -> list[dict]:
    start = pd.Timestamp("2026-01-01")
    return [
        {"date": (start + pd.Timedelta(days=i)).strftime("%Y-%m-%d"), "predicted_units": units}
        for i in range(horizon)
    ]


def test_critical_when_stock_runs_out_before_lead_time():
    decision = build_inventory_decision(_flat_forecast(10.0), current_stock=20, lead_time_days=5, safety_stock_days=3)
    assert decision["lead_time_demand"] == 50.0
    assert decision["safety_stock_units"] == 30.0
    assert decision["reorder_point"] == 80
    assert decision["order_up_to"] == 220
    assert decision["recommended_order_quantity"] == 200
    assert decision["days_until_stockout"] == 2.0
    assert decision["stockout_within_lead_time"] is True
    assert decision["estimated_stockout_date"] == "2026-01-03"
    assert decision["status"] == "Critical Stockout Risk"
    assert decision["status_code"] == "critical"


def test_low_stock_when_below_reorder_point_but_above_critical_line():
    decision = build_inventory_decision(_flat_forecast(10.0), current_stock=75, lead_time_days=5, safety_stock_days=3)
    assert decision["reorder_point"] == 80
    assert decision["recommended_order_quantity"] == 145
    assert decision["days_until_stockout"] == 7.5
    assert decision["stockout_within_lead_time"] is False
    assert decision["status"] == "Low Stock (Order Soon)"
    assert decision["status_code"] == "low"
    assert decision["estimated_stockout_date"] == "2026-01-08"


def test_critical_inside_safety_buffer_even_with_long_cover():
    decision = build_inventory_decision(_flat_forecast(10.0), current_stock=30, lead_time_days=1, safety_stock_days=3)
    assert decision["days_until_stockout"] == 3.0
    assert decision["days_until_stockout"] > decision["lead_time_days"]
    assert decision["stockout_within_lead_time"] is False
    assert decision["status_code"] == "critical"
    assert decision["recommended_order_quantity"] > 0


def test_healthy_stock_recommends_no_order():
    decision = build_inventory_decision(_flat_forecast(10.0), current_stock=200, lead_time_days=5, safety_stock_days=3)
    assert decision["days_until_stockout"] == 20.0
    assert decision["reorder_point"] == 80
    assert decision["recommended_order_quantity"] == 0
    assert decision["status"] == "Healthy Stock"
    assert decision["status_code"] == "healthy"


def test_zero_stock_is_critical_and_orders_order_up_to_level():
    decision = build_inventory_decision(_flat_forecast(10.0), current_stock=0, lead_time_days=5, safety_stock_days=3)
    assert decision["days_until_stockout"] == 0.0
    assert decision["stockout_within_lead_time"] is True
    assert decision["status_code"] == "critical"
    assert decision["recommended_order_quantity"] == 220


def test_lead_time_longer_than_forecast_uses_tail_average_extension():
    decision = build_inventory_decision(_flat_forecast(10.0, horizon=14), current_stock=500, lead_time_days=20, safety_stock_days=3)
    # Lead-time demand: 14 days x 10 + 6 extra days x 10 = 200. Safety stock: 3 x 10 = 30. ROP = 230.
    assert decision["lead_time_demand"] == 200.0
    assert decision["reorder_point"] == 230
    assert decision["status_code"] == "healthy"
    assert decision["days_until_stockout"] > 14


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        build_inventory_decision(_flat_forecast(), current_stock=-1, lead_time_days=5, safety_stock_days=3)
    with pytest.raises(ValueError, match="At least one forecast row"):
        build_inventory_decision([], current_stock=10, lead_time_days=5, safety_stock_days=3)


def test_sort_alerts_puts_most_urgent_first():
    alerts = [
        {"sku": "H", "status_code": "healthy", "days_until_stockout": 2.0},
        {"sku": "L2", "status_code": "low", "days_until_stockout": 9.0},
        {"sku": "C2", "status_code": "critical", "days_until_stockout": 4.0},
        {"sku": "L1", "status_code": "low", "days_until_stockout": 6.0},
        {"sku": "C1", "status_code": "critical", "days_until_stockout": 1.0},
    ]
    ordered = [item["sku"] for item in sort_alerts(alerts)]
    assert ordered == ["C1", "C2", "L1", "L2", "H"]


def test_inventory_round_trip(tmp_path):
    path = tmp_path / "inventory.csv"
    records = {"BEV-001": default_inventory_record("BEV-001")}
    records["BEV-001"].update({"current_stock": 120, "lead_time_days": 4, "safety_stock_days": 2})
    save_inventory(path, records)
    loaded = load_inventory(path)
    assert loaded["BEV-001"]["current_stock"] == 120
    assert loaded["BEV-001"]["lead_time_days"] == 4
    assert loaded["BEV-001"]["safety_stock_days"] == 2
    assert load_inventory(tmp_path / "missing.csv") == {}
