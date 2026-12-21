"""Tests for model comparison, recursive forecasts, artifacts and service errors."""

from __future__ import annotations

import json
import math

import joblib
import pytest

from demandsense.config import Settings
from demandsense.forecasting import compute_metrics, recursive_forecast
from demandsense.service import (
    ForecastService,
    InvalidInputError,
    ModelNotReadyError,
    SKUNotFoundError,
)


def test_metrics_are_correct_and_mape_skips_zero_actuals():
    result = compute_metrics([0, 10], [5, 12])
    assert result["mae"] == pytest.approx(3.5)
    assert result["rmse"] == pytest.approx(math.sqrt(14.5), abs=0.001)
    assert result["mape"] == pytest.approx(20.0)


def test_training_saves_artifacts_and_compares_three_models(trained_env):
    assert trained_env.bundle_path.is_file()
    assert trained_env.metrics_path.is_file()
    metrics = json.loads(trained_env.metrics_path.read_text(encoding="utf-8"))
    bundle = joblib.load(trained_env.bundle_path)

    assert set(metrics["models"]) == {"moving_average", "xgboost", "lightgbm"}
    for model in metrics["models"].values():
        for key in ("mae", "rmse", "mape"):
            assert model[key] > 0
        assert set(model["horizon_14"]) == {"mae", "rmse", "mape"}
        assert set(model["horizon_30"]) == {"mae", "rmse", "mape"}
    baseline_rmse = metrics["models"]["moving_average"]["rmse"]
    assert metrics["models"]["xgboost"]["rmse"] < baseline_rmse
    best_key = min(metrics["models"], key=lambda key: metrics["models"][key]["rmse"])
    assert metrics["best_model"] == best_key
    assert bundle["best_model"] == best_key
    assert metrics["models"]["xgboost"]["coverage_80"] == pytest.approx(0.80, abs=0.03)
    assert metrics["models"]["lightgbm"]["coverage_80"] == pytest.approx(0.80, abs=0.03)
    assert bundle["sku_to_code"] and len(bundle["skus"]) == 15
    assert "model" in bundle and "lower_model" in bundle and "upper_model" in bundle


def test_split_is_chronological_without_future_leakage(trained_env):
    metrics = json.loads(trained_env.metrics_path.read_text(encoding="utf-8"))
    split = metrics["split"]
    assert "chronological" in split["strategy"]
    assert split["holdout_days"] == 60
    assert split["forecast_horizon_days"] == 30
    assert len(split["evaluation_origins"]) == 2
    # Each training window ends before its own forecast window begins.
    assert split["train_windows"] == split["evaluation_origins"]
    assert split["train_windows"] == sorted(split["train_windows"])
    assert split["train_windows"][0] < split["test_start"]
    assert split["train_windows"][1] < split["test_end"]
    assert split["test_end"] == metrics["data"]["end_date"]
    assert split["evaluation_rows"] == 15 * 30 * 2
    assert metrics["interval_coverage_80"] == pytest.approx(0.80, abs=0.03)


def test_recursive_forecast_shapes_bounds_and_horizon_consistency(trained_env):
    bundle = joblib.load(trained_env.bundle_path)
    skus = [item["sku"] for item in bundle["skus"]]
    forecast_30 = recursive_forecast(bundle, skus, horizon=30)
    forecast_14 = recursive_forecast(bundle, skus, horizon=14)

    for sku in skus:
        rows_30 = forecast_30[sku]
        rows_14 = forecast_14[sku]
        assert len(rows_30) == 30
        assert len(rows_14) == 14
        assert rows_30[:14] == rows_14
        dates = [row["date"] for row in rows_30]
        assert dates == sorted(dates) and len(set(dates)) == 30
        assert dates[0] > bundle["history"][sku]["dates"][-1]
        for row in rows_30:
            assert row["predicted_units"] >= 0
            assert 0 <= row["lower_bound"] <= row["predicted_units"] <= row["upper_bound"]

    averages = {sku: sum(row["predicted_units"] for row in forecast_30[sku]) for sku in skus}
    assert len(set(round(value, 1) for value in averages.values())) > 5


def test_missing_inventory_file_is_seeded_from_demo_stock(trained_env, tmp_path):
    settings = Settings(data_dir=tmp_path / "data", artifacts_dir=trained_env.artifacts_dir)
    settings.ensure_directories()
    settings.inventory_seed_path.write_text(
        "sku,current_stock,lead_time_days,safety_stock_days,updated_at\n"
        "BEV-001,321,5,2,2026-01-01\n",
        encoding="utf-8",
    )
    service = ForecastService(settings)
    inventory = {item["sku"]: item for item in service.list_inventory()["inventory"]}
    assert inventory["BEV-001"]["current_stock"] == 321
    assert inventory["BEV-001"]["lead_time_days"] == 5
    assert inventory["BEV-001"]["safety_stock_days"] == 2
    # SKUs that are not in the seed still start with the safe default (zero stock).
    assert inventory["BEV-002"]["current_stock"] == 0
    assert settings.inventory_path.is_file()


def test_service_forecast_alert_and_history_contracts(service):
    products = service.list_products()
    assert products["count"] == 15
    first = products["products"][0]
    for key in ("sku", "product_name", "category", "latest_date", "avg_daily_units_30d", "status", "status_code"):
        assert key in first

    forecast = service.get_forecast(first["sku"], horizon=14)
    assert len(forecast["forecast"]) == 14
    assert len(forecast["history"]) <= 90
    assert forecast["inventory"]["status_code"] in {"critical", "low", "healthy"}
    assert forecast["summary"]["forecast_total_units"] > 0

    history = service.get_history(first["sku"], days=30)
    assert history["days_returned"] == 30
    assert history["points"][-1]["date"] == first["latest_date"]

    report = service.get_alerts(horizon=14)
    assert report["summary"]["total_skus"] == 15
    assert len(report["alerts"]) == 15
    assert report["summary"]["critical"] + report["summary"]["low"] + report["summary"]["healthy"] == 15
    codes = [item["status_code"] for item in report["alerts"]]
    rank = {"critical": 0, "low": 1, "healthy": 2}
    assert [rank[code] for code in codes] == sorted(rank[code] for code in codes)
    assert report["summary"]["total_recommended_units"] > 0


def test_service_rejects_unknown_sku_bad_horizon_and_missing_model(trained_env, tmp_path):
    service = ForecastService(trained_env)
    with pytest.raises(SKUNotFoundError, match="not found"):
        service.get_forecast("DOES-NOT-EXIST", horizon=14)
    with pytest.raises(InvalidInputError, match="horizon must be one of 14, 30"):
        service.get_forecast("BEV-001", horizon=15)
    with pytest.raises(InvalidInputError, match="horizon must be one of 14, 30"):
        service.get_alerts(horizon=7)

    empty = ForecastService(Settings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts"))
    assert empty.health()["model_ready"] is False
    with pytest.raises(ModelNotReadyError, match="No trained model"):
        empty.list_products()
