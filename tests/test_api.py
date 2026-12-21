"""API integration tests using FastAPI TestClient and an isolated trained service."""

from __future__ import annotations

import threading
import time
from datetime import date

from fastapi.testclient import TestClient

from api.main import create_app
from demandsense.config import Settings
from demandsense.data_generator import generate_sales
from demandsense.service import ForecastService


def wait_for_training(client, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get("/api/v1/models/training").json()
        if job["state"] in {"succeeded", "failed"}:
            return job
        time.sleep(0.2)
    raise AssertionError("Background training did not finish in time.")


def test_health_docs_and_openapi(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True
    assert body["sku_count"] == 15

    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/products" in schema["paths"]
    assert "/api/v1/products/{sku}/forecast" in schema["paths"]
    assert "/api/v1/alerts/stockout" in schema["paths"]
    assert "/api/v1/sales/upload" in schema["paths"]
    assert "/api/v1/models/training" in schema["paths"]


def test_products_history_and_forecast(client):
    products_response = client.get("/api/v1/products")
    assert products_response.status_code == 200
    products = products_response.json()["products"]
    assert len(products) == 15
    sku = products[0]["sku"]

    history = client.get(f"/api/v1/products/{sku}/history", params={"days": 45})
    assert history.status_code == 200
    history_body = history.json()
    assert history_body["days_returned"] == 45
    assert len(history_body["points"]) == 45

    forecast = client.get(f"/api/v1/products/{sku}/forecast", params={"horizon": 30})
    assert forecast.status_code == 200
    body = forecast.json()
    assert body["horizon_days"] == 30
    assert len(body["forecast"]) == 30
    assert body["model_used"] in {"xgboost", "lightgbm"}
    for point in body["forecast"]:
        assert point["lower_bound"] <= point["predicted_units"] <= point["upper_bound"]
    assert body["inventory"]["status_code"] in {"critical", "low", "healthy"}
    assert body["sku"] == sku

    invalid_horizon = client.get(f"/api/v1/products/{sku}/forecast", params={"horizon": 15})
    assert invalid_horizon.status_code == 422
    assert "horizon" in invalid_horizon.json()["detail"]

    missing_sku = client.get("/api/v1/products/NOPE-999/forecast", params={"horizon": 14})
    assert missing_sku.status_code == 404
    assert "not found" in missing_sku.json()["detail"]


def test_alert_report_is_prioritized(client):
    response = client.get("/api/v1/alerts/stockout", params={"horizon": 14})
    assert response.status_code == 200
    report = response.json()
    alerts = report["alerts"]
    assert len(alerts) == 15
    rank = {"critical": 0, "low": 1, "healthy": 2}
    ranks = [rank[item["status_code"]] for item in alerts]
    assert ranks == sorted(ranks)
    summary = report["summary"]
    assert summary["critical"] + summary["low"] + summary["healthy"] == 15
    assert summary["needs_reorder"] == summary["critical"] + summary["low"]
    for item in alerts:
        assert item["status"] in {"Critical Stockout Risk", "Low Stock (Order Soon)", "Healthy Stock"}
        if item["status_code"] == "healthy":
            assert item["recommended_order_quantity"] == 0
        else:
            assert item["recommended_order_quantity"] > 0

    invalid = client.get("/api/v1/alerts/stockout", params={"horizon": 60})
    assert invalid.status_code == 422
    assert "horizon" in invalid.json()["detail"]


def test_inventory_update_changes_status_and_validation(client):
    alerts_before = client.get("/api/v1/alerts/stockout", params={"horizon": 14}).json()["alerts"]
    healthy_item = next(item for item in alerts_before if item["status_code"] == "healthy")
    sku = healthy_item["sku"]
    original = {
        "current_stock": healthy_item["current_stock"],
        "lead_time_days": healthy_item["lead_time_days"],
        "safety_stock_days": healthy_item["safety_stock_days"],
    }
    try:
        update = client.put(
            f"/api/v1/inventory/{sku}",
            json={"current_stock": 0, "lead_time_days": original["lead_time_days"], "safety_stock_days": original["safety_stock_days"]},
        )
        assert update.status_code == 200
        updated = update.json()
        assert updated["status_code"] == "critical"
        assert updated["days_until_stockout"] == 0.0
        assert updated["recommended_order_quantity"] > 0

        forecast = client.get(f"/api/v1/products/{sku}/forecast", params={"horizon": 14}).json()
        assert forecast["inventory"]["status_code"] == "critical"
        report_after = client.get("/api/v1/alerts/stockout", params={"horizon": 14}).json()
        assert report_after["alerts"][0]["status_code"] == "critical"
        item_after = next(item for item in report_after["alerts"] if item["sku"] == sku)
        assert item_after["current_stock"] == 0

        bad = client.put(f"/api/v1/inventory/{sku}", json={"current_stock": -5, "lead_time_days": 5, "safety_stock_days": 3})
        assert bad.status_code == 422
        assert "current_stock" in bad.json()["detail"]

        missing = client.put(
            "/api/v1/inventory/NOPE-999",
            json={"current_stock": 10, "lead_time_days": 5, "safety_stock_days": 3},
        )
        assert missing.status_code == 404
    finally:
        restore = client.put(f"/api/v1/inventory/{sku}", json=original)
        assert restore.status_code == 200


def test_model_comparison_endpoint(client):
    response = client.get("/api/v1/models/comparison")
    assert response.status_code == 200
    body = response.json()
    assert body["best_model"] in body["models"]
    assert set(body["models"]) == {"moving_average", "xgboost", "lightgbm"}
    assert body["split"]["holdout_days"] == 60
    assert "coverage_80" in body["models"]["xgboost"]
    assert "coverage_80" in body["models"]["lightgbm"]
    assert len(body["features"]) >= 10


def test_upload_rejects_bad_files_with_helpful_errors(client):
    missing_column = client.post(
        "/api/v1/sales/upload",
        files={"file": ("sales.csv", b"date,sku\n2026-01-01,A\n", "text/csv")},
    )
    assert missing_column.status_code == 422
    assert "Missing required column(s): units_sold" in missing_column.json()["detail"]
    assert missing_column.json()["error"] == "data_validation_error"

    negative = client.post(
        "/api/v1/sales/upload",
        files={"file": ("sales.csv", b"date,sku,units_sold\n2025-01-01,ABC,-4\n", "text/csv")},
    )
    assert negative.status_code == 422
    assert "cannot be negative" in negative.json()["detail"]

    wrong_type = client.post(
        "/api/v1/sales/upload",
        files={"file": ("sales.xlsx", b"date,sku,units_sold\n2025-01-01,ABC,4\n", "application/octet-stream")},
    )
    assert wrong_type.status_code == 422
    assert "Only .csv files" in wrong_type.json()["detail"]

    empty = client.post("/api/v1/sales/upload", files={"file": ("sales.csv", b"", "text/csv")})
    assert empty.status_code == 422
    assert "empty" in empty.json()["detail"]

    short_rows = ["date,sku,units_sold"] + [
        f"2026-01-{day:02d},SHORT-1,5" for day in range(2, 22)
    ]
    short_history = client.post(
        "/api/v1/sales/upload",
        files={"file": ("sales.csv", ("\n".join(short_rows) + "\n").encode(), "text/csv")},
    )
    assert short_history.status_code == 422
    detail = short_history.json()["detail"]
    assert "Not enough history" in detail and "SHORT-1 has 20 days" in detail


def test_upload_valid_csv_trains_and_serves_new_skus(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    fresh_service = ForecastService(settings)
    app = create_app(service=fresh_service)

    sales, _ = generate_sales(start=date(2026, 1, 1), end=date(2026, 6, 15), seed=11)
    subset = sales.loc[sales["sku"].isin(["BEV-001", "SNK-001", "HHD-003"])].copy()
    content = subset.to_csv(index=False).encode("utf-8")

    with TestClient(app) as client:
        before = client.get("/health").json()
        assert before["model_ready"] is False
        blocked = client.get("/api/v1/products")
        assert blocked.status_code == 503
        assert "No trained model" in blocked.json()["detail"]

        upload = client.post(
            "/api/v1/sales/upload",
            files={"file": ("my_sales.csv", content, "text/csv")},
        )
        assert upload.status_code == 202, upload.text
        assert upload.json()["state"] == "running"
        job = wait_for_training(client)
        assert job["state"] == "succeeded", job
        body = job["result"]
        assert body["sku_count"] == 3
        assert body["rows_cleaned"] == 3 * 166
        assert body["best_model"] in {"moving_average", "xgboost", "lightgbm"}
        assert settings.bundle_path.is_file()
        assert settings.raw_sales_path.is_file()

        products = client.get("/api/v1/products").json()
        assert products["count"] == 3
        assert {item["sku"] for item in products["products"]} == {"BEV-001", "SNK-001", "HHD-003"}

        alerts = client.get("/api/v1/alerts/stockout", params={"horizon": 14}).json()
        # New SKUs have no saved stock, so all must start as critical until settings are updated.
        assert alerts["summary"]["critical"] == 3
        first = alerts["alerts"][0]
        update = client.put(
            f"/api/v1/inventory/{first['sku']}",
            json={"current_stock": 5000, "lead_time_days": 5, "safety_stock_days": 3},
        )
        assert update.status_code == 200
        assert update.json()["status_code"] == "healthy"

        retrain = client.post("/api/v1/models/retrain")
        assert retrain.status_code == 202
        assert retrain.json()["state"] == "running"
        retrain_job = wait_for_training(client)
        assert retrain_job["state"] == "succeeded", retrain_job
        assert retrain_job["result"]["sku_count"] == 3


def test_api_stays_responsive_while_training_runs(tmp_path, monkeypatch):
    import demandsense.service as service_module

    started = threading.Event()
    release = threading.Event()
    real_train_pipeline = service_module.train_pipeline

    def slow_train_pipeline(*args, **kwargs):
        started.set()
        assert release.wait(30), "test did not release the training job"
        return real_train_pipeline(*args, **kwargs)

    monkeypatch.setattr(service_module, "train_pipeline", slow_train_pipeline)

    settings = Settings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    app = create_app(service=ForecastService(settings))
    sales, _ = generate_sales(start=date(2026, 1, 1), end=date(2026, 6, 15), seed=11)
    subset = sales.loc[sales["sku"].isin(["BEV-001", "SNK-001", "HHD-003"])].copy()
    content = subset.to_csv(index=False).encode("utf-8")

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/sales/upload",
            files={"file": ("my_sales.csv", content, "text/csv")},
        )
        assert upload.status_code == 202, upload.text
        assert started.wait(10), "training thread did not start"
        try:
            health = client.get("/health")
            assert health.status_code == 200
            assert client.get("/api/v1/models/training").json()["state"] == "running"
            second = client.post(
                "/api/v1/sales/upload",
                files={"file": ("my_sales.csv", content, "text/csv")},
            )
            assert second.status_code == 409
            assert second.json()["error"] == "training_in_progress"
        finally:
            release.set()
        job = wait_for_training(client)
        assert job["state"] == "succeeded", job
        assert client.get("/health").json()["model_ready"] is True
