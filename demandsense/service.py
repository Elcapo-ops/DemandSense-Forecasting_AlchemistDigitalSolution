"""Application service shared by the FastAPI routes: forecasts, alerts, uploads, inventory."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from typing import Any

import joblib

from .config import (
    DEFAULT_HORIZON,
    DEFAULT_HORIZON_FOR_ALERTS,
    DEFAULT_ORDER_CYCLE_DAYS,
    HISTORY_DISPLAY_DAYS,
    RANDOM_SEED,
    SUPPORTED_HORIZONS,
    UPLOAD_MAX_BYTES,
    Settings,
)
from .forecasting import recursive_forecast, train_pipeline
from .inventory import (
    InventoryDataError,
    STATUS_CODES,
    build_inventory_decision,
    default_inventory_record,
    load_inventory,
    save_inventory,
    sort_alerts,
)
from .preprocessing import DataValidationError, clean_sales, read_sales_csv


class ServiceError(RuntimeError):
    """Base error for service-level failures."""


class ModelNotReadyError(ServiceError):
    """No usable trained model exists yet."""


class SKUNotFoundError(ServiceError):
    """The requested SKU is not in the current model."""


class InvalidInputError(ServiceError):
    """A request value is outside the accepted range."""


class TrainingInProgressError(ServiceError):
    """A training job is already running."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


class ForecastService:
    """Loads model artifacts, answers forecast requests and applies inventory policy."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._bundle: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None
        self._inventory: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._revision = 0
        self._alerts_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._job_lock = threading.Lock()
        self._job: dict[str, Any] = {
            "state": "idle",
            "message": "No training job has run in this server session.",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "result": None,
        }

    # ------------------------------------------------------------------ loading
    def _load_artifacts_unlocked(self) -> None:
        if not self.settings.bundle_path.is_file():
            raise ModelNotReadyError(
                "No trained model was found. Run `python scripts/generate_data.py` and "
                "`python scripts/train.py`, or upload a sales CSV."
            )
        try:
            bundle = joblib.load(self.settings.bundle_path)
            metrics = json.loads(self.settings.metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelNotReadyError(
                f"The saved model could not be loaded: {exc}. "
                "Retrain it with `python scripts/train.py`."
            ) from exc
        if not isinstance(bundle, dict) or "history" not in bundle or "skus" not in bundle:
            raise ModelNotReadyError(
                "The saved model file has an unexpected format. Retrain it with `python scripts/train.py`."
            )
        self._bundle = bundle
        self._metrics = metrics

    def _sync_inventory_unlocked(self) -> None:
        assert self._bundle is not None
        skus = [item["sku"] for item in self._bundle["skus"]]
        try:
            if self.settings.inventory_path.is_file():
                existing = load_inventory(self.settings.inventory_path)
            elif self.settings.inventory_seed_path.is_file():
                # Fresh deployments start with the shipped demo stock levels.
                existing = load_inventory(self.settings.inventory_seed_path)
            else:
                existing = {}
        except InventoryDataError as exc:
            raise ServiceError(str(exc)) from exc
        synced: dict[str, dict[str, Any]] = {}
        changed = set(existing) != set(skus)
        for sku in skus:
            if sku in existing:
                synced[sku] = existing[sku]
            else:
                synced[sku] = default_inventory_record(sku)
                changed = True
        if changed or not self.settings.inventory_path.is_file():
            save_inventory(self.settings.inventory_path, synced)
        self._inventory = synced

    def _ensure_loaded_unlocked(self) -> None:
        if self._loaded:
            return
        self._load_artifacts_unlocked()
        self._sync_inventory_unlocked()
        self._loaded = True
        self._revision += 1
        self._alerts_cache.clear()

    def _reload_unlocked(self) -> None:
        self._loaded = False
        self._bundle = None
        self._metrics = None
        self._ensure_loaded_unlocked()

    # ------------------------------------------------------------------ helpers
    def _require_sku_unlocked(self, sku: str) -> str:
        assert self._bundle is not None
        normalized = str(sku).strip().upper()
        if normalized not in self._bundle["sku_to_code"]:
            available = ", ".join(sorted(self._bundle["sku_to_code"]))
            raise SKUNotFoundError(
                f"SKU '{sku}' was not found. Available SKUs: {available}."
            )
        return normalized

    @staticmethod
    def _validate_horizon(horizon: int) -> int:
        try:
            value = int(horizon)
        except (TypeError, ValueError) as exc:
            raise InvalidInputError("horizon must be 14 or 30 days.") from exc
        if value not in SUPPORTED_HORIZONS:
            raise InvalidInputError(
                f"horizon must be one of {', '.join(str(h) for h in SUPPORTED_HORIZONS)} days; got {horizon}."
            )
        return value

    @staticmethod
    def _validate_non_negative_int(name: str, value: Any, maximum: int) -> int:
        if isinstance(value, bool):
            raise InvalidInputError(f"{name} must be a whole number.")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise InvalidInputError(f"{name} must be a whole number.") from exc
        if number != value and not (isinstance(value, str) and value.strip().isdigit()):
            raise InvalidInputError(f"{name} must be a whole number.")
        if number < 0 or number > maximum:
            raise InvalidInputError(f"{name} must be between 0 and {maximum}.")
        return number

    def _meta_unlocked(self) -> dict[str, dict[str, str]]:
        assert self._bundle is not None
        return {item["sku"]: item for item in self._bundle["skus"]}

    def _history_points_unlocked(self, sku: str, days: int | None = None) -> list[dict[str, Any]]:
        assert self._bundle is not None
        history = self._bundle["history"][sku]
        dates = history["dates"]
        units = history["units"]
        if days is not None:
            dates = dates[-days:]
            units = units[-days:]
        return [{"date": date, "units_sold": int(unit)} for date, unit in zip(dates, units)]

    def _inventory_record_unlocked(self, sku: str) -> dict[str, Any]:
        record = self._inventory.get(sku)
        if record is None:
            record = default_inventory_record(sku)
            self._inventory[sku] = record
        return record

    def _decision_for_unlocked(self, sku: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        record = self._inventory_record_unlocked(sku)
        return build_inventory_decision(
            rows,
            current_stock=record["current_stock"],
            lead_time_days=record["lead_time_days"],
            safety_stock_days=record["safety_stock_days"],
            order_cycle_days=DEFAULT_ORDER_CYCLE_DAYS,
        )

    # ------------------------------------------------------------------ system
    def health(self) -> dict[str, Any]:
        with self._lock:
            if not self.settings.bundle_path.is_file():
                return {
                    "status": "ok",
                    "model_ready": False,
                    "best_model": None,
                    "trained_at": None,
                    "sku_count": None,
                    "detail": (
                        "No trained model found. Run `python scripts/train.py` or upload a sales CSV."
                    ),
                }
            try:
                self._ensure_loaded_unlocked()
            except ServiceError as exc:
                return {
                    "status": "degraded",
                    "model_ready": False,
                    "best_model": None,
                    "trained_at": None,
                    "sku_count": None,
                    "detail": str(exc),
                }
            assert self._bundle is not None
            return {
                "status": "ok",
                "model_ready": True,
                "best_model": self._bundle.get("best_model_label"),
                "trained_at": self._bundle.get("trained_at"),
                "sku_count": len(self._bundle["skus"]),
                "detail": None,
            }

    # ------------------------------------------------------------------ products and history
    def list_products(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_unlocked()
            assert self._bundle is not None
            alerts = self._build_alerts_unlocked(DEFAULT_HORIZON_FOR_ALERTS)
            alert_by_sku = {item["sku"]: item for item in alerts["alerts"]}
            products: list[dict[str, Any]] = []
            for item in self._bundle["skus"]:
                sku = item["sku"]
                history = self._bundle["history"][sku]
                units = [int(value) for value in history["units"]]
                last_30 = units[-30:]
                previous_30 = units[-60:-30] if len(units) >= 60 else units[:-30]
                avg_30 = sum(last_30) / len(last_30) if last_30 else 0.0
                avg_prev = sum(previous_30) / len(previous_30) if previous_30 else 0.0
                change = round((avg_30 - avg_prev) / avg_prev * 100.0, 1) if avg_prev > 0 else None
                alert = alert_by_sku[sku]
                products.append(
                    {
                        "sku": sku,
                        "product_name": item["product_name"],
                        "category": item["category"],
                        "latest_date": history["dates"][-1],
                        "days_of_history": len(units),
                        "total_units": int(sum(units)),
                        "units_last_30_days": int(sum(last_30)),
                        "avg_daily_units_30d": round(avg_30, 2),
                        "change_vs_previous_30d_pct": change,
                        "status": alert["status"],
                        "status_code": alert["status_code"],
                        "days_until_stockout": alert["days_until_stockout"],
                        "current_stock": alert["current_stock"],
                    }
                )
            return {"count": len(products), "products": products}

    def get_history(self, sku: str, days: int = HISTORY_DISPLAY_DAYS) -> dict[str, Any]:
        days = self._validate_non_negative_int("days", days, 3650)
        if days < 1:
            raise InvalidInputError("days must be at least 1.")
        with self._lock:
            self._ensure_loaded_unlocked()
            assert self._bundle is not None
            normalized = self._require_sku_unlocked(sku)
            meta = self._meta_unlocked()[normalized]
            history = self._bundle["history"][normalized]
            all_units = [int(value) for value in history["units"]]
            points = self._history_points_unlocked(normalized, days=days)
            return {
                "sku": normalized,
                "product_name": meta["product_name"],
                "category": meta["category"],
                "days_returned": len(points),
                "points": points,
                "summary": {
                    "start_date": history["dates"][0],
                    "end_date": history["dates"][-1],
                    "days_of_history": len(all_units),
                    "total_units": int(sum(all_units)),
                    "average_daily_units": round(sum(all_units) / len(all_units), 2),
                    "latest_7_day_average": round(sum(all_units[-7:]) / len(all_units[-7:]), 2),
                    "latest_30_day_average": round(sum(all_units[-30:]) / len(all_units[-30:]), 2),
                },
            }

    # ------------------------------------------------------------------ forecasts and alerts
    def _build_alerts_unlocked(self, horizon: int) -> dict[str, Any]:
        assert self._bundle is not None
        cache_key = (self._revision, horizon)
        cached = self._alerts_cache.get(cache_key)
        if cached is not None:
            return cached

        meta = self._meta_unlocked()
        skus = sorted(self._bundle["sku_to_code"], key=lambda key: self._bundle["sku_to_code"][key])
        forecasts = recursive_forecast(self._bundle, skus, horizon=horizon)
        alerts: list[dict[str, Any]] = []
        for sku in skus:
            rows = forecasts[sku]
            decision = self._decision_for_unlocked(sku, rows)
            predicted = [row["predicted_units"] for row in rows]
            record = self._inventory_record_unlocked(sku)
            alerts.append(
                {
                    "sku": sku,
                    "product_name": meta[sku]["product_name"],
                    "category": meta[sku]["category"],
                    **decision,
                    "forecast_avg_daily": round(sum(predicted) / len(predicted), 2),
                    "forecast_total_units": round(sum(predicted), 1),
                    "forecast_period_days": horizon,
                    "updated_at": record["updated_at"],
                }
            )
        ordered = sort_alerts(alerts)
        counts = {code: sum(1 for item in ordered if item["status_code"] == code) for code in STATUS_CODES.values()}
        as_of = max(self._bundle["history"][sku]["dates"][-1] for sku in skus)
        report = {
            "generated_for_date": as_of,
            "horizon_days": horizon,
            "order_cycle_days": DEFAULT_ORDER_CYCLE_DAYS,
            "summary": {
                "total_skus": len(ordered),
                "critical": counts["critical"],
                "low": counts["low"],
                "healthy": counts["healthy"],
                "needs_reorder": counts["critical"] + counts["low"],
                "total_recommended_units": int(
                    sum(item["recommended_order_quantity"] for item in ordered)
                ),
            },
            "alerts": ordered,
        }
        self._alerts_cache[cache_key] = report
        return report

    def get_alerts(self, horizon: int = DEFAULT_HORIZON_FOR_ALERTS) -> dict[str, Any]:
        value = self._validate_horizon(horizon)
        with self._lock:
            self._ensure_loaded_unlocked()
            return self._build_alerts_unlocked(value)

    def get_forecast(self, sku: str, horizon: int = DEFAULT_HORIZON) -> dict[str, Any]:
        value = self._validate_horizon(horizon)
        with self._lock:
            self._ensure_loaded_unlocked()
            assert self._bundle is not None
            normalized = self._require_sku_unlocked(sku)
            meta = self._meta_unlocked()[normalized]
            rows = recursive_forecast(self._bundle, [normalized], horizon=value)[normalized]
            decision = self._decision_for_unlocked(normalized, rows)
            predicted = [row["predicted_units"] for row in rows]
            history = self._bundle["history"][normalized]
            trailing_30 = history["units"][-30:]
            history_avg_30 = sum(trailing_30) / len(trailing_30)
            return {
                "sku": normalized,
                "product_name": meta["product_name"],
                "category": meta["category"],
                "as_of": history["dates"][-1],
                "history_days": min(HISTORY_DISPLAY_DAYS, len(history["dates"])),
                "horizon_days": value,
                "model_used": self._bundle["best_model"],
                "model_label": self._bundle["best_model_label"],
                "history": self._history_points_unlocked(normalized, days=HISTORY_DISPLAY_DAYS),
                "forecast": rows,
                "inventory": decision,
                "summary": {
                    "forecast_total_units": round(sum(predicted), 2),
                    "forecast_avg_daily": round(sum(predicted) / len(predicted), 2),
                    "forecast_first_7_days": round(sum(predicted[:7]), 2),
                    "forecast_first_14_days": round(sum(predicted[:14]), 2),
                    "history_avg_daily_30d": round(history_avg_30, 2),
                },
            }

    # ------------------------------------------------------------------ inventory
    def list_inventory(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_unlocked()
            assert self._bundle is not None
            meta = self._meta_unlocked()
            records = [dict(self._inventory_record_unlocked(item["sku"])) for item in self._bundle["skus"]]
            for record in records:
                record["product_name"] = meta[record["sku"]]["product_name"]
            return {"count": len(records), "inventory": records}

    def update_inventory(
        self,
        sku: str,
        current_stock: int,
        lead_time_days: int,
        safety_stock_days: int,
    ) -> dict[str, Any]:
        stock = self._validate_non_negative_int("current_stock", current_stock, 10_000_000)
        lead = self._validate_non_negative_int("lead_time_days", lead_time_days, 60)
        safety = self._validate_non_negative_int("safety_stock_days", safety_stock_days, 60)
        with self._lock:
            self._ensure_loaded_unlocked()
            normalized = self._require_sku_unlocked(sku)
            self._inventory[normalized] = {
                "sku": normalized,
                "current_stock": stock,
                "lead_time_days": lead,
                "safety_stock_days": safety,
                "updated_at": _utc_now(),
            }
            save_inventory(self.settings.inventory_path, self._inventory)
            self._revision += 1
            self._alerts_cache.clear()
            report = self._build_alerts_unlocked(DEFAULT_HORIZON_FOR_ALERTS)
            return next(item for item in report["alerts"] if item["sku"] == normalized)

    # ------------------------------------------------------------------ metrics
    def get_comparison(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_unlocked()
            assert self._metrics is not None
            return self._metrics

    # ------------------------------------------------------------------ data ingestion and retraining
    def _response_from_metrics(self, message: str, report: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": message,
            "rows_received": int(report["raw_rows"]),
            "rows_cleaned": int(report["clean_rows"]),
            "sku_count": int(report["sku_count"]),
            "start_date": report["start_date"],
            "end_date": report["end_date"],
            "data_quality": report,
            "best_model": metrics["best_model"],
            "best_model_label": metrics["best_model_label"],
            "model_trained_at": metrics["trained_at"],
            "metrics": metrics["models"],
        }

    def training_status(self) -> dict[str, Any]:
        """Return the state of the current or last training job."""
        with self._job_lock:
            return dict(self._job)

    def _start_training(
        self,
        clean: Any,
        report: dict[str, Any],
        content: bytes | None,
        message: str,
        success_message: str,
    ) -> dict[str, Any]:
        with self._job_lock:
            if self._job["state"] == "running":
                raise TrainingInProgressError(
                    "A training job is already running. Wait for it to finish before you start another one."
                )
            self._job = {
                "state": "running",
                "message": message,
                "started_at": _utc_now(),
                "finished_at": None,
                "error": None,
                "result": None,
            }
        thread = threading.Thread(
            target=self._run_training_job,
            args=(clean, report, content, success_message),
            name="demandsense-training",
            daemon=True,
        )
        thread.start()
        return self.training_status()

    def _run_training_job(
        self,
        clean: Any,
        report: dict[str, Any],
        content: bytes | None,
        success_message: str,
    ) -> None:
        try:
            _, metrics = train_pipeline(clean, report, self.settings, seed=RANDOM_SEED)
            if content is not None:
                self.settings.ensure_directories()
                temp_raw = self.settings.raw_sales_path.with_suffix(".csv.tmp")
                temp_raw.write_bytes(content)
                os.replace(temp_raw, self.settings.raw_sales_path)
            with self._lock:
                self._reload_unlocked()
            result = self._response_from_metrics(success_message, report, metrics)
        except Exception as exc:  # keep the previous model serving if a job fails
            with self._job_lock:
                self._job.update(
                    state="failed",
                    finished_at=_utc_now(),
                    error=str(exc),
                    message="Training failed. The previous model is still active.",
                )
            return
        with self._job_lock:
            self._job.update(
                state="succeeded",
                finished_at=_utc_now(),
                error=None,
                message=success_message,
                result=result,
            )

    def upload_sales(self, content: bytes, filename: str | None = None) -> dict[str, Any]:
        name = (filename or "upload.csv").strip()
        if not name.lower().endswith(".csv"):
            raise DataValidationError(
                f"Only .csv files are accepted; received '{name}'. Export your sales data as CSV and upload it again."
            )
        if not content:
            raise DataValidationError("The uploaded CSV file is empty. Add a header row and data rows.")
        if len(content) > UPLOAD_MAX_BYTES:
            size_mb = len(content) / (1024 * 1024)
            raise DataValidationError(
                f"The CSV file is {size_mb:.1f} MB. The maximum upload size is "
                f"{UPLOAD_MAX_BYTES // (1024 * 1024)} MB."
            )
        raw = read_sales_csv(content)
        clean, report = clean_sales(raw)
        return self._start_training(
            clean,
            report,
            content,
            message="Sales data accepted. Training is running in the background.",
            success_message="Sales data uploaded and the model was retrained.",
        )

    def retrain(self) -> dict[str, Any]:
        if not self.settings.raw_sales_path.is_file():
            raise DataValidationError(
                f"No raw sales file was found at {self.settings.raw_sales_path}. "
                "Run `python scripts/generate_data.py` or upload a CSV first."
            )
        raw = read_sales_csv(self.settings.raw_sales_path)
        clean, report = clean_sales(raw)
        return self._start_training(
            clean,
            report,
            None,
            message="Retraining started from the saved raw sales file.",
            success_message="Model retrained from the saved raw sales file.",
        )
