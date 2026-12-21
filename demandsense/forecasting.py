"""Chronological model comparison, recursive forecasting and artifact saving."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from .config import (
    DEFAULT_ORDER_CYCLE_DAYS,
    EVAL_HORIZON,
    HOLDOUT_DAYS,
    MIN_HISTORY_DAYS,
    RANDOM_SEED,
    ROLLING_WINDOW_DAYS,
    Settings,
)
from .preprocessing import (
    FEATURE_COLUMNS,
    DataValidationError,
    build_training_features,
    clean_sales,
    future_feature_row,
    read_sales_csv,
)

BASELINE_KEY = "moving_average"
ML_KEY = "xgboost"
LGBM_KEY = "lightgbm"
MODEL_KEYS = (BASELINE_KEY, ML_KEY, LGBM_KEY)
MODEL_LABELS = {
    BASELINE_KEY: "7-day moving average (baseline)",
    ML_KEY: "XGBoost with lag and calendar features",
    LGBM_KEY: "LightGBM with lag and calendar features",
}
MODEL_DESCRIPTIONS = {
    BASELINE_KEY: (
        "Forecasts every future day as the mean of the previous 7 days. "
        "Simple, transparent and needs no training."
    ),
    ML_KEY: (
        "Global gradient-boosted tree model. Uses sales lags, rolling averages, "
        "day of week, month, holiday flags and trend. Quantile models form the 80% range."
    ),
    LGBM_KEY: (
        "Global gradient-boosted tree model (LightGBM). Uses the same sales lags, rolling "
        "averages, day of week, month, holiday flags and trend. Quantile models form the 80% range."
    ),
}
INTERVAL_Z = 1.2816  # 80% interval for a normal distribution; used by the baseline.

# Tree counts for the point and quantile models. Lower counts train faster on slow hosts.
XGB_POINT_TREES = 300
XGB_QUANTILE_TREES = 200
LGBM_POINT_TREES = 300
LGBM_QUANTILE_TREES = 200


def _default_n_jobs() -> int:
    """Use one thread on Render's small free CPU; allow a few threads elsewhere."""
    override = os.environ.get("DEMANDSENSE_N_JOBS", "").strip()
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    if os.environ.get("RENDER"):
        return 1
    return max(1, min(4, os.cpu_count() or 1))


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    """Return MAE, RMSE and MAPE (percent).

    MAPE is undefined when actual demand is zero. It is computed on days with positive
    actual sales; zero-sales days still count in MAE and RMSE. If every actual is zero,
    MAPE is reported as 0.0.
    """
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("actual and predicted must contain the same non-zero number of values.")
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    positive = y_true > 0
    if positive.any():
        mape = float(np.mean(np.abs(errors[positive]) / y_true[positive]) * 100.0)
    else:
        mape = 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape": round(mape, 3),
    }


def _fit_xgboost(train_features: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Fit the point model and two quantile models on the supplied training rows."""
    if len(train_features) < 20:
        raise DataValidationError(
            "Not enough training rows after lag features were created. "
            "Provide longer sales history for each SKU."
        )
    x_train = train_features[FEATURE_COLUMNS]
    y_train = train_features["units_sold"].astype(float)

    n_jobs = _default_n_jobs()
    point_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=XGB_POINT_TREES,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        tree_method="hist",
    )
    point_model.fit(x_train, y_train)

    quantile_settings = dict(
        objective="reg:quantileerror",
        n_estimators=XGB_QUANTILE_TREES,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        tree_method="hist",
    )
    lower_model = XGBRegressor(quantile_alpha=0.10, **quantile_settings)
    upper_model = XGBRegressor(quantile_alpha=0.90, **quantile_settings)
    lower_model.fit(x_train, y_train)
    upper_model.fit(x_train, y_train)
    return {"model": point_model, "lower_model": lower_model, "upper_model": upper_model}


def _fit_lightgbm(train_features: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Fit the LightGBM point model and two quantile models on the supplied training rows."""
    if len(train_features) < 20:
        raise DataValidationError(
            "Not enough training rows after lag features were created. "
            "Provide longer sales history for each SKU."
        )
    x_train = train_features[FEATURE_COLUMNS]
    y_train = train_features["units_sold"].astype(float)

    n_jobs = _default_n_jobs()
    point_model = LGBMRegressor(
        objective="regression",
        n_estimators=LGBM_POINT_TREES,
        learning_rate=0.05,
        max_depth=6,
        min_child_samples=3,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=-1,
    )
    point_model.fit(x_train, y_train)

    quantile_settings = dict(
        objective="quantile",
        n_estimators=LGBM_QUANTILE_TREES,
        learning_rate=0.05,
        max_depth=5,
        min_child_samples=4,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=-1,
    )
    lower_model = LGBMRegressor(alpha=0.10, **quantile_settings)
    upper_model = LGBMRegressor(alpha=0.90, **quantile_settings)
    lower_model.fit(x_train, y_train)
    upper_model.fit(x_train, y_train)
    return {"model": point_model, "lower_model": lower_model, "upper_model": upper_model}


def _fit_model(model_key: str, train_features: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Fit the point and quantile models for one ML model key."""
    if model_key == LGBM_KEY:
        return _fit_lightgbm(train_features, seed=seed)
    return _fit_xgboost(train_features, seed=seed)


def _calibrated_bounds(
    point: float,
    lower: float,
    upper: float,
    scale_low: float,
    scale_high: float,
) -> tuple[float, float]:
    """Widen or narrow raw quantile bounds to the target coverage found on the holdout."""
    floor = max(1.0, 0.05 * abs(point))
    low_width = max(point - lower, floor)
    high_width = max(upper - point, floor)
    return point - scale_low * low_width, point + scale_high * high_width


def _bundle_history(clean: pd.DataFrame, sku_order: list[str]) -> dict[str, dict[str, list[Any]]]:
    history: dict[str, dict[str, list[Any]]] = {}
    for sku in sku_order:
        group = clean.loc[clean["sku"] == sku].sort_values("date")
        history[sku] = {
            "dates": group["date"].dt.strftime("%Y-%m-%d").tolist(),
            "units": group["units_sold"].astype(int).tolist(),
        }
    return history


def _fit_bundle_core(
    clean: pd.DataFrame,
    sku_to_code: dict[str, int],
    sku_order: list[str],
    best_model: str,
    seed: int,
    residual_std: float,
    interval_scale_low: float = 1.0,
    interval_scale_high: float = 1.0,
    features: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if features is None:
        features = build_training_features(clean, sku_to_code)
    model_key = best_model if best_model in (ML_KEY, LGBM_KEY) else ML_KEY
    fitted = _fit_model(model_key, features, seed=seed)
    metadata = (
        clean.sort_values("date")
        .groupby("sku", as_index=False)
        .agg(product_name=("product_name", "last"), category=("category", "last"))
    )
    meta_by_sku = {
        row["sku"]: {"sku": row["sku"], "product_name": row["product_name"], "category": row["category"]}
        for _, row in metadata.iterrows()
    }
    return {
        "version": 1,
        "best_model": best_model,
        "best_model_label": MODEL_LABELS[best_model],
        "sku_to_code": {sku: int(sku_to_code[sku]) for sku in sku_order},
        "skus": [meta_by_sku[sku] for sku in sku_order],
        "history": _bundle_history(clean, sku_order),
        "feature_columns": list(FEATURE_COLUMNS),
        "training_rows": int(len(features)),
        "last_training_date": clean["date"].max().strftime("%Y-%m-%d"),
        "residual_std": float(residual_std),
        "interval_scale_low": float(interval_scale_low),
        "interval_scale_high": float(interval_scale_high),
        "model": fitted["model"],
        "lower_model": fitted["lower_model"],
        "upper_model": fitted["upper_model"],
    }


def recursive_forecast(
    bundle: dict[str, Any],
    skus: list[str],
    horizon: int = 14,
) -> dict[str, list[dict[str, Any]]]:
    """Forecast 1..horizon days for each SKU.

    Each day's prediction is appended to that SKU's history before the next day's lag
    features are built. Future promotions are assumed to be off because they are not
    confirmed yet; holidays come from the calendar.
    """
    if horizon < 1 or horizon > 90:
        raise ValueError("horizon must be between 1 and 90 days.")
    missing = [sku for sku in skus if sku not in bundle["sku_to_code"]]
    if missing:
        raise KeyError(f"Unknown SKU(s): {', '.join(missing)}")

    sku_to_code = bundle["sku_to_code"]
    feature_columns: list[str] = bundle["feature_columns"]
    histories: dict[str, list[float]] = {
        sku: [float(v) for v in bundle["history"][sku]["units"]] for sku in skus
    }
    last_dates: dict[str, pd.Timestamp] = {
        sku: pd.Timestamp(bundle["history"][sku]["dates"][-1]) for sku in skus
    }
    results: dict[str, list[dict[str, Any]]] = {sku: [] for sku in skus}
    best_model = bundle["best_model"]
    residual_half_width = INTERVAL_Z * float(bundle.get("residual_std", 0.0))
    scale_low = float(bundle.get("interval_scale_low", 1.0))
    scale_high = float(bundle.get("interval_scale_high", 1.0))

    for step in range(1, horizon + 1):
        rows = []
        step_dates: dict[str, pd.Timestamp] = {}
        for sku in skus:
            target_date = last_dates[sku] + pd.Timedelta(days=step)
            step_dates[sku] = target_date
            rows.append(
                future_feature_row(
                    target_date,
                    sku_to_code[sku],
                    histories[sku],
                    is_promo=0,
                )
            )
        features = pd.DataFrame(rows, columns=feature_columns)

        if best_model == BASELINE_KEY:
            point = features["rolling_mean_7"].to_numpy(dtype=float)
            lower = point - residual_half_width
            upper = point + residual_half_width
        else:
            point = np.asarray(bundle["model"].predict(features), dtype=float)
            raw_lower = np.asarray(bundle["lower_model"].predict(features), dtype=float)
            raw_upper = np.asarray(bundle["upper_model"].predict(features), dtype=float)
            lower = np.empty_like(point)
            upper = np.empty_like(point)
            for index in range(len(point)):
                lower[index], upper[index] = _calibrated_bounds(
                    float(point[index]), float(raw_lower[index]), float(raw_upper[index]), scale_low, scale_high
                )

        for index, sku in enumerate(skus):
            predicted = max(0.0, float(point[index]))
            low = max(0.0, float(lower[index]))
            high = max(0.0, float(upper[index]))
            low = min(low, predicted)
            high = max(high, predicted)
            histories[sku].append(predicted)
            results[sku].append(
                {
                    "date": step_dates[sku].strftime("%Y-%m-%d"),
                    "predicted_units": round(predicted, 2),
                    "lower_bound": round(low, 2),
                    "upper_bound": round(high, 2),
                }
            )
    return results


def _build_eval_records(
    clean: pd.DataFrame,
    sku_to_code: dict[str, int],
    sku_order: list[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Rolling-origin backtest on the chronological holdout.

    Two origins are used: 60 days before the end and 30 days before the end. For each
    origin the models only see data up to that origin's cutoff, then forecast 30 days.
    """
    last_date = clean["date"].max()
    origins = [last_date - pd.Timedelta(days=HOLDOUT_DAYS), last_date - pd.Timedelta(days=EVAL_HORIZON)]
    actual_lookup = (
        clean.assign(date_key=clean["date"].dt.strftime("%Y-%m-%d"))
        .set_index(["sku", "date_key"])["units_sold"]
        .to_dict()
    )

    records: list[dict[str, Any]] = []
    for origin_index, cutoff in enumerate(origins, start=1):
        train = clean.loc[clean["date"] <= cutoff].copy()
        if train["date"].nunique() < 60:
            raise DataValidationError(
                "Not enough history for the chronological holdout. "
                f"At least {MIN_HISTORY_DAYS} days per SKU are required."
            )
        train_features = build_training_features(train, sku_to_code)
        core_xgb = _fit_bundle_core(
            train, sku_to_code, sku_order, ML_KEY, seed, residual_std=0.0, features=train_features
        )
        xgb_forecasts = recursive_forecast(core_xgb, sku_order, horizon=EVAL_HORIZON)
        core_lgb = _fit_bundle_core(
            train, sku_to_code, sku_order, LGBM_KEY, seed, residual_std=0.0, features=train_features
        )
        lgb_forecasts = recursive_forecast(core_lgb, sku_order, horizon=EVAL_HORIZON)
        baseline_bundle = dict(core_xgb)
        baseline_bundle["best_model"] = BASELINE_KEY
        baseline_forecasts = recursive_forecast(baseline_bundle, sku_order, horizon=EVAL_HORIZON)

        for sku in sku_order:
            for step_index in range(EVAL_HORIZON):
                xgb_row = xgb_forecasts[sku][step_index]
                lgb_row = lgb_forecasts[sku][step_index]
                base_row = baseline_forecasts[sku][step_index]
                date_key = xgb_row["date"]
                actual = actual_lookup.get((sku, date_key))
                if actual is None:
                    continue
                records.append(
                    {
                        "origin": origin_index,
                        "train_end": cutoff.strftime("%Y-%m-%d"),
                        "target_date": date_key,
                        "step": step_index + 1,
                        "sku": sku,
                        "actual": float(actual),
                        "moving_average": float(base_row["predicted_units"]),
                        "xgboost": float(xgb_row["predicted_units"]),
                        "xgboost_lower": float(xgb_row["lower_bound"]),
                        "xgboost_upper": float(xgb_row["upper_bound"]),
                        "lightgbm": float(lgb_row["predicted_units"]),
                        "lightgbm_lower": float(lgb_row["lower_bound"]),
                        "lightgbm_upper": float(lgb_row["upper_bound"]),
                    }
                )

    if not records:
        raise DataValidationError("The holdout window has no actual sales to evaluate.")
    return records, {"origins": [origin.strftime("%Y-%m-%d") for origin in origins]}


def _summarise_models(
    records: list[dict[str, Any]],
    scales_by_model: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    actual = np.array([row["actual"] for row in records], dtype=float)
    steps = np.array([row["step"] for row in records], dtype=int)
    summaries: dict[str, dict[str, Any]] = {}
    for model_key in MODEL_KEYS:
        predicted = np.array([row[model_key] for row in records], dtype=float)
        overall = compute_metrics(actual, predicted)
        per_horizon = {}
        for horizon in (14, 30):
            mask = steps <= horizon
            per_horizon[f"horizon_{horizon}"] = compute_metrics(actual[mask], predicted[mask])

        coverage: float | None = None
        raw_coverage: float | None = None
        average_width: float | None = None
        if model_key != BASELINE_KEY:
            scales = scales_by_model[model_key]
            raw_lower = np.array([row[f"{model_key}_lower"] for row in records], dtype=float)
            raw_upper = np.array([row[f"{model_key}_upper"] for row in records], dtype=float)
            point = np.array([row[model_key] for row in records], dtype=float)
            calibrated = [
                _calibrated_bounds(
                    float(point[i]), float(raw_lower[i]), float(raw_upper[i]), scales["low"], scales["high"]
                )
                for i in range(len(records))
            ]
            lower = np.array([max(0.0, pair[0]) for pair in calibrated], dtype=float)
            upper = np.array([max(0.0, pair[1]) for pair in calibrated], dtype=float)
            coverage = round(float(np.mean((actual >= lower) & (actual <= upper))), 4)
            raw_coverage = round(
                float(np.mean((actual >= raw_lower) & (actual <= raw_upper))), 4
            )
            average_width = round(float(np.mean(upper - lower)), 3)

        summaries[model_key] = {
            "label": MODEL_LABELS[model_key],
            "description": MODEL_DESCRIPTIONS[model_key],
            **overall,
            "horizon_14": per_horizon["horizon_14"],
            "horizon_30": per_horizon["horizon_30"],
            "coverage_80": coverage,
            "raw_coverage_80": raw_coverage,
            "average_interval_width": average_width,
        }
    return summaries


def _calibrate_interval_scales(records: list[dict[str, Any]], model_key: str) -> dict[str, float]:
    """Find quantile-width scales so the model's raw range reaches about 80% holdout coverage."""
    low_scores: list[float] = []
    high_scores: list[float] = []
    for row in records:
        point = float(row[model_key])
        floor = max(1.0, 0.05 * abs(point))
        low_width = max(point - float(row[f"{model_key}_lower"]), floor)
        high_width = max(float(row[f"{model_key}_upper"]) - point, floor)
        actual_value = float(row["actual"])
        low_scores.append(max(0.0, (point - actual_value) / low_width))
        high_scores.append(max(0.0, (actual_value - point) / high_width))
    scale_low = float(np.clip(np.quantile(low_scores, 0.90, method="higher"), 0.25, 10.0))
    scale_high = float(np.clip(np.quantile(high_scores, 0.90, method="higher"), 0.25, 10.0))
    return {"low": round(scale_low, 4), "high": round(scale_high, 4)}


def run_backtest(
    clean: pd.DataFrame,
    sku_to_code: dict[str, int],
    sku_order: list[str],
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run the chronological rolling-origin comparison and return metrics and raw records."""
    records, split = _build_eval_records(clean, sku_to_code, sku_order, seed)

    # Calibrate each model's raw quantile range on the holdout so two-sided coverage is close to 80%.
    scales_by_model = {
        key: _calibrate_interval_scales(records, key) for key in (ML_KEY, LGBM_KEY)
    }

    models = _summarise_models(records, scales_by_model)
    split["interval_scales"] = scales_by_model
    return models, records, split


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def train_pipeline(
    clean: pd.DataFrame,
    report: dict[str, Any],
    settings: Settings,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare models on a chronological holdout, refit the winner and save artifacts."""
    if clean.empty:
        raise DataValidationError("No cleaned sales rows are available for training.")
    settings.ensure_directories()
    sku_order = sorted(clean["sku"].unique().tolist())
    sku_to_code = {sku: index for index, sku in enumerate(sku_order)}

    models, records, split = run_backtest(clean, sku_to_code, sku_order, seed=seed)
    best_model = min(models, key=lambda key: (models[key]["rmse"], models[key]["mae"]))
    baseline_rmse = float(models[BASELINE_KEY]["rmse"])
    interval_model = best_model if best_model in (ML_KEY, LGBM_KEY) else ML_KEY
    interval_scales = split["interval_scales"][interval_model]

    bundle = _fit_bundle_core(
        clean,
        sku_to_code,
        sku_order,
        best_model,
        seed,
        baseline_rmse,
        interval_scale_low=interval_scales["low"],
        interval_scale_high=interval_scales["high"],
    )
    trained_at = _utc_now()
    bundle["trained_at"] = trained_at
    bundle["seed"] = int(seed)

    metrics: dict[str, Any] = {
        "trained_at": trained_at,
        "best_model": best_model,
        "best_model_label": MODEL_LABELS[best_model],
        "selection_metric": "rmse",
        "selection_note": (
            "The model with the lowest 30-day RMSE on the chronological rolling-origin "
            "holdout is selected, then refit on all cleaned data."
        ),
        "interval_level": 0.80,
        "interval_coverage_80": models[interval_model]["coverage_80"],
        "raw_interval_coverage_80": models[interval_model]["raw_coverage_80"],
        "interval_scales": interval_scales,
        "interval_scales_by_model": split["interval_scales"],
        "interval_note": (
            "Tree models (XGBoost and LightGBM) use 10th/90th quantile bounds calibrated on "
            "the holdout residuals so the 80% range has close to 80% empirical coverage. "
            "The baseline uses +/-1.2816 x RMSE."
        ),
        "models": models,
        "features": list(FEATURE_COLUMNS),
        "split": {
            "strategy": "chronological rolling origin (no shuffling)",
            "holdout_days": HOLDOUT_DAYS,
            "forecast_horizon_days": EVAL_HORIZON,
            "evaluation_origins": split["origins"],
            "train_windows": sorted({row["train_end"] for row in records}),
            "test_start": min(row["target_date"] for row in records),
            "test_end": max(row["target_date"] for row in records),
            "evaluation_rows": len(records),
        },
        "data": {
            "sku_count": report["sku_count"],
            "start_date": report["start_date"],
            "end_date": report["end_date"],
            "raw_rows": report["raw_rows"],
            "clean_rows": report["clean_rows"],
            "days_per_sku": report["days_per_sku"],
            "missing_dates_filled": report["missing_dates_filled"],
            "outliers_capped": report["outliers_capped"],
            "duplicate_rows_merged": report["duplicate_rows_merged"],
            "zero_sales_days": report["zero_sales_days"],
        },
        "data_quality": report,
        "order_cycle_days": DEFAULT_ORDER_CYCLE_DAYS,
        "rolling_mean_window_days": ROLLING_WINDOW_DAYS,
        "training_rows_final": bundle["training_rows"],
    }

    bundle_temp = settings.bundle_path.with_suffix(settings.bundle_path.suffix + ".tmp")
    joblib.dump(bundle, bundle_temp)
    os.replace(bundle_temp, settings.bundle_path)

    _atomic_write_json(settings.metrics_path, metrics)

    clean_temp = settings.clean_sales_path.with_suffix(settings.clean_sales_path.suffix + ".tmp")
    export = clean.copy()
    export["date"] = export["date"].dt.strftime("%Y-%m-%d")
    export.to_csv(clean_temp, index=False)
    os.replace(clean_temp, settings.clean_sales_path)
    return bundle, metrics


def train_from_frame(
    raw: pd.DataFrame,
    settings: Settings,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate, clean and train from a raw sales DataFrame."""
    clean, report = clean_sales(raw)
    return train_pipeline(clean, report, settings, seed=seed)


def train_from_csv(
    csv_path: str | Path,
    settings: Settings,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a raw sales CSV, clean it and train the full pipeline."""
    raw = read_sales_csv(csv_path)
    return train_from_frame(raw, settings, seed=seed)
