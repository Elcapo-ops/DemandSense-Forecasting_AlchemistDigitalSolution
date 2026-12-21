"""CSV validation, cleaning and feature engineering for daily SKU sales."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from .config import EPOCH, LAGS, MIN_HISTORY_DAYS

REQUIRED_COLUMNS = ("date", "sku", "units_sold")
OPTIONAL_COLUMNS = ("product_name", "category", "promotion")
CLEAN_COLUMNS = ["date", "sku", "units_sold", "product_name", "category", "promotion"]
FEATURE_COLUMNS = [
    "sku_code",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "is_holiday",
    "is_promo",
    "sin_doy",
    "cos_doy",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_30",
    "rolling_std_7",
    "days_since_epoch",
]
_EPOCH = pd.Timestamp(EPOCH)


class DataValidationError(ValueError):
    """Raised when uploaded or loaded sales data is missing or invalid."""


def _format_rows(positions: list[int] | np.ndarray, limit: int = 5) -> str:
    """Turn zero-based data row positions into CSV line numbers."""
    nums = [str(int(pos) + 2) for pos in list(positions)[:limit]]
    text = ", ".join(nums)
    if len(positions) > limit:
        text += f" and {len(positions) - limit} more"
    return text


def holiday_flags(values: Any) -> np.ndarray:
    """Return 1 for major US retail holidays, else 0. Works for past or future dates."""
    idx = pd.DatetimeIndex(pd.to_datetime(values)).normalize()
    month = idx.month.to_numpy()
    day = idx.day.to_numpy()
    dow = idx.day_of_week.to_numpy()
    flag = (
        ((month == 1) & (day == 1))  # New Year's Day
        | ((month == 2) & (day == 14))  # Valentine's Day
        | ((month == 7) & (day == 4))  # Independence Day
        | ((month == 10) & (day == 31))  # Halloween
        | ((month == 12) & (day >= 24) & (day <= 26))  # Christmas
        | ((month == 12) & (day == 31))  # New Year's Eve
        | ((month == 5) & (dow == 0) & (day >= 25))  # Memorial Day
        | ((month == 9) & (dow == 0) & (day <= 7))  # Labor Day
        | ((month == 11) & (dow == 3) & (day >= 22) & (day <= 28))  # Thanksgiving
        | ((month == 11) & (dow == 4) & (day >= 23) & (day <= 29))  # Black Friday
    )
    return flag.astype(int)


def read_sales_csv(source: str | Path | bytes | bytearray | BinaryIO) -> pd.DataFrame:
    """Read a CSV from a path, bytes or file object and turn parser failures into clear errors."""
    try:
        if isinstance(source, (bytes, bytearray)):
            frame = pd.read_csv(io.BytesIO(bytes(source)))
        elif hasattr(source, "read"):
            frame = pd.read_csv(source)  # type: ignore[arg-type]
        else:
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"Sales file not found: {path}")
            frame = pd.read_csv(path)
    except DataValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(
            "The CSV file is empty. Add a header row and at least one data row."
        ) from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(
            "The CSV file could not be parsed. Check commas, quotes and line breaks. "
            f"Parser detail: {str(exc).splitlines()[0]}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            "The CSV file is not valid UTF-8 text. Save it as a UTF-8 CSV and upload it again."
        ) from exc
    except OSError as exc:
        raise DataValidationError(f"The CSV file could not be read: {exc}") from exc
    if frame.empty:
        raise DataValidationError(
            "The CSV has no data rows. Add at least one row with date, sku and units_sold."
        )
    return frame


def validate_sales_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw sales rows and return a normalized frame, or raise a helpful error."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError(
            "The CSV has no data rows. Add at least one row with date, sku and units_sold."
        )

    original_columns = [str(col) for col in frame.columns]
    clean = frame.copy()
    clean.columns = [str(col).strip().lower().replace(" ", "_") for col in clean.columns]

    duplicates = clean.columns[clean.columns.duplicated()].unique().tolist()
    if duplicates:
        raise DataValidationError(
            f"Duplicate column name(s): {', '.join(duplicates)}. Keep one column for each field."
        )

    missing = [col for col in REQUIRED_COLUMNS if col not in clean.columns]
    if missing:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            "Required columns: date, sku, units_sold. "
            "Optional columns: product_name, category, promotion. "
            f"Found columns: {', '.join(original_columns) or 'none'}."
        )

    blank_by_column: dict[str, np.ndarray] = {}
    for col in REQUIRED_COLUMNS:
        blank = clean[col].isna() | (clean[col].astype(str).str.strip() == "")
        if blank.any():
            blank_by_column[col] = np.flatnonzero(blank.to_numpy())
    if blank_by_column:
        details = "; ".join(
            f"{col} (row {_format_rows(rows)})" for col, rows in blank_by_column.items()
        )
        raise DataValidationError(
            f"Missing required values in: {details}. Fill or remove these rows and upload again."
        )

    parsed_dates = pd.to_datetime(clean["date"], errors="coerce")
    bad_dates = parsed_dates.isna().to_numpy()
    if bad_dates.any():
        samples = [str(v) for v in clean.loc[bad_dates, "date"].drop_duplicates().head(5)]
        raise DataValidationError(
            f"Could not read the date in row {_format_rows(np.flatnonzero(bad_dates))}: "
            f"{', '.join(samples)}. Use YYYY-MM-DD (for example 2026-01-31)."
        )
    clean["date"] = parsed_dates.dt.normalize()

    clean["sku"] = clean["sku"].astype(str).str.strip().str.upper()

    units = pd.to_numeric(clean["units_sold"], errors="coerce")
    bad_units = units.isna().to_numpy()
    if bad_units.any():
        samples = [str(v) for v in clean.loc[bad_units, "units_sold"].drop_duplicates().head(5)]
        raise DataValidationError(
            f"units_sold must be a number. Row {_format_rows(np.flatnonzero(bad_units))} "
            f"has: {', '.join(samples)}."
        )
    non_finite = ~np.isfinite(units.astype(float).to_numpy())
    if non_finite.any():
        raise DataValidationError(
            f"units_sold must be a finite number. Row {_format_rows(np.flatnonzero(non_finite))} "
            "contains an infinite value."
        )
    negative = units.to_numpy() < 0
    if negative.any():
        samples = [str(v) for v in units[negative].head(5)]
        raise DataValidationError(
            f"units_sold cannot be negative. Row {_format_rows(np.flatnonzero(negative))} "
            f"has: {', '.join(samples)}."
        )
    clean["units_sold"] = units.astype(float)

    if "promotion" in clean.columns:
        allowed = {"1", "true", "yes", "y", "t", "0", "false", "no", "n", "f"}

        def parse_promotion(value: Any) -> int | None:
            if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
                return 0
            if isinstance(value, (bool, np.bool_)):
                return int(value)
            if isinstance(value, (int, float, np.number)):
                number = float(value)
                if not np.isfinite(number):
                    return None
                return int(number > 0)
            text = str(value).strip().lower()
            if text in {"", "nan", "none", "null"}:
                return 0
            if text in {"1", "true", "yes", "y", "t"}:
                return 1
            if text in {"0", "false", "no", "n", "f"}:
                return 0
            return None

        parsed = clean["promotion"].map(parse_promotion)
        invalid = parsed.isna().to_numpy()
        if invalid.any():
            samples = [str(v) for v in clean.loc[invalid, "promotion"].drop_duplicates().head(5)]
            raise DataValidationError(
                "promotion must be 0/1 or true/false. "
                f"Row {_format_rows(np.flatnonzero(invalid))} has: {', '.join(samples)} "
                f"(allowed: {', '.join(sorted(allowed))})."
            )
        clean["promotion"] = parsed.astype(int)
    else:
        clean["promotion"] = 0

    if "product_name" not in clean.columns:
        clean["product_name"] = clean["sku"]
    if "category" not in clean.columns:
        clean["category"] = "Uncategorized"

    for col, fallback in (("product_name", None), ("category", "Uncategorized")):
        text = clean[col].map(
            lambda value: None
            if value is None or pd.isna(value) or str(value).strip() == ""
            else str(value).strip()
        )
        if col == "product_name":
            text = text.fillna(clean["sku"])
        else:
            text = text.fillna(fallback)
        clean[col] = text

    return clean[CLEAN_COLUMNS].reset_index(drop=True)


def clean_sales(
    raw: pd.DataFrame,
    min_history_days: int = MIN_HISTORY_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean validated rows: fill missing dates, cap extreme outliers and keep zero-sales days.

    Returns the clean daily panel and a JSON-friendly data-quality report.
    """
    valid = validate_sales_frame(raw)
    raw_rows = len(valid)

    metadata = (
        valid.sort_values("date")
        .groupby("sku", as_index=False)
        .agg(product_name=("product_name", "last"), category=("category", "last"))
    )

    duplicate_rows = int(valid.duplicated(subset=["date", "sku"]).sum())
    grouped = (
        valid.groupby(["date", "sku"], as_index=False)
        .agg(units_sold=("units_sold", "sum"), promotion=("promotion", "max"))
        .sort_values(["sku", "date"])
    )

    parts: list[pd.DataFrame] = []
    missing_dates_filled = 0
    outliers_capped = 0
    for sku, group in grouped.groupby("sku", sort=True):
        series = group.set_index("date")[["units_sold", "promotion"]].sort_index()
        full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
        aligned = series.reindex(full_index)
        missing_mask = aligned["units_sold"].isna()
        missing_dates_filled += int(missing_mask.sum())

        # Missing days are interpolated from neighbours. Real zero-sales days stay zero.
        aligned["units_sold"] = aligned["units_sold"].interpolate(
            method="time", limit_direction="both"
        )
        aligned["promotion"] = aligned["promotion"].fillna(0).astype(int)
        units = aligned["units_sold"].astype(float)

        positive = units[units > 0]
        if len(positive) >= 4:
            q1, q3 = np.percentile(positive.to_numpy(), [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                upper = float(q3 + 3.0 * iqr)
                mask = units > upper
                outliers_capped += int(mask.sum())
                units = units.mask(mask, upper)

        aligned["units_sold"] = np.rint(units.clip(lower=0)).astype(int)
        aligned = aligned.reset_index().rename(columns={"index": "date"})
        aligned["sku"] = sku
        parts.append(aligned[["date", "sku", "units_sold", "promotion"]])

    clean = pd.concat(parts, ignore_index=True)
    clean = clean.merge(metadata, on="sku", how="left")
    clean = clean[CLEAN_COLUMNS].sort_values(["sku", "date"]).reset_index(drop=True)
    clean["units_sold"] = clean["units_sold"].astype(int)

    counts = clean.groupby("sku")["date"].nunique()
    short = counts[counts < min_history_days]
    if len(short) > 0:
        details = ", ".join(f"{sku} has {int(days)} days" for sku, days in short.items())
        raise DataValidationError(
            f"Not enough history for SKU(s): {details}. "
            f"Each SKU needs at least {min_history_days} days of sales to train and test the model. "
            "Add more history or remove the short SKU and upload again."
        )

    report: dict[str, Any] = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(clean)),
        "sku_count": int(clean["sku"].nunique()),
        "duplicate_rows_merged": duplicate_rows,
        "missing_dates_filled": int(missing_dates_filled),
        "outliers_capped": int(outliers_capped),
        "zero_sales_days": int((clean["units_sold"] == 0).sum()),
        "promotion_days": int((clean["promotion"] == 1).sum()),
        "start_date": clean["date"].min().strftime("%Y-%m-%d"),
        "end_date": clean["date"].max().strftime("%Y-%m-%d"),
        "days_per_sku": int(counts.min()),
        "skus": clean["sku"].drop_duplicates().tolist(),
    }
    return clean, report


def _calendar_values(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    doy = dates.day_of_year.to_numpy()
    dow = dates.day_of_week.to_numpy()
    return {
        "day_of_week": dow,
        "month": dates.month.to_numpy(),
        "day_of_year": doy,
        "is_weekend": (dow >= 5).astype(int),
        "is_holiday": holiday_flags(dates),
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "days_since_epoch": (dates.normalize() - _EPOCH).days.to_numpy(),
    }


def build_training_features(clean: pd.DataFrame, sku_to_code: dict[str, int]) -> pd.DataFrame:
    """Build lag, rolling and calendar features per SKU without using future values."""
    parts: list[pd.DataFrame] = []
    for sku, group in clean.groupby("sku", sort=False):
        data = group.sort_values("date").reset_index(drop=True).copy()
        dates = pd.DatetimeIndex(data["date"])
        calendar = _calendar_values(dates)
        for name, values in calendar.items():
            data[name] = values
        data["sku_code"] = int(sku_to_code[sku])
        sales = data["units_sold"].astype(float)
        for lag in LAGS:
            data[f"lag_{lag}"] = sales.shift(lag)
        shifted = sales.shift(1)
        data["rolling_mean_7"] = shifted.rolling(7, min_periods=7).mean()
        data["rolling_mean_30"] = shifted.rolling(30, min_periods=30).mean()
        data["rolling_std_7"] = shifted.rolling(7, min_periods=7).std().fillna(0.0)
        data["is_promo"] = data["promotion"].astype(int)
        parts.append(data)

    features = pd.concat(parts, ignore_index=True)
    features = features.dropna(subset=FEATURE_COLUMNS + ["units_sold"]).reset_index(drop=True)
    return features


def future_feature_row(
    date: pd.Timestamp | str,
    sku_code: int,
    history: list[float] | np.ndarray,
    is_promo: int = 0,
) -> dict[str, float | int]:
    """Build one feature row for a future day from sales known up to the day before."""
    values = np.asarray(history, dtype=float)
    if len(values) < 30:
        raise ValueError("At least 30 days of history are required to build lag features.")
    ts = pd.Timestamp(date).normalize()
    calendar = _calendar_values(pd.DatetimeIndex([ts]))
    values_by_name: dict[str, float | int] = {"sku_code": int(sku_code)}
    for name, arr in calendar.items():
        values_by_name[name] = float(arr[0]) if name in {"sin_doy", "cos_doy"} else int(arr[0])
    values_by_name["is_promo"] = int(is_promo)
    for lag in LAGS:
        values_by_name[f"lag_{lag}"] = float(values[-lag])
    values_by_name["rolling_mean_7"] = float(values[-7:].mean())
    values_by_name["rolling_mean_30"] = float(values[-30:].mean())
    values_by_name["rolling_std_7"] = float(values[-7:].std(ddof=1))
    return {column: values_by_name[column] for column in FEATURE_COLUMNS}
