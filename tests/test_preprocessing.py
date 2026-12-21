"""Tests for CSV validation, cleaning and feature engineering."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from demandsense.data_generator import generate_sales
from demandsense.preprocessing import (
    FEATURE_COLUMNS,
    DataValidationError,
    build_training_features,
    clean_sales,
    future_feature_row,
    holiday_flags,
    read_sales_csv,
    validate_sales_frame,
)


def test_missing_columns_gives_clear_error():
    raw = pd.DataFrame({"date": ["2026-01-01"], "sku": ["A"]})
    with pytest.raises(DataValidationError) as excinfo:
        validate_sales_frame(raw)
    message = str(excinfo.value)
    assert "Missing required column(s): units_sold" in message
    assert "date, sku, units_sold" in message


def test_bad_date_and_negative_units_are_rejected():
    bad_date = pd.DataFrame({"date": ["not-a-date"], "sku": ["A"], "units_sold": [3]})
    with pytest.raises(DataValidationError) as excinfo:
        validate_sales_frame(bad_date)
    assert "Could not read the date" in str(excinfo.value)

    negative = pd.DataFrame({"date": ["2026-01-01"], "sku": ["A"], "units_sold": [-2]})
    with pytest.raises(DataValidationError) as excinfo:
        validate_sales_frame(negative)
    assert "cannot be negative" in str(excinfo.value)

    bad_units = pd.DataFrame({"date": ["2026-01-01"], "sku": ["A"], "units_sold": ["many"]})
    with pytest.raises(DataValidationError) as excinfo:
        validate_sales_frame(bad_units)
    assert "units_sold must be a number" in str(excinfo.value)


def test_empty_csv_has_helpful_message():
    with pytest.raises(DataValidationError, match="empty"):
        read_sales_csv(b"")
    with pytest.raises(DataValidationError, match="no data rows"):
        read_sales_csv(b"date,sku,units_sold\n")


def test_column_names_are_normalized_and_promotion_parsed():
    raw = pd.DataFrame(
        {
            "Date": ["2026-01-01", "2026-01-02"],
            "SKU": [" abc-1 ", "abc-1"],
            "Units Sold": [4, 6],
            "Promotion": ["true", "0"],
        }
    )
    normalized = validate_sales_frame(raw)
    assert normalized["sku"].tolist() == ["ABC-1", "ABC-1"]
    assert normalized["promotion"].tolist() == [1, 0]
    assert normalized["product_name"].tolist() == ["ABC-1", "ABC-1"]
    assert normalized["category"].tolist() == ["Uncategorized", "Uncategorized"]


def test_short_history_is_rejected_with_sku_detail():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=20, freq="D").strftime("%Y-%m-%d"),
            "sku": ["A"] * 20,
            "units_sold": [5] * 20,
        }
    )
    with pytest.raises(DataValidationError) as excinfo:
        clean_sales(raw, min_history_days=120)
    message = str(excinfo.value)
    assert "A has 20 days" in message
    assert "at least 120 days" in message


def test_cleaning_fills_missing_dates_caps_outliers_and_keeps_zeros():
    sales, _ = generate_sales(start=date(2025, 1, 1), end=date(2025, 5, 20), seed=5)
    two = sales.loc[sales["sku"].isin(["BEV-001", "HHD-003"])].copy()
    two = two.sort_values(["sku", "date"]).reset_index(drop=True)
    target_sku = "BEV-001"
    target_rows = two.index[two["sku"] == target_sku].tolist()
    removed_date = two.loc[target_rows[50], "date"]
    two = two.drop(index=target_rows[50]).reset_index(drop=True)

    # Insert a huge outlier and a genuine zero-sales day for the target SKU.
    outlier_pos = two.index[two["sku"] == target_sku][60]
    two.loc[outlier_pos, "units_sold"] = 9999
    zero_pos = two.index[two["sku"] == target_sku][70]
    two.loc[zero_pos, "units_sold"] = 0

    clean, report = clean_sales(two, min_history_days=120)
    assert report["missing_dates_filled"] >= 1
    assert report["outliers_capped"] >= 1
    assert report["duplicate_rows_merged"] == 0
    assert report["clean_rows"] == 2 * 140

    counts = clean.groupby("sku")["date"].nunique().to_dict()
    assert counts == {"BEV-001": 140, "HHD-003": 140}
    assert removed_date in clean.loc[clean["sku"] == target_sku, "date"].dt.strftime("%Y-%m-%d").tolist()

    target = clean.loc[clean["sku"] == target_sku].sort_values("date")
    assert target["units_sold"].max() < 9999
    assert (target["units_sold"] >= 0).all()
    assert int((target["units_sold"] == 0).sum()) >= 1
    assert int((clean["units_sold"] == 0).sum()) >= report["zero_sales_days"]
    assert report["zero_sales_days"] == int((clean["units_sold"] == 0).sum())


def test_duplicate_sku_date_rows_are_summed():
    rows = []
    for i in range(130):
        day = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        rows.append({"date": day, "sku": "A", "units_sold": 2})
    rows.append({"date": "2026-01-02", "sku": "A", "units_sold": 3})
    clean, report = clean_sales(pd.DataFrame(rows), min_history_days=120)
    assert report["duplicate_rows_merged"] == 1
    assert clean.loc[clean["date"] == pd.Timestamp("2026-01-02"), "units_sold"].iloc[0] == 5


def test_features_use_only_past_values_and_all_columns_exist():
    sales, _ = generate_sales(start=date(2025, 1, 1), end=date(2025, 6, 30), seed=3)
    clean, _ = clean_sales(sales.loc[sales["sku"].isin(["BEV-001", "SNK-001"])], min_history_days=120)
    sku_to_code = {"BEV-001": 0, "SNK-001": 1}
    features = build_training_features(clean, sku_to_code)
    assert not features[FEATURE_COLUMNS + ["units_sold"]].isna().any().any()

    group = clean.loc[clean["sku"] == "BEV-001"].sort_values("date").reset_index(drop=True)
    first = features.loc[features["sku"] == "BEV-001"].iloc[0]
    original_index = 30
    expected_mean_7 = group["units_sold"].iloc[original_index - 7 : original_index].mean()
    expected_mean_30 = group["units_sold"].iloc[original_index - 30 : original_index].mean()
    assert np.isclose(first["rolling_mean_7"], expected_mean_7)
    assert np.isclose(first["rolling_mean_30"], expected_mean_30)
    assert first["lag_1"] == group["units_sold"].iloc[original_index - 1]
    assert first["lag_7"] == group["units_sold"].iloc[original_index - 7]
    assert first["lag_28"] == group["units_sold"].iloc[original_index - 28]

    row = future_feature_row("2026-07-01", 0, group["units_sold"].tolist())
    assert list(row.keys()) == FEATURE_COLUMNS
    assert row["lag_1"] == group["units_sold"].iloc[-1]
    assert row["is_promo"] == 0


def test_holiday_flags_cover_fixed_and_moving_holidays():
    dates = pd.to_datetime(["2026-01-01", "2026-07-04", "2026-11-26", "2026-11-27", "2026-12-25", "2026-03-11"])
    assert holiday_flags(dates).tolist() == [1, 1, 1, 1, 1, 0]
