# DemandSense

**Retail multi-SKU demand forecasting and stockout alert system.**  
DemandSense turns daily sales history into 14- or 30-day SKU forecasts, then turns those forecasts into reorder points, recommended order quantities, and prioritized stockout alerts.

Built with **Python, XGBoost, LightGBM, FastAPI, and Streamlit**.

![Forecast Explorer: past sales and 14-day forecast with 80% range](docs/screenshots/forecast.png)

![Stockout risk report: prioritized reorder table, adjustment form, and status rules](docs/screenshots/alerts.png)

![Model Performance: three-model comparison and 14/30-day errors](docs/screenshots/performance.png)

**System guide (PDF):** [docs/DemandSense_System_Guide.pdf](docs/DemandSense_System_Guide.pdf) explains every legend, how the system works, what the model is, how it is trained, and how to read the results.

---

## Live demo

- **Dashboard (Streamlit Community Cloud):** <https://demandsense-forecastingalchemistdigitalsolution-rqkjn5wbfxsahi.streamlit.app/>
- **API (Render):** <https://demandsense-forecasting.onrender.com/>

The free API sleeps after 15 minutes with no traffic. If the dashboard cannot reach the API, open the API link first and wait about 30 seconds for it to wake up. Then refresh the dashboard.

Render's free disk is temporary. Uploaded sales files, new models, and stock edits made in the dashboard are lost when the API restarts, redeploys, or wakes from sleep. On a fresh start the API loads the committed demo model and seeds stock from `data/inventory.seed.csv`, so alerts and forecasts work without an upload.

---

## Quick start

Tested on Python 3.14.5, pandas 3.1.1, xgboost 3.4.1, lightgbm 4.7.0, FastAPI 0.168.3, and Streamlit 1.68.0.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows Git Bash / macOS / Linux:
source .venv/Scripts/activate    # or: source .venv/bin/activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Generate the synthetic data (15 SKUs) and train/compare models
python scripts/generate_data.py
python scripts/train.py

# 4. Start the API (terminal 1)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# 5. Start the dashboard (terminal 2)
python -m streamlit run dashboard/app.py --server.port 8501
```

Open:

| Address | What it is |
|---|---|
| <http://127.0.0.1:8501> | Streamlit dashboard |
| <http://127.0.0.1:8000/docs> | Swagger UI (OpenAPI) |
| <http://127.0.0.1:8000/redoc> | ReDoc API reference |
| <http://127.0.0.1:8000/health> | API and model health |

`generate_data.py` keeps existing files unless you pass `--force`. `train.py` reads `data/raw/sales.csv` and writes `artifacts/model_bundle.joblib` and `artifacts/metrics.json`. These files are regenerated locally and are gitignored, except for the small demo model, metrics, cleaned sales and inventory seed shipped so the hosted demo works right after a deploy.

---

## What is included

- **Synthetic retail data generator** for 15 SKUs across 6 categories and 712 days (10,551 raw rows), with trend, weekly and yearly seasonality, promotions, US retail holidays, zero-sales days, bulk-order spikes, and missing dates.
- **Validated data pipeline**: missing columns, bad dates, bad numbers, negative sales, and short history return clear errors with row numbers. Cleaning fills missing dates, preserves real zero-sales days, merges duplicates, and caps extreme outliers.
- **Three forecast models compared on a chronological rolling-origin holdout**: a 7-day moving-average baseline, a global XGBoost model, and a global LightGBM model with lag, rolling, and calendar features. The winner is picked by RMSE and refit on all cleaned data.
- **80% prediction ranges** from 10th/90th quantile models (XGBoost and LightGBM), calibrated on holdout residuals.
- **Reorder engine** using on-hand stock, supplier lead time, safety-stock days, and a 14-day order cycle. Every SKU gets **Critical Stockout Risk**, **Low Stock (Order Soon)**, or **Healthy Stock**, plus estimated days until stockout.
- **FastAPI backend** with Swagger docs, request validation, typed responses, and helpful error messages.
- **Streamlit dashboard** with four pages: Stockout Alerts, Forecast Explorer, Upload & Retrain, and Model Performance.

### Architecture

```mermaid
flowchart LR
    A[Sales CSV<br/>synthetic or uploaded] --> B[Validation & cleaning]
    B --> C[Feature engineering]
    C --> D[Chronological rolling-origin backtest]
    D --> E[7-day moving average baseline]
    D --> F[XGBoost + LightGBM<br/>+ quantile ranges]
    E --> G[Pick lowest RMSE<br/>refit on all cleaned data]
    F --> G
    G --> H[(model_bundle.joblib<br/>metrics.json)]
    J[(inventory.csv)] --> I[FastAPI service]
    H --> I
    I --> K[Streamlit dashboard]
    I --> L[Swagger /docs]
```

---

## Dataset

No Kaggle download is required. `scripts/generate_data.py` creates realistic daily sales for 15 SKUs from **2025-01-01 to 2026-12-13** with random seed `42`.

| Category | SKUs |
|---|---|
| Beverages | Sparkling Water 500ml, Cold Brew Coffee 250ml, Energy Drink 330ml, Herbal Tea Box |
| Snacks | Sea Salt Chips 150g, Dark Chocolate Bar, Trail Mix 200g |
| Pantry | Whole Wheat Pasta 500g, Instant Noodle Cup |
| Household | Dish Soap 750ml, Paper Towels 2-pack, AA Batteries 4-pack |
| Personal Care | Daily Shampoo 400ml, Toothpaste 100ml |
| Wellness | Vitamin C Tablets |

Generate with different dates or seed if you want to experiment:

```bash
python scripts/generate_data.py --start 2025-01-01 --end 2026-12-13 --seed 42 --force
```

### CSV format for upload or your own data

| Column | Required | Rule |
|---|---|---|
| `date` | Yes | Any date pandas can parse; `YYYY-MM-DD` is best. |
| `sku` | Yes | Product code. Trimmed and uppercased. |
| `units_sold` | Yes | Number, zero or more. Rounded to whole units. |
| `product_name` | No | Display name. Defaults to the SKU. |
| `category` | No | Defaults to `Uncategorized`. |
| `promotion` | No | `0`/`1` or `true`/`false`. Defaults to `0`. |

Column names are trimmed, lowercased, and spaces become underscores (`Units Sold` → `units_sold`).

**Upload requirements:** UTF-8 CSV, maximum 10 MB, at least **120 days of history for every SKU**. A single SKU is accepted. Forecasts start the day after the latest sale date.

To use a real Kaggle dataset, reshape it into these columns and upload it from the dashboard or replace `data/raw/sales.csv` before running `python scripts/train.py`.

---

## Pipeline and modeling

### 1. Validation and cleaning

`demandsense/preprocessing.py` performs these checks before any model runs:

- Missing required columns, empty files, and unparsable CSVs.
- Blank required values, invalid dates, non-numeric or negative `units_sold`, and invalid promotion flags. Errors include CSV line numbers and example values.
- Too little history per SKU (minimum 120 days after filling gaps).
- Duplicate SKU-date rows are summed.
- Missing dates inside each SKU's date range are filled by time interpolation. **Real zero-sales days stay zero.**
- Extreme positive outliers above `Q3 + 3 × IQR` (per SKU, computed on positive sales) are capped. Spikes are flagged in the data-quality report.

Data profile for the bundled run:

| Metric | Value |
|---|---:|
| SKUs | 15 |
| Days per SKU | 712 |
| Raw rows → cleaned daily rows | 10,551 → 10,680 |
| Missing dates filled | 129 |
| Extreme outliers capped | 34 |
| Duplicate rows merged | 0 |
| Real zero-sales days kept | 126 |

### 2. Features

Built per SKU from earlier days only, so there is no future leakage:

- **Calendar:** `day_of_week`, `month`, `day_of_year`, `is_weekend`, `is_holiday`, `sin_doy`, `cos_doy`
- **Promotion:** `is_promo`
- **Lags:** `lag_1`, `lag_7`, `lag_14`, `lag_28`
- **Rolling statistics of prior days:** `rolling_mean_7`, `rolling_mean_30`, `rolling_std_7`
- **Product and time:** `sku_code`, `days_since_epoch`

Holidays are fixed/moving US retail dates (New Year, Valentine's, Memorial Day, Independence Day, Labor Day, Halloween, Thanksgiving, Black Friday, Christmas, New Year's Eve). The calendar works for future dates.

### 3. Chronological comparison (no shuffling)

The last **60 days** are held out: **2026-10-15 to 2026-12-13**. Two rolling origins are used:

| Origin | Training data ends | Forecast window |
|---|---|---|
| 1 | 2026-10-14 | 2026-10-15 to 2026-11-13 |
| 2 | 2026-11-13 | 2026-11-14 to 2026-12-13 |

At each origin, each model sees **only data up to that cutoff**, then produces a recursive 30-day forecast. That gives 15 SKUs × 30 days × 2 origins = **900 forecast points**.

- **Baseline — 7-day moving average:** every future day is the mean of the previous 7 days.
- **ML — XGBoost:** one global gradient-boosted tree model across all SKUs (`n_estimators=300` for the point model and `200` for each quantile model, `learning_rate=0.05`, `max_depth=6`, `subsample=0.9`, `colsample_bytree=0.9`, `hist` tree method, seed 42). Each day's prediction is appended to the SKU history before building the next day's features.
- **ML — LightGBM:** one global gradient-boosted tree model across all SKUs (`n_estimators=300` for the point model and `200` for each quantile model, `learning_rate=0.05`, `max_depth=6`, `min_child_samples=3`, `subsample=0.9`, `colsample_bytree=0.9`, seed 42). It uses the same features and recursive forecast loop.
- **Selection rule:** lowest 30-day RMSE. The winner is refit on all cleaned data before artifacts are saved.

### 4. Holdout results

Metrics below use the 30-day forecast windows across both origins. Lower is better.

| Model | MAE (units/day) | RMSE (units/day) | MAPE | 80% range coverage |
|---|---:|---:|---:|---:|
| 7-day moving average (baseline) | 4.752 | 6.620 | 16.58% | — |
| **XGBoost with lag and calendar features** | **4.169** | **5.710** | **15.41%** | **80.1%** |
| LightGBM with lag and calendar features | 4.221 | 5.814 | 15.40% | 80.1% |

XGBoost wins on 30-day RMSE (5.710), ahead of LightGBM (5.814) and the baseline (6.620). LightGBM has a slightly lower MAPE than XGBoost (15.40% vs 15.41%). At the 14-day horizon, XGBoost is best: RMSE 5.024, then LightGBM 5.092, then the baseline 5.927.

**Metric definitions**

- **MAE:** mean absolute error in units per day.
- **RMSE:** square root of mean squared error in units per day.
- **MAPE:** mean absolute percentage error, computed on days with positive actual sales. Percentage error is undefined when actual sales are zero; zero-sales days still count in MAE and RMSE.

**Prediction ranges**

- XGBoost trains lower/upper quantile models at the 10th and 90th percentiles. Raw holdout coverage was 80.1%, so widths are calibrated on the holdout residuals (low scale 0.9892, high scale 1.0401), giving **80.1% empirical coverage** with an average width of 11.35 units.
- LightGBM trains the same 10th/90th quantile models. Raw holdout coverage was 71.0%; calibration uses low scale 1.2116 and high scale 1.2632, giving **80.1% empirical coverage** with an average width of 11.83 units.
- The baseline, if selected, uses `forecast ± 1.2816 × RMSE`.

### 5. Future forecasts

`recursive_forecast()` produces 14 or 30 daily values per SKU with `predicted_units`, `lower_bound`, and `upper_bound`.

- Future **promotions are assumed to be 0** because they are not confirmed yet. To plan a known promotion, add it to the sales history as it happens or extend the feature builder with a promotion calendar.
- Future **holidays come from the calendar**.
- Predictions are clipped at zero and rounded to 2 decimals; ranges are clipped to zero and ordered so `lower ≤ predicted ≤ upper`.
- Short-horizon predictions reuse the same first days whether you ask for 14 or 30 days.

---

## Reorder point and stockout alerts

Inventory inputs are stored per SKU in `data/inventory.csv`:

- `current_stock` — units on hand
- `lead_time_days` — days until a supplier order arrives
- `safety_stock_days` — safety buffer measured in days of forecast demand

Let `D(n)` be the sum of forecast units over the next `n` days. If `n` is longer than the forecast horizon, the remaining days use the average of the last 14 forecast days.

```text
lead_time_demand        = D(lead_time_days)
average_lead_daily      = lead_time_demand / lead_time_days   (or tail average if lead time is 0)
safety_stock_units      = safety_stock_days × average_lead_daily
reorder_point           = ceil(lead_time_demand + safety_stock_units)
order_up_to             = ceil(D(lead_time_days + 14) + safety_stock_units)
recommended_order_qty   = 0                                      if healthy
                          order_up_to − current_stock            if low or critical (never below 0)
```

The **14-day order cycle** is the review period covered by one replenishment order. It is the `DEFAULT_ORDER_CYCLE_DAYS` setting in `demandsense/config.py`.

### Status rules

| Status | Rule | Meaning |
|---|---|---|
| **Critical Stockout Risk** | Stock runs out within the lead time (`days_until_stockout ≤ lead_time_days`), **or** on-hand stock is at/below the safety buffer, **or** stock is 0 | Place an order now; if stock runs out before delivery, expedite or use a backup supplier. |
| **Low Stock (Order Soon)** | Not critical, and on-hand stock is at/below the reorder point | Place the order soon. |
| **Healthy Stock** | On-hand stock is above the reorder point | No order today. |

`days_until_stockout` walks through daily forecast demand against on-hand stock and returns a fractional day when stock runs out mid-day. If stock lasts past the horizon, the remaining cover is extrapolated at the last-14-day forecast average. `estimated_stockout_date` is the forecast start date plus the floored days until stockout.

### Example from the bundled run

Sparkling Water 500ml (`BEV-001`) with 14-day horizon, on-hand stock **95**, lead time **5 days**, safety stock **6 days**:

- Forecast average: **39.4 units/day**
- Lead-time demand: **197 units**; safety stock: **236 units**
- Reorder point: **434 units**; order-up-to level: **986 units**
- Stock cover: **2.5 days** → **Critical Stockout Risk**
- Recommended order: **891 units** (covers lead time + 14-day cycle + safety stock, minus 95 on hand)

The current demo inventory shows all three statuses: **4 critical, 3 low, 8 healthy**, with **3,845 units** recommended across 7 orders as of 2026-12-13.

---

## API reference

Base URL (local): `http://127.0.0.1:8000`. Live API: `https://demandsense-forecasting.onrender.com`. Interactive docs: `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | API and model readiness |
| `GET` | `/api/v1/products` | All SKUs with 30-day sales summary, stock status, and days to stockout |
| `GET` | `/api/v1/products/{sku}/history?days=90` | Cleaned daily sales for one SKU (`days`: 7–365) |
| `GET` | `/api/v1/products/{sku}/forecast?horizon=14` | Forecast for 14 or 30 days, 80% range, history, and reorder guidance |
| `GET` | `/api/v1/alerts/stockout?horizon=14` | Prioritized stockout risk report for every SKU |
| `GET` | `/api/v1/inventory` | Saved stock, lead time, and safety-stock settings |
| `PUT` | `/api/v1/inventory/{sku}` | Update stock settings and get the recalculated decision |
| `POST` | `/api/v1/sales/upload` | Validate and clean a sales CSV, then start background retraining (returns `202`; poll the training endpoint) |
| `POST` | `/api/v1/models/retrain` | Start background retraining from the saved `data/raw/sales.csv` (returns `202`) |
| `GET` | `/api/v1/models/training` | State of the current or last training job (`idle`, `running`, `succeeded`, `failed`), with the upload summary when done |
| `GET` | `/api/v1/models/comparison` | Model metrics, split details, feature list, and data profile |

### Examples

```bash
curl "http://127.0.0.1:8000/api/v1/products"

curl "http://127.0.0.1:8000/api/v1/products/BEV-001/forecast?horizon=14"

curl "http://127.0.0.1:8000/api/v1/alerts/stockout?horizon=14"

curl -X PUT "http://127.0.0.1:8000/api/v1/inventory/BEV-001" \
  -H "Content-Type: application/json" \
  -d '{"current_stock": 400, "lead_time_days": 5, "safety_stock_days": 3}'

curl -X POST "http://127.0.0.1:8000/api/v1/sales/upload" \
  -F "file=@data/raw/sales.csv"

# Check the background training job (repeat until state is succeeded or failed)
curl "http://127.0.0.1:8000/api/v1/models/training"
```

Training runs in a background thread. The old model keeps serving forecasts and alerts while a job runs, and the new model replaces it only when training succeeds.

### Error handling

Errors return JSON with a readable `detail` and a machine code:

```json
{
  "detail": "Missing required column(s): units_sold. Required columns: date, sku, units_sold. Optional columns: product_name, category, promotion. Found columns: date, sku.",
  "error": "data_validation_error"
}
```

| HTTP status | When |
|---|---|
| `404` | Unknown SKU; detail lists available SKUs |
| `409` | A training job is already running; wait for it to finish |
| `422` | Invalid query/body values, wrong file type, empty/invalid CSV, not enough history, or a missing column |
| `503` | Model is not trained or artifacts cannot be loaded |
| `500` | Unexpected service failure or unreadable local inventory file |

A rejected upload never replaces the saved sales file or the active model.

---

## Dashboard

The Streamlit dashboard calls the FastAPI service at `DEMANDSENSE_API_URL` (default `http://127.0.0.1:8000`).

The interface uses a three-colour palette: Emerald `#10B981` (primary), Navy `#0B1F2A` (secondary), and Orange `#F97316` (third). Other values are tints, shades, or alpha of these three, plus white and black.

| Page | What a store manager can do |
|---|---|
| **Stockout Alerts** | See priority counts, filter by status, review all SKUs with stock cover bars, on-hand stock, reorder point, order quantity, and lead time. Adjust a product's stock, lead time, or safety days and see alerts update immediately. |
| **Forecast Explorer** | Pick any product and a 14- or 30-day horizon. Compare past sales with forecast demand and the 80% range, see demand and reorder metrics, and update inventory settings. |
| **Upload & Retrain** | Download a CSV template, preview and upload a sales CSV, validate/retrain, and view a data-quality summary. Training runs in the background, so the dashboard shows job progress and the old model keeps serving results until the new model is ready. New SKUs start with 0 stock, 7-day lead time, and 3 safety days until updated. |
| **Model Performance** | Compare MAE, RMSE, MAPE, and range coverage across all models, see 14-day and 30-day RMSE/MAE per model, and inspect the chronological backtest, data profile, and feature set. |

Direct links: the three screenshots at the top of this README show Stockout Alerts, Forecast Explorer, and Model Performance from the running app.

---

## Project structure

```text
Stock_forecast/
├── api/
│   └── main.py                  # FastAPI app, schemas, routes, error handlers
├── dashboard/
│   └── app.py                   # Streamlit dashboard
├── demandsense/
│   ├── config.py                # Settings and constants
│   ├── data_generator.py        # Synthetic 15-SKU data generator
│   ├── preprocessing.py         # CSV validation, cleaning, features
│   ├── forecasting.py           # Backtest, XGBoost/LightGBM quantile models, recursive forecasts
│   ├── inventory.py             # Reorder point, order quantity, statuses, inventory CSV
│   └── service.py               # Shared service used by API routes
├── scripts/
│   ├── generate_data.py         # Write data/raw/sales.csv and data/inventory.csv
│   └── train.py                 # Compare models, save artifacts, print metrics
├── tests/                       # pytest suite (33 tests)
├── docs/screenshots/            # forecast.png, alerts.png and performance.png
├── data/                        # inventory.seed.csv is committed; raw/sales.csv and inventory.csv are generated (gitignored)
├── artifacts/                   # Demo model, metrics and clean sales are committed; other files are gitignored
├── .streamlit/config.toml       # Dashboard theme and upload limit
├── .env.example                 # Configuration template (no secrets)
├── .gitignore
├── requirements.txt
└── README.md
```

Generated files:

- `artifacts/model_bundle.joblib` — final selected model (XGBoost or LightGBM) point model, lower/upper quantile models, SKU metadata, cleaned history, interval scales, and feature list.
- `artifacts/metrics.json` — comparison metrics, split details, interval coverage, and data profile.
- `artifacts/clean_sales.csv` — cleaned daily panel for inspection.
- `data/raw/sales.csv` — raw input rows (synthetic or last uploaded CSV).
- `data/inventory.csv` — per-SKU stock, lead time, safety days, and update timestamp (created at runtime).
- `data/inventory.seed.csv` — committed demo stock settings. When `data/inventory.csv` does not exist yet (fresh deploy), the service copies these values instead of starting every SKU at zero stock.

---

## Reproducibility and retraining

**Full rebuild from scratch:**

```bash
python scripts/generate_data.py --force
python scripts/train.py
```

The synthetic generator, XGBoost and LightGBM all use seed `42`, so metrics should match the tables above.

**Train from your own CSV without the dashboard:**

```bash
python scripts/train.py --csv path/to/your_sales.csv
```

**Retrain from the API** after the saved sales file changes on disk:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/models/retrain"
curl "http://127.0.0.1:8000/api/v1/models/training"
```

**Tests:**

```bash
python -m pytest -q
```

The suite covers CSV validation errors, cleaning behavior, leakage-safe features, reorder logic and status boundaries, chronological backtesting, forecast shape/bounds, artifact writing, API routes, error responses, inventory updates, upload validation, and a full upload-and-retrain cycle on an isolated temporary service.

---

## Configuration and secret hygiene

Copy `.env.example` to `.env` only if you need non-default paths or URLs. The app reads standard environment variables; it does not commit or require any secret.

| Variable | Default | Used by |
|---|---|---|
| `DEMANDSENSE_API_URL` | `http://127.0.0.1:8000` | Dashboard |
| `DEMANDSENSE_DATA_DIR` | `./data` | Scripts, API |
| `DEMANDSENSE_ARTIFACTS_DIR` | `./artifacts` | Scripts, API |
| `DEMANDSENSE_N_JOBS` | `1` on Render, up to `4` elsewhere | Scripts, API (trees training threads) |

`.gitignore` excludes `.env`, `.env.*` (except `.env.example`), raw data CSV files, `artifacts/`, joblib models, logs, virtual environments, and caches. The project uses no private API keys.

---

## Limitations and notes

- The bundled dataset is **synthetic**. It is designed to exercise cleaning, seasonality, promotions, holidays, and stockout logic; it is not a real store's sales history.
- Forecasts assume **no unconfirmed future promotions**. A known promotion calendar would improve promotional SKU accuracy.
- Sales history is treated as true demand. If a product was stocked out in the past, recorded sales understate demand; a real deployment should flag or censor stockout days.
- Lead time is a fixed input per SKU. Supplier variability and minimum order quantities are not modeled.
- The 80% range is calibrated on the 60-day holdout. Coverage on a different time period or on very different products may differ.
- The API holds the model and inventory settings in one process with a lock, which is suitable for a single local or small-team deployment. A multi-instance production setup should move inventory and uploads to a shared database or object store.
- The dashboard keeps `DEMANDSENSE_API_URL` fixed at startup. Restart Streamlit after changing it.
