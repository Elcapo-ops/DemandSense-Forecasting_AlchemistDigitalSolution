"""DemandSense FastAPI application: forecasting, stockout alerts and data uploads."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from demandsense import __version__
from demandsense.config import (
    DEFAULT_HORIZON,
    HISTORY_DISPLAY_DAYS,
    SUPPORTED_HORIZONS,
    UPLOAD_MAX_BYTES,
    Settings,
)
from demandsense.inventory import InventoryDataError
from demandsense.preprocessing import DataValidationError
from demandsense.service import (
    ForecastService,
    InvalidInputError,
    ModelNotReadyError,
    SKUNotFoundError,
    ServiceError,
    TrainingInProgressError,
)

Horizon = Literal["14", "30"]
Status = Literal["critical", "low", "healthy"]


# --------------------------------------------------------------------------- schemas
class ErrorResponse(BaseModel):
    detail: str = Field(description="Human-readable explanation of the error.")
    error: str | None = Field(default=None, description="Machine-readable error code.")


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_ready: bool
    best_model: str | None = None
    trained_at: str | None = None
    sku_count: int | None = None
    detail: str | None = None


class ProductSummary(BaseModel):
    sku: str = Field(examples=["BEV-001"])
    product_name: str = Field(examples=["Sparkling Water 500ml"])
    category: str = Field(examples=["Beverages"])
    latest_date: str
    days_of_history: int
    total_units: int
    units_last_30_days: int
    avg_daily_units_30d: float
    change_vs_previous_30d_pct: float | None = Field(
        description="Change in average daily sales versus the previous 30 days. Null if the previous period had zero sales."
    )
    status: str
    status_code: Status
    days_until_stockout: float
    current_stock: int


class ProductListResponse(BaseModel):
    count: int
    products: list[ProductSummary]


class HistoryPoint(BaseModel):
    date: str
    units_sold: int


class HistorySummary(BaseModel):
    start_date: str
    end_date: str
    days_of_history: int
    total_units: int
    average_daily_units: float
    latest_7_day_average: float
    latest_30_day_average: float


class HistoryResponse(BaseModel):
    sku: str
    product_name: str
    category: str
    days_returned: int
    points: list[HistoryPoint]
    summary: HistorySummary


class ForecastPoint(BaseModel):
    date: str
    predicted_units: float
    lower_bound: float = Field(description="Lower edge of the 80% prediction range.")
    upper_bound: float = Field(description="Upper edge of the 80% prediction range.")


class Decision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    current_stock: int
    lead_time_days: int
    safety_stock_days: int
    order_cycle_days: int = Field(description="Days of demand covered by one replenishment order.")
    lead_time_demand: float = Field(description="Forecast units sold during the supplier lead time.")
    safety_stock_units: float = Field(description="Buffer stock in units: safety days x average lead-time demand.")
    reorder_point: int = Field(description="Order when on-hand stock is at or below this level.")
    order_up_to: int = Field(description="Target stock after an order arrives: lead time + order cycle + safety stock.")
    recommended_order_quantity: int = Field(description="Units to order now; zero when stock is healthy.")
    days_until_stockout: float = Field(description="Estimated days until on-hand stock reaches zero.")
    stockout_within_lead_time: bool
    estimated_stockout_date: str
    status: str
    status_code: Status


class ForecastSummary(BaseModel):
    forecast_total_units: float
    forecast_avg_daily: float
    forecast_first_7_days: float
    forecast_first_14_days: float
    history_avg_daily_30d: float


class ForecastResponse(BaseModel):
    sku: str
    product_name: str
    category: str
    as_of: str = Field(description="Last date with actual sales.")
    history_days: int
    horizon_days: int
    model_used: str
    model_label: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    inventory: Decision
    summary: ForecastSummary


class AlertItem(Decision):
    sku: str
    product_name: str
    category: str
    forecast_avg_daily: float
    forecast_total_units: float
    forecast_period_days: int
    updated_at: str


class AlertSummary(BaseModel):
    total_skus: int
    critical: int
    low: int
    healthy: int
    needs_reorder: int
    total_recommended_units: int


class AlertReport(BaseModel):
    generated_for_date: str
    horizon_days: int
    order_cycle_days: int
    summary: AlertSummary
    alerts: list[AlertItem]


class InventoryRecord(BaseModel):
    sku: str
    product_name: str
    current_stock: int
    lead_time_days: int
    safety_stock_days: int
    updated_at: str


class InventoryListResponse(BaseModel):
    count: int
    inventory: list[InventoryRecord]


class InventoryUpdate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"current_stock": 120, "lead_time_days": 5, "safety_stock_days": 3}
        }
    )

    current_stock: int = Field(..., ge=0, le=10_000_000, strict=True, description="Units currently on hand.")
    lead_time_days: int = Field(..., ge=0, le=60, strict=True, description="Days until a new supplier order arrives.")
    safety_stock_days: int = Field(..., ge=0, le=60, strict=True, description="Buffer stock measured in days of demand.")


class ErrorMetrics(BaseModel):
    mae: float = Field(description="Mean Absolute Error in units per day.")
    rmse: float = Field(description="Root Mean Squared Error in units per day.")
    mape: float = Field(description="Mean Absolute Percentage Error on days with positive actual sales. Zero-sales days are excluded because percentage error is undefined on a zero base.")


class ModelMetrics(ErrorMetrics):
    label: str
    description: str
    horizon_14: ErrorMetrics
    horizon_30: ErrorMetrics
    coverage_80: float | None = Field(default=None, description="Share of holdout actuals inside the calibrated 80% range.")
    raw_coverage_80: float | None = Field(default=None, description="Holdout coverage of the raw quantile range before calibration (ML model only).")
    average_interval_width: float | None = None


class SplitInfo(BaseModel):
    strategy: str
    holdout_days: int
    forecast_horizon_days: int
    evaluation_origins: list[str]
    train_windows: list[str]
    test_start: str
    test_end: str
    evaluation_rows: int


class DataProfile(BaseModel):
    sku_count: int
    start_date: str
    end_date: str
    raw_rows: int
    clean_rows: int
    days_per_sku: int
    missing_dates_filled: int
    outliers_capped: int
    duplicate_rows_merged: int
    zero_sales_days: int


class ComparisonResponse(BaseModel):
    trained_at: str
    best_model: str
    best_model_label: str
    selection_metric: str
    selection_note: str
    interval_level: float
    interval_coverage_80: float | None
    raw_interval_coverage_80: float | None
    interval_scales: dict[str, float]
    interval_scales_by_model: dict[str, dict[str, float]] | None = None
    interval_note: str
    models: dict[str, ModelMetrics]
    features: list[str]
    split: SplitInfo
    data: DataProfile
    data_quality: dict[str, Any]
    order_cycle_days: int
    rolling_mean_window_days: int
    training_rows_final: int


class DataOperationResponse(BaseModel):
    message: str
    rows_received: int
    rows_cleaned: int
    sku_count: int
    start_date: str
    end_date: str
    data_quality: dict[str, Any]
    best_model: str
    best_model_label: str
    model_trained_at: str
    metrics: dict[str, ModelMetrics]


class TrainingStatusResponse(BaseModel):
    state: Literal["idle", "running", "succeeded", "failed"] = Field(
        description="State of the background training job."
    )
    message: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: DataOperationResponse | None = Field(
        default=None, description="Upload/retrain summary when the job succeeded."
    )


# --------------------------------------------------------------------------- app factory
def create_app(service: ForecastService | None = None) -> FastAPI:
    """Create the FastAPI app. Tests can pass a ForecastService with temporary folders."""
    app = FastAPI(
        title="DemandSense API",
        version=__version__,
        description=(
            "Retail multi-SKU demand forecasting and stockout alerts.\n\n"
            "**Typical flow:** list products -> get a 14/30-day forecast -> review the stockout "
            "alert report -> update stock settings -> upload new sales and retrain.\n\n"
            "The bundled data is synthetic. Forecasts assume no unconfirmed future promotions; "
            "holidays come from the calendar. Prediction ranges are 80% intervals."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_tags=[
            {"name": "System", "description": "Health and API information."},
            {"name": "Products", "description": "SKU list, historical sales and forecasts."},
            {"name": "Alerts", "description": "Prioritized stockout risk and reorder plan."},
            {"name": "Inventory", "description": "On-hand stock, lead time and safety stock settings."},
            {"name": "Models", "description": "Model comparison, retraining and metrics."},
            {"name": "Data", "description": "Sales CSV upload and validation."},
        ],
    )
    app.state.service = service or ForecastService(Settings.from_env())

    allow_origins = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "https://demandsense-forecasting.onrender.com",
        "https://demandsense-forecastingalchemistdigitalsolution-rqkjn5wbfxsahi.streamlit.app",
        # Add your Streamlit Community Cloud URL here, e.g.:
        # "https://your-app-name.streamlit.app",
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service(request: Request) -> ForecastService:
        return request.app.state.service

    error_responses: dict[int | str, dict[str, Any]] = {
        404: {"model": ErrorResponse, "description": "SKU not found."},
        409: {"model": ErrorResponse, "description": "A training job is already running."},
        422: {"model": ErrorResponse, "description": "Invalid input or invalid CSV data."},
        503: {"model": ErrorResponse, "description": "Model is not trained or cannot be loaded."},
    }

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        messages: list[str] = []
        for error in exc.errors():
            location = ".".join(
                str(part) for part in error.get("loc", ()) if part not in {"body", "query", "path"}
            )
            message = error.get("msg", "Invalid value.")
            messages.append(f"{location}: {message}" if location else message)
        return JSONResponse(
            status_code=422,
            content={"detail": f"Invalid request. {'; '.join(messages)}", "error": "request_validation_error"},
        )

    @app.exception_handler(DataValidationError)
    async def data_validation_handler(request: Request, exc: DataValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error": "data_validation_error"},
        )

    @app.exception_handler(InventoryDataError)
    async def inventory_data_handler(request: Request, exc: InventoryDataError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc), "error": "inventory_file_error"},
        )

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        if isinstance(exc, ModelNotReadyError):
            status_code, code = 503, "model_not_ready"
        elif isinstance(exc, SKUNotFoundError):
            status_code, code = 404, "sku_not_found"
        elif isinstance(exc, InvalidInputError):
            status_code, code = 422, "invalid_input"
        elif isinstance(exc, TrainingInProgressError):
            status_code, code = 409, "training_in_progress"
        else:
            status_code, code = 500, "service_error"
        return JSONResponse(status_code=status_code, content={"detail": str(exc), "error": code})

    @app.get("/", tags=["System"], summary="API index")
    def root() -> dict[str, Any]:
        return {
            "name": "DemandSense API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "products": "/api/v1/products",
                "forecast": "/api/v1/products/{sku}/forecast?horizon=14",
                "alerts": "/api/v1/alerts/stockout?horizon=14",
                "upload": "/api/v1/sales/upload",
                "training": "/api/v1/models/training",
                "comparison": "/api/v1/models/comparison",
            },
        }

    @app.get("/health", response_model=HealthResponse, tags=["System"], summary="Check API and model status")
    def health(request: Request) -> dict[str, Any]:
        return get_service(request).health()

    # ------------------------------------------------------------------ products
    @app.get(
        "/api/v1/products",
        response_model=ProductListResponse,
        tags=["Products"],
        summary="List products with historical sales summaries and current stock status",
        responses={503: error_responses[503]},
    )
    def list_products(request: Request) -> dict[str, Any]:
        return get_service(request).list_products()

    @app.get(
        "/api/v1/products/{sku}/history",
        response_model=HistoryResponse,
        tags=["Products"],
        summary="Get cleaned daily sales history for one SKU",
        responses={404: error_responses[404], 422: error_responses[422], 503: error_responses[503]},
    )
    def get_history(
        sku: str,
        request: Request,
        days: int = Query(default=HISTORY_DISPLAY_DAYS, ge=7, le=365, description="Number of most recent days to return."),
    ) -> dict[str, Any]:
        return get_service(request).get_history(sku, days=days)

    @app.get(
        "/api/v1/products/{sku}/forecast",
        response_model=ForecastResponse,
        tags=["Products"],
        summary="Forecast demand for one SKU for 14 or 30 days",
        responses={404: error_responses[404], 422: error_responses[422], 503: error_responses[503]},
    )
    def get_forecast(
        sku: str,
        request: Request,
        horizon: Horizon = Query(default=str(DEFAULT_HORIZON), description="Forecast horizon in days: 14 or 30."),
    ) -> dict[str, Any]:
        return get_service(request).get_forecast(sku, horizon=int(horizon))

    # ------------------------------------------------------------------ alerts
    @app.get(
        "/api/v1/alerts/stockout",
        response_model=AlertReport,
        tags=["Alerts"],
        summary="Prioritized stockout risk report across all products",
        responses={422: error_responses[422], 503: error_responses[503]},
    )
    def stockout_alerts(
        request: Request,
        horizon: Horizon = Query(default="14", description="Forecast horizon used for the reorder calculation: 14 or 30."),
    ) -> dict[str, Any]:
        return get_service(request).get_alerts(horizon=int(horizon))

    # ------------------------------------------------------------------ inventory
    @app.get(
        "/api/v1/inventory",
        response_model=InventoryListResponse,
        tags=["Inventory"],
        summary="List saved stock and supplier settings for every SKU",
        responses={503: error_responses[503]},
    )
    def list_inventory(request: Request) -> dict[str, Any]:
        return get_service(request).list_inventory()

    @app.put(
        "/api/v1/inventory/{sku}",
        response_model=AlertItem,
        tags=["Inventory"],
        summary="Update on-hand stock, lead time and safety stock for one SKU",
        responses={404: error_responses[404], 422: error_responses[422], 503: error_responses[503]},
    )
    def update_inventory(sku: str, payload: InventoryUpdate, request: Request) -> dict[str, Any]:
        return get_service(request).update_inventory(
            sku,
            current_stock=payload.current_stock,
            lead_time_days=payload.lead_time_days,
            safety_stock_days=payload.safety_stock_days,
        )

    # ------------------------------------------------------------------ models and data
    @app.get(
        "/api/v1/models/comparison",
        response_model=ComparisonResponse,
        tags=["Models"],
        summary="Model comparison metrics, split details and training profile",
        responses={503: error_responses[503]},
    )
    def model_comparison(request: Request) -> dict[str, Any]:
        return get_service(request).get_comparison()

    @app.post(
        "/api/v1/sales/upload",
        status_code=202,
        response_model=TrainingStatusResponse,
        tags=["Data"],
        summary="Upload a sales CSV, validate it and start background retraining",
        responses={409: error_responses[409], 422: error_responses[422], 503: error_responses[503]},
    )
    async def upload_sales(
        request: Request,
        file: UploadFile = File(..., description="CSV with columns: date, sku, units_sold (optional: product_name, category, promotion)."),
    ) -> dict[str, Any]:
        service_instance = get_service(request)
        content = await file.read(UPLOAD_MAX_BYTES + 1)
        filename = file.filename
        await file.close()
        return await run_in_threadpool(service_instance.upload_sales, content, filename)

    @app.post(
        "/api/v1/models/retrain",
        status_code=202,
        response_model=TrainingStatusResponse,
        tags=["Models"],
        summary="Start background retraining from the saved raw sales CSV",
        responses={409: error_responses[409], 422: error_responses[422], 503: error_responses[503]},
    )
    async def retrain_model(request: Request) -> dict[str, Any]:
        service_instance = get_service(request)
        return await run_in_threadpool(service_instance.retrain)

    @app.get(
        "/api/v1/models/training",
        response_model=TrainingStatusResponse,
        tags=["Models"],
        summary="Check the state of the current or last training job",
    )
    def training_status(request: Request) -> dict[str, Any]:
        return get_service(request).training_status()

    return app


app = create_app()
