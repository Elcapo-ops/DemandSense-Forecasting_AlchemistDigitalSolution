"""Shared fixtures: synthetic data, a trained model service and an API test client."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from demandsense.config import Settings
from demandsense.data_generator import generate_sales
from demandsense.forecasting import train_from_csv
from demandsense.service import ForecastService


@pytest.fixture(scope="session")
def sample_frames():
    return generate_sales(start=date(2025, 1, 1), end=date(2026, 6, 30), seed=7)


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory, sample_frames):
    root = tmp_path_factory.mktemp("demandsense")
    settings = Settings(data_dir=root / "data", artifacts_dir=root / "artifacts")
    settings.ensure_directories()
    sales, inventory = sample_frames
    sales.to_csv(settings.raw_sales_path, index=False)
    inventory.to_csv(settings.inventory_path, index=False)
    train_from_csv(settings.raw_sales_path, settings, seed=42)
    return settings


@pytest.fixture(scope="session")
def service(trained_env):
    return ForecastService(trained_env)


@pytest.fixture(scope="session")
def client(service):
    app = create_app(service=service)
    with TestClient(app) as test_client:
        yield test_client
