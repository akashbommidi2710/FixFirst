"""HTTP contract: short symptoms are rejected, and the health check is up."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from fixfirst.api import app
from fixfirst.schemas import HealthResponse, PredictResponse


@pytest.fixture
def client(indexed_history: int) -> Iterator[TestClient]:
    """API client whose startup index is the sample history, not the full CSV."""
    assert indexed_history > 0
    with TestClient(app) as test_client:
        yield test_client


def test_short_symptom_is_rejected(client: TestClient) -> None:
    """POST /predict with a symptom shorter than 3 characters returns 422."""
    response = client.post(
        "/predict",
        json={
            "brand": "Kenmore",
            "appliance": "refrigerator",
            "model_number": "KM-RF-1001",
            "symptom": "no",
        },
    )
    assert response.status_code == 422


def test_health_returns_ok(client: TestClient, indexed_history: int) -> None:
    """GET /health returns status ok and the count of jobs in memory."""
    response = client.get("/health")
    assert response.status_code == 200
    body = HealthResponse.model_validate(response.json())
    assert body.status == "ok"
    assert body.jobs_loaded == indexed_history


def test_predict_accepts_a_normal_job(client: TestClient) -> None:
    """A complete job returns a carry list that matches the response schema."""
    response = client.post(
        "/predict",
        json={
            "brand": "Kenmore",
            "appliance": "refrigerator",
            "model_number": "KM-RF-1001",
            "symptom": "fridge warm freezer fine",
            "error_code": "ER-FF",
        },
    )
    assert response.status_code == 200
    body = PredictResponse.model_validate(response.json())
    assert 1 <= len(body.parts) <= 3
