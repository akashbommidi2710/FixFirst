"""HTTP API for FixFirst carry-list predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from fixfirst.predictor import jobs_loaded, load_index, predict
from fixfirst.schemas import HealthResponse, PredictRequest, PredictResponse

_UI_PATH = Path(__file__).resolve().parents[1] / "ui" / "index.html"
_PLACEHOLDER = "<p>FixFirst is running. The technician UI is not installed yet.</p>"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Load the job history once, before the first request."""
    load_index()
    yield


app = FastAPI(title="FixFirst", lifespan=_lifespan)


@app.post("/predict", response_model=PredictResponse)
def post_predict(request: PredictRequest) -> PredictResponse:
    """Return the carry list for one job."""
    try:
        return predict(
            brand=request.brand,
            appliance=request.appliance,
            model_number=request.model_number,
            symptom=request.symptom,
            error_code=request.error_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Report that the API is up and how many jobs are loaded."""
    return HealthResponse(status="ok", jobs_loaded=jobs_loaded())


@app.get("/", response_class=HTMLResponse)
def get_root() -> HTMLResponse:
    """Serve the technician page, or a short note when it is not installed."""
    if _UI_PATH.is_file():
        return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(_PLACEHOLDER)
