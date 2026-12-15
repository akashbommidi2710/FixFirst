"""Frozen HTTP contract for the FixFirst predict API.

Do not change these models unless a task explicitly says so.
"""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Job details a technician enters before loading the truck."""

    brand: str
    appliance: str
    model_number: str
    symptom: str = Field(min_length=3)
    error_code: str | None = None


class PartPrediction(BaseModel):
    """One part recommended for the carry list."""

    part_number: str
    part_name: str
    confidence: float = Field(ge=0, le=1)
    reason: str


class PredictResponse(BaseModel):
    """Carry list plus a plain-language explanation of why those parts were chosen.

    ``predictor_mode`` is ``deterministic`` or ``hybrid``.
    """

    parts: list[PartPrediction]
    explanation: str
    similar_jobs_count: int = Field(ge=0)
    model_family_matched: bool
    low_confidence: bool
    predictor_mode: str


class HealthResponse(BaseModel):
    """Liveness payload, including how many historical jobs are in memory."""

    status: str
    jobs_loaded: int = Field(ge=0)
