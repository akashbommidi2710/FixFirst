"""Server-side re-ranker. This is the only module allowed to call an LLM.

The client talks to an OpenAI-compatible endpoint. ``LLM_BASE_URL``,
``LLM_API_KEY`` and ``LLM_MODEL`` come from the environment, with ``.env``
loaded for local runs. Any missing setting, timeout, or bad payload returns
``None`` so the caller can keep the deterministic carry list.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 10.0
_MAX_PARTS = 3

_EPA_NOTE = "Requires EPA 608-certified technician."
_GAS_NOTE = "Gas safety check required on arrival."


@dataclass(frozen=True)
class CandidatePart:
    """One retrieval candidate the model is allowed to choose."""

    part_number: str
    part_name: str
    sealed_system: bool
    gas: bool


@dataclass(frozen=True)
class SimilarJob:
    """A past job shown to the model as evidence."""

    brand: str
    symptom: str
    error_code: str
    parts_used: tuple[str, ...]


@dataclass(frozen=True)
class RankedPart:
    """A part the model kept, before catalogue safety notes are applied."""

    part_number: str
    confidence: float
    reason: str


class _RankedPartModel(BaseModel):
    """One object in the model's JSON payload."""

    model_config = ConfigDict(extra="ignore")

    part_number: str
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1)


class _RankPayload(BaseModel):
    """The only JSON shape the re-ranker accepts."""

    model_config = ConfigDict(extra="ignore")

    parts: list[_RankedPartModel]


@dataclass(frozen=True)
class _Settings:
    base_url: str
    api_key: str
    model: str


def with_safety_notes(reason: str, *, sealed_system: bool, gas: bool) -> str:
    """Append the catalogue safety lines when the reason does not already state them."""
    text = reason.strip()
    if sealed_system and _EPA_NOTE not in text:
        text = f"{text} {_EPA_NOTE}"
    if gas and _GAS_NOTE not in text:
        text = f"{text} {_GAS_NOTE}"
    return text


def rerank(
    *,
    symptom: str,
    brand: str,
    appliance: str,
    error_code: str | None,
    model_number: str,
    candidates: list[CandidatePart],
    similar_jobs: list[SimilarJob],
) -> list[RankedPart] | None:
    """Ask the model for up to three parts from ``candidates``.

    The request omits ``temperature`` and sends ``max_completion_tokens``.
    The configured model rejects ``temperature=0`` and ``max_tokens``.

    Returns ``None`` when the call cannot be used: missing configuration,
    timeout, transport error, or JSON that does not match the schema. An
    empty selection after unknown part numbers are removed is also ``None``.
    """
    settings = _settings()
    if settings is None or not candidates:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=_TIMEOUT_SECONDS,
        )
        completion = client.chat.completions.create(
            model=settings.model,
            max_completion_tokens=600,
            timeout=_TIMEOUT_SECONDS,
            response_format={"type": "json_object"},
            messages=_messages(
                symptom=symptom,
                brand=brand,
                appliance=appliance,
                model_number=model_number,
                error_code=error_code,
                candidates=candidates,
                similar_jobs=similar_jobs,
            ),
        )
        content = completion.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("LLM re-rank failed (%s)", type(exc).__name__)
        return None
    return _select(content, candidates)


def _settings() -> _Settings | None:
    """Read the endpoint settings. A blank value counts as missing."""
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not base_url or not api_key or not model:
        logger.warning("LLM re-rank skipped (missing_config)")
        return None
    return _Settings(base_url=base_url, api_key=api_key, model=model)


def _messages(
    *,
    symptom: str,
    brand: str,
    appliance: str,
    model_number: str,
    error_code: str | None,
    candidates: list[CandidatePart],
    similar_jobs: list[SimilarJob],
) -> list[dict[str, str]]:
    """Build the chat messages. The key is never included."""
    payload: dict[str, object] = {
        "brand": brand,
        "appliance": appliance,
        "model_number": model_number,
        "symptom": symptom,
        "error_code": error_code or "",
        "candidates": [
            {
                "part_number": part.part_number,
                "part_name": part.part_name,
                "sealed_system": part.sealed_system,
                "gas": part.gas,
            }
            for part in candidates
        ],
    }
    if similar_jobs:
        payload["similar_jobs"] = [
            {
                "brand": job.brand,
                "symptom": job.symptom,
                "error_code": job.error_code,
                "parts_used": list(job.parts_used),
            }
            for job in similar_jobs
        ]
    system = (
        "You choose appliance parts for a technician. "
        "Choose at most 3 parts and only part_number values from candidates. "
        "Judge from the symptom, brand, appliance, model number, and error code. "
        "confidence is how sure you are the part belongs on the truck, from 0 to 1. "
        "Use 0.85 or higher when the symptom and error code clearly indicate that part. "
        "Use 0.55 to 0.75 for a plausible extra part. "
        "Use below 0.4 only when the complaint is too vague to tell. "
        "Each reason is one sentence a technician can use. "
        'Return strict JSON: {"parts": [{"part_number": "MOCK-...", "confidence": 0.9, "reason": "..."}]}.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload)},
    ]


def _select(content: str, candidates: list[CandidatePart]) -> list[RankedPart] | None:
    """Validate the payload and drop any part that was not retrieved."""
    try:
        payload = _RankPayload.model_validate(json.loads(_json_text(content)))
    except (json.JSONDecodeError, ValidationError, TypeError):
        logger.warning("LLM re-rank failed (invalid_json)")
        return None
    allowed = {part.part_number for part in candidates}
    ordered = sorted(payload.parts, key=lambda part: (-part.confidence, part.part_number))
    kept: list[RankedPart] = []
    seen: set[str] = set()
    for part in ordered:
        if part.part_number not in allowed or part.part_number in seen:
            continue
        seen.add(part.part_number)
        kept.append(
            RankedPart(
                part_number=part.part_number,
                confidence=part.confidence,
                reason=part.reason.strip(),
            )
        )
        if len(kept) == _MAX_PARTS:
            break
    if not kept:
        logger.warning("LLM re-rank failed (no_candidate_parts)")
        return None
    return kept


def _json_text(content: str) -> str:
    """Strip a markdown fence if the model wrapped the JSON object."""
    text = content.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()
