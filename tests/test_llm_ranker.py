"""Hybrid re-ranker. The OpenAI client is mocked, so these tests make no network calls."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from fixfirst.llm_ranker import with_safety_notes
from fixfirst.predictor import _configured_mode, predict
from fixfirst.schemas import PredictResponse


def _completion(payload: dict[str, object]) -> SimpleNamespace:
    message = SimpleNamespace(content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _job(anchor_job: dict[str, str | None]) -> dict[str, str | None]:
    return dict(anchor_job)


def _predict(job: dict[str, str | None]) -> PredictResponse:
    return predict(
        brand=str(job["brand"]),
        appliance=str(job["appliance"]),
        model_number=str(job["model_number"]),
        symptom=str(job["symptom"]),
        error_code=None if job.get("error_code") is None else str(job["error_code"]),
    )


def _configure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PREDICTOR_MODE", "hybrid")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret-value")
    monkeypatch.setenv("LLM_MODEL", "fake-model")


def test_hybrid_is_the_default_when_mode_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty environment uses the language-model re-ranker."""
    monkeypatch.delenv("PREDICTOR_MODE", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    assert _configured_mode() == "hybrid"


def test_deterministic_mode_can_still_be_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    """PREDICTOR_MODE=deterministic is the offline opt-out."""
    monkeypatch.setenv("PREDICTOR_MODE", "deterministic")
    assert _configured_mode() == "deterministic"


def test_safety_notes_are_added_when_the_model_omits_them() -> None:
    """Sealed-system and gas lines stay on the reason even if the model skips them."""
    text = with_safety_notes(
        "Used in 4 of 10 similar past jobs.",
        sealed_system=True,
        gas=True,
    )
    assert "Requires EPA 608-certified technician." in text
    assert "Gas safety check required on arrival." in text


def test_rerank_request_uses_completion_token_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live model rejects temperature and max_tokens, so those are not sent."""
    captured: dict[str, object] = {}

    def create(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return _completion({"parts": []})

    _configure(monkeypatch)
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    from fixfirst.llm_ranker import CandidatePart, rerank

    rerank(
        symptom="fridge warm freezer fine",
        brand="Kenmore",
        appliance="refrigerator",
        error_code="ER-FF",
        model_number="KM-RF-2041",
        candidates=[
            CandidatePart("MOCK-RF-1001", "Defrost thermostat", False, False),
        ],
        similar_jobs=[],
    )

    assert captured["max_completion_tokens"] == 600
    assert "temperature" not in captured
    assert "max_tokens" not in captured


def test_hybrid_sends_the_whole_appliance_catalogue(
    monkeypatch: pytest.MonkeyPatch,
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """The model sees every catalogue part and no historical jobs."""
    assert indexed_history > 0
    captured: dict[str, object] = {}

    def create(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return _completion({"parts": []})

    _configure(monkeypatch)
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )

    response = _predict(_job(anchor_job))

    messages = captured["messages"]
    assert isinstance(messages, list)
    payload = json.loads(str(messages[1]["content"]))
    from fixfirst.predictor import _candidates

    expected = {part.part_number for part in _candidates("refrigerator")}
    sent = {item["part_number"] for item in payload["candidates"]}
    assert sent == expected
    assert len(expected) > 8
    assert "similar_jobs" not in payload
    assert payload["model_number"] == "KM-RF-1001"
    assert "0.85 or higher" in str(messages[0]["content"])
    assert "deterministic carry list" in response.explanation


def test_valid_response_reranks_candidates(
    monkeypatch: pytest.MonkeyPatch,
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """A well-formed payload replaces the deterministic order and keeps catalogue names."""
    assert indexed_history > 0
    deterministic = _predict(_job(anchor_job))
    assert len(deterministic.parts) >= 2
    low, high = deterministic.parts[0], deterministic.parts[1]
    payload = {
        "parts": [
            {
                "part_number": low.part_number,
                "confidence": 0.2,
                "reason": "Used in 2 of 4 similar past jobs.",
            },
            {
                "part_number": high.part_number,
                "confidence": 0.8,
                "reason": "Error code ER-FF points to defrost failure.",
            },
            {
                "part_number": "MOCK-RF-1011",
                "confidence": 0.1,
                "reason": "Used in 1 of 4 similar past jobs.",
            },
        ]
    }
    _configure(monkeypatch)
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **create_kwargs: _completion(payload))
            )
        ),
    )

    response = _predict(_job(anchor_job))

    assert response.predictor_mode == "hybrid"
    assert [part.part_number for part in response.parts] == [
        high.part_number,
        low.part_number,
        "MOCK-RF-1011",
    ]
    assert response.parts[0].confidence == 0.8
    assert response.parts[0].part_name == high.part_name
    compressor = response.parts[2]
    assert compressor.part_name == "Compressor"
    assert "Requires EPA 608-certified technician." in compressor.reason
    assert "unavailable" not in response.explanation


def test_hallucinated_part_number_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """A part number outside the retrieved candidates never reaches the carry list."""
    assert indexed_history > 0
    keep = _predict(_job(anchor_job)).parts[0]
    payload = {
        "parts": [
            {
                "part_number": "MOCK-NOPE-9999",
                "confidence": 0.99,
                "reason": "Used in 9 of 10 similar past jobs.",
            },
            {
                "part_number": keep.part_number,
                "confidence": 0.4,
                "reason": "Used in 3 of 4 similar past jobs.",
            },
        ]
    }
    _configure(monkeypatch)
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **create_kwargs: _completion(payload))
            )
        ),
    )

    response = _predict(_job(anchor_job))

    assert [part.part_number for part in response.parts] == [keep.part_number]
    assert response.predictor_mode == "hybrid"


def test_timeout_falls_back_to_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """A timed-out call keeps the retrieval list and does not log the API key."""
    assert indexed_history > 0
    deterministic = _predict(_job(anchor_job))

    def explode(**kwargs: object) -> SimpleNamespace:
        raise TimeoutError("timed out")

    _configure(monkeypatch)
    monkeypatch.setattr("openai.OpenAI", explode)
    with caplog.at_level(logging.WARNING):
        response = _predict(_job(anchor_job))

    assert response.predictor_mode == "hybrid"
    assert [part.model_dump() for part in response.parts] == [
        part.model_dump() for part in deterministic.parts
    ]
    assert "deterministic carry list" in response.explanation
    assert "sk-test-secret-value" not in caplog.text


def test_missing_api_key_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """No key means no client call, and the technician still gets the retrieval list."""
    assert indexed_history > 0
    deterministic = _predict(_job(anchor_job))
    monkeypatch.setenv("PREDICTOR_MODE", "hybrid")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    called = False

    def explode(**kwargs: object) -> SimpleNamespace:
        nonlocal called
        called = True
        raise AssertionError("the client must not be constructed without a key")

    monkeypatch.setattr("openai.OpenAI", explode)

    response = _predict(_job(anchor_job))

    assert called is False
    assert response.predictor_mode == "hybrid"
    assert [part.model_dump() for part in response.parts] == [
        part.model_dump() for part in deterministic.parts
    ]
    assert "deterministic carry list" in response.explanation
