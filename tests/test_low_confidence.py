"""The dispatcher flag for a carry list whose top part is below 0.40."""

from __future__ import annotations

from fixfirst.predictor import predict

_NOTE = "Low confidence: call the customer to confirm symptoms before dispatch."


def test_confident_carry_list_is_not_flagged(indexed_history: int) -> None:
    """A known code and a matching complaint stay above the line."""
    assert indexed_history > 0
    response = predict(
        brand="Kenmore",
        appliance="refrigerator",
        model_number="KM-RF-1001",
        symptom="fridge warm freezer fine",
        error_code="ER-FF",
    )
    assert response.parts
    assert response.parts[0].confidence >= 0.40
    assert response.low_confidence is False
    assert _NOTE not in response.explanation


def test_weak_carry_list_is_flagged(indexed_history: int) -> None:
    """An appliance with no history and no code is below 0.40."""
    assert indexed_history > 0
    response = predict(
        brand="GE",
        appliance="dryer",
        model_number="GE-DR-1001",
        symptom="tumbles and the air stays cold",
        error_code=None,
    )
    assert response.parts
    assert response.parts[0].confidence < 0.40
    assert response.low_confidence is True
    assert response.explanation.endswith(_NOTE)
