"""Symptom normalisation."""

from __future__ import annotations

from fixfirst.text import normalise_symptom


def test_normalise_symptom_expands_frig_to_fridge() -> None:
    """Technician shorthand ``frig`` has to come back as the word fridge."""
    text = normalise_symptom("frig wont cool")
    assert "fridge" in text.split()
