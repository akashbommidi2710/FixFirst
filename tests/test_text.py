"""Symptom normalisation."""

from __future__ import annotations

import pytest

from fixfirst.text import normalise_symptom


def test_normalise_symptom_expands_frig_to_fridge() -> None:
    """Technician shorthand ``frig`` has to come back as the word fridge."""
    text = normalise_symptom("frig wont cool")
    assert "fridge" in text.split()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fridg warm", "fridge"),
        ("frige warm", "fridge"),
        ("fidge warm", "fridge"),
        ("frigde warm", "fridge"),
        ("firdge warm", "fridge"),
        ("refrig warm", "fridge"),
        ("dw not cleaning", "dishwasher"),
        ("d/w not cleaning", "dishwasher"),
        ("wm wont spin", "washer"),
        ("wont drain", "will not"),
        ("n/c", "not cooling"),
        ("n/h", "not heating"),
        ("n/s", "not spinning"),
        ("lkg from the door", "leaking"),
        ("leak from the door", "leaking"),
        ("leaks from the door", "leaking"),
        ("leakig from the door", "leaking"),
        ("leaknig from the door", "leaking"),
        ("nh", "not heating"),
        ("tstat open", "thermostat"),
        ("evap fan quiet", "evaporator"),
        ("no h2o", "water"),
        ("no h20", "water"),
        ("drier no heat", "dryer"),
        ("icemaker jammed", "ice maker"),
        ("odor from the filter", "smell"),
        ("unit inop", "not working"),
        ("inlet vlv", "valve"),
        ("fan mtr", "motor"),
        ("drain pmp", "pump"),
    ],
)
def test_each_shorthand_mapping(raw: str, expected: str) -> None:
    """Each shorthand form expands to the catalogue wording."""
    assert expected in normalise_symptom(raw)


def test_nh_matches_no_heat() -> None:
    """``nh`` is no heat, so it lands on the same words as ``no heat``."""
    assert normalise_symptom("nh") == normalise_symptom("no heat") == "not heating"
