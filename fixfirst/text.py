"""Normalise free-text symptoms so similar complaints share the same words."""

from __future__ import annotations

import re

# Longer phrases first. Applied after punctuation has been stripped.
_PHRASES: tuple[tuple[str, str], ...] = (
    ("wont light", "no flame"),
    ("will not light", "no flame"),
    ("smells like gas", "smell gas"),
    ("gas smell", "smell gas"),
    ("isnt cooling", "not cooling"),
    ("isnt heating", "not heating"),
    ("doesnt spin", "not spinning"),
    ("not washing", "not cleaning"),
    ("still dirty", "not cleaning"),
    ("heat elem", "heating element"),
    ("water sitting", "water stays"),
    ("water left", "water stays"),
    ("no cool", "not cooling"),
    ("no spin", "not spinning"),
    ("no heat", "not heating"),
    ("wont", "will not"),
)

_WORDS: dict[str, str] = {
    "frig": "fridge",
    "fridg": "fridge",
    "frige": "fridge",
    "fidge": "fridge",
    "frigde": "fridge",
    "firdge": "fridge",
    "refrig": "fridge",
    "refer": "fridge",
    "frzr": "freezer",
    "dw": "dishwasher",
    "wm": "washer",
    "drier": "dryer",
    "comp": "compressor",
    "plates": "dishes",
    "cloths": "clothes",
    "laundry": "clothes",
    "ovn": "oven",
    "heater": "heating element",
    "dor": "door",
    "lkg": "leaking",
    "leak": "leaking",
    "leaks": "leaking",
    "leakig": "leaking",
    "leakng": "leaking",
    "leaknig": "leaking",
    "leking": "leaking",
    "nh": "no heat",
    "tstat": "thermostat",
    "evap": "evaporator",
    "h2o": "water",
    "h20": "water",
    "icemaker": "ice maker",
    "odor": "smell",
    "odour": "smell",
    "inop": "not working",
    "vlv": "valve",
    "mtr": "motor",
    "pmp": "pump",
}

_APOSTROPHES: tuple[str, ...] = ("'", "\u2019", "\u2018", "`")
_SLASH_CODES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![a-z0-9])n/c(?![a-z0-9])"), "not cooling"),
    (re.compile(r"(?<![a-z0-9])n/h(?![a-z0-9])"), "not heating"),
    (re.compile(r"(?<![a-z0-9])n/s(?![a-z0-9])"), "not spinning"),
    (re.compile(r"(?<![a-z0-9])d/w(?![a-z0-9])"), "dishwasher"),
)
_PUNCT = re.compile(r"[^a-z0-9\s]+")
_SPACE = re.compile(r"\s+")


def _apply_phrases(text: str) -> str:
    """Replace multi-word shorthand. Longer phrases are listed first."""
    for source, target in _PHRASES:
        text = re.sub(rf"\b{re.escape(source)}\b", target, text)
    return text


def normalise_symptom(text: str) -> str:
    """Return a lowercase complaint with shorthand expanded and punctuation removed.

    Matching is on whole words. ``frig`` and ``fridg`` become ``fridge``,
    ``dw`` becomes ``dishwasher``, and ``n/c`` becomes ``not cooling``.
    ``lkg`` becomes ``leaking``. ``nh`` means no heat and becomes ``not heating``,
    the same as ``no heat``. ``wont`` and ``won't`` both become ``will not``.
    Whitespace is collapsed to single spaces.
    """
    cleaned = text.lower().strip()
    for mark in _APOSTROPHES:
        cleaned = cleaned.replace(mark, "")
    for pattern, target in _SLASH_CODES:
        cleaned = pattern.sub(target, cleaned)
    cleaned = _PUNCT.sub(" ", cleaned)
    cleaned = _SPACE.sub(" ", cleaned).strip()
    cleaned = _apply_phrases(cleaned)
    if not cleaned:
        return ""
    words = [_WORDS.get(word, word) for word in cleaned.split(" ")]
    cleaned = _SPACE.sub(" ", " ".join(words)).strip()
    return _apply_phrases(cleaned)
