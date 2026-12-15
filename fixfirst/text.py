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
    "refer": "fridge",
    "frzr": "freezer",
    "dw": "dishwasher",
    "comp": "compressor",
    "plates": "dishes",
    "cloths": "clothes",
    "laundry": "clothes",
    "ovn": "oven",
    "heater": "heating element",
    "dor": "door",
}

_APOSTROPHES: tuple[str, ...] = ("'", "\u2019", "\u2018", "`")
_N_C = re.compile(r"(?<![a-z0-9])n/c(?![a-z0-9])")
_PUNCT = re.compile(r"[^a-z0-9\s]+")
_SPACE = re.compile(r"\s+")


def normalise_symptom(text: str) -> str:
    """Return a lowercase complaint with shorthand expanded and punctuation removed.

    Matching is on whole words. ``frig`` becomes ``fridge``, ``dw`` becomes
    ``dishwasher``, and ``n/c`` becomes ``not cooling``. ``wont`` and ``won't``
    both become ``will not``. Whitespace is collapsed to single spaces.
    """
    cleaned = text.lower().strip()
    for mark in _APOSTROPHES:
        cleaned = cleaned.replace(mark, "")
    cleaned = _N_C.sub("not cooling", cleaned)
    cleaned = _PUNCT.sub(" ", cleaned)
    cleaned = _SPACE.sub(" ", cleaned).strip()
    for source, target in _PHRASES:
        cleaned = re.sub(rf"\b{re.escape(source)}\b", target, cleaned)
    if not cleaned:
        return ""
    words = [_WORDS.get(word, word) for word in cleaned.split(" ")]
    return _SPACE.sub(" ", " ".join(words)).strip()
