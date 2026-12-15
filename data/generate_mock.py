"""Write a deterministic synthetic job history to data/jobs.csv.

Run from the repo root: python data/generate_mock.py
Uses random seed 42. Every part number comes from the mock catalogue.
"""

from __future__ import annotations

import csv
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fixfirst.catalog import APPLIANCES, Fault, faults_for_appliance

COLUMNS: tuple[str, ...] = (
    "job_id",
    "date",
    "brand",
    "appliance",
    "model_number",
    "error_code",
    "symptom",
    "true_fault",
    "parts_used",
    "first_time_fix",
)

BRANDS: tuple[str, ...] = (
    "Kenmore",
    "Whirlpool",
    "LG",
    "Samsung",
    "GE",
    "Frigidaire",
)

# Model family is "{brand code}-{appliance code}", then a 4-digit suffix.
BRAND_CODES: dict[str, str] = {
    "Kenmore": "KM",
    "Whirlpool": "WH",
    "LG": "LG",
    "Samsung": "SM",
    "GE": "GE",
    "Frigidaire": "FG",
}
APPLIANCE_CODES: dict[str, str] = {
    "refrigerator": "RF",
    "washer": "WA",
    "dryer": "DR",
    "dishwasher": "DW",
    "range": "RG",
}

N_JOBS = 2000
SEED = 42
ERROR_CODE_MISSING_RATE = 0.40
FIRST_TIME_FIX_RATE = 0.70
MODELS_PER_FAMILY = 8
HISTORY_DAYS = 365

# Phrase swaps that look like technician shorthand, typos, and synonyms.
_REPLACEMENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fridge", ("frig", "refer")),
    ("freezer", ("frzr",)),
    ("won't", ("wont", "will not")),
    ("wont", ("won't", "will not")),
    ("not cooling", ("no cool", "isnt cooling")),
    ("not spinning", ("no spin", "doesnt spin")),
    ("not heating", ("no heat", "isnt heating")),
    ("smell gas", ("gas smell", "smells like gas")),
    ("no flame", ("wont light",)),
    ("not cleaning", ("not washing", "still dirty")),
    ("dishes", ("plates",)),
    ("compressor", ("comp",)),
    ("water stays", ("water sitting", "water left")),
    ("clothes", ("cloths", "laundry")),
    ("oven", ("ovn",)),
    ("heating element", ("heat elem", "heater")),
    ("door", ("dor",)),
)

_PREFIXES: tuple[str, ...] = ("customer says ", "unit ", "problem: ")
_SUFFIXES: tuple[str, ...] = ("", " again", " since last week", " pls check")


def _synonym(text: str, rng: random.Random) -> str:
    hits = [(source, options) for source, options in _REPLACEMENTS if source in text]
    if not hits:
        return text
    source, options = rng.choice(hits)
    return text.replace(source, rng.choice(options), 1)


def _typo(text: str, rng: random.Random) -> str:
    """Drop or swap a letter inside a longer word."""
    words = text.split(" ")
    candidates = [index for index, word in enumerate(words) if len(word) >= 5 and word.isalpha()]
    if not candidates:
        return text
    index = rng.choice(candidates)
    word = words[index]
    if rng.random() < 0.5 and len(word) >= 6:
        drop_at = rng.randrange(1, len(word) - 1)
        changed = word[:drop_at] + word[drop_at + 1 :]
    else:
        swap_at = rng.randrange(0, len(word) - 1)
        chars = list(word)
        chars[swap_at], chars[swap_at + 1] = chars[swap_at + 1], chars[swap_at]
        changed = "".join(chars)
    words[index] = changed
    return " ".join(words)


def _wrap(text: str, rng: random.Random) -> str:
    prefix = rng.choice(_PREFIXES)
    suffix = rng.choice(_SUFFIXES)
    return f"{prefix}{text}{suffix}".strip()


def noisy_symptom(text: str, rng: random.Random) -> str:
    """Return a complaint with realistic shorthand, a typo, or both.

    About a third of calls keep the catalogue phrase. The rest pick up
    abbreviations like "frig" and "wont", a swapped letter, or a short note
    wrapped around the complaint.
    """
    roll = rng.random()
    if roll < 0.35:
        return text
    if roll < 0.60:
        return _synonym(text, rng)
    if roll < 0.80:
        return _typo(text, rng)
    if roll < 0.90:
        return _typo(_synonym(text, rng), rng)
    return _wrap(_synonym(text, rng), rng)


def _model_pools(rng: random.Random) -> dict[tuple[str, str], tuple[str, ...]]:
    """Eight model numbers per brand-appliance family, so families repeat."""
    pools: dict[tuple[str, str], tuple[str, ...]] = {}
    for brand in BRANDS:
        for appliance in APPLIANCES:
            family = f"{BRAND_CODES[brand]}-{APPLIANCE_CODES[appliance]}"
            seen: set[int] = set()
            numbers: list[str] = []
            while len(numbers) < MODELS_PER_FAMILY:
                suffix = rng.randint(1000, 9999)
                if suffix in seen:
                    continue
                seen.add(suffix)
                numbers.append(f"{family}-{suffix:04d}")
            pools[(brand, appliance)] = tuple(numbers)
    return pools


def _parts_used(fault: Fault, rng: random.Random) -> str:
    """Pick one part by weight, or both parts with the heavier one first."""
    weighted = fault.parts
    if len(weighted) == 1 or rng.random() < 0.5:
        if len(weighted) == 1:
            return weighted[0].part.part_number
        roll = rng.random()
        cumulative = 0.0
        for item in weighted:
            cumulative += item.weight
            if roll <= cumulative:
                return item.part.part_number
        return weighted[-1].part.part_number
    ordered = sorted(weighted, key=lambda item: (-item.weight, item.part.part_number))
    return ";".join(item.part.part_number for item in ordered)


def generate_jobs(
    n: int = N_JOBS,
    seed: int = SEED,
    today: date | None = None,
) -> list[dict[str, str]]:
    """Build ``n`` closed jobs spread across the last 12 months.

    The same seed and ``today`` always produce the same rows. About 40% of
    jobs have a blank error code, and about 70% were fixed on the first visit.
    """
    rng = random.Random(seed)
    end = today or date.today()
    pools = _model_pools(rng)
    rows: list[dict[str, str]] = []
    for index in range(1, n + 1):
        appliance = rng.choice(APPLIANCES)
        fault = rng.choice(faults_for_appliance(appliance))
        brand = rng.choice(BRANDS)
        model_number = rng.choice(pools[(brand, appliance)])
        job_date = end - timedelta(days=rng.randrange(HISTORY_DAYS))
        if rng.random() < ERROR_CODE_MISSING_RATE:
            error_code = ""
        else:
            error_code = rng.choice(fault.error_codes)
        symptom = noisy_symptom(rng.choice(fault.symptoms), rng)
        rows.append(
            {
                "job_id": f"J-{index:06d}",
                "date": job_date.isoformat(),
                "brand": brand,
                "appliance": appliance,
                "model_number": model_number,
                "error_code": error_code,
                "symptom": symptom,
                "true_fault": fault.fault_id,
                "parts_used": _parts_used(fault, rng),
                "first_time_fix": "true" if rng.random() < FIRST_TIME_FIX_RATE else "false",
            }
        )
    return rows


def write_jobs(path: Path, rows: list[dict[str, str]]) -> None:
    """Write job rows to a CSV with the FixFirst history columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Generate data/jobs.csv next to this script."""
    destination = Path(__file__).resolve().parent / "jobs.csv"
    write_jobs(destination, generate_jobs())


if __name__ == "__main__":
    main()
