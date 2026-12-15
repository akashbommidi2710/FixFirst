"""Carry-list contract for ``fixfirst.predictor.predict``."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from fixfirst.catalog import PARTS, part_by_number
from fixfirst.predictor import predict
from fixfirst.schemas import PredictResponse

ROOT = Path(__file__).resolve().parents[1]


def _predict(job: dict[str, str | None], **overrides: object) -> PredictResponse:
    payload: dict[str, object] = dict(job)
    payload.update(overrides)
    error_code = payload.get("error_code")
    return predict(
        brand=str(payload["brand"]),
        appliance=str(payload["appliance"]),
        model_number=str(payload["model_number"]),
        symptom=str(payload["symptom"]),
        error_code=None if error_code is None else str(error_code),
        top_k=int(payload["top_k"]) if "top_k" in payload else 3,
    )


def test_predict_is_deterministic(
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """The same job always produces the same carry list."""
    assert indexed_history > 0
    first = _predict(anchor_job).model_dump()
    second = _predict(anchor_job).model_dump()
    assert first == second


def test_carry_list_is_capped_and_sorted(
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """At most three parts, confidences in [0, 1], highest confidence first."""
    assert indexed_history > 0
    response = _predict(anchor_job)
    assert 1 <= len(response.parts) <= 3
    confidences = [part.confidence for part in response.parts]
    assert confidences == sorted(confidences, reverse=True)
    assert all(0 <= confidence <= 1 for confidence in confidences)

    top_one = _predict(anchor_job, top_k=1)
    assert len(top_one.parts) == 1
    assert top_one.parts[0].part_number == response.parts[0].part_number


def test_every_part_is_in_the_mock_catalogue(
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """Every recommended number starts with MOCK- and is a catalogue part."""
    assert indexed_history > 0
    jobs = (
        anchor_job,
        {
            "brand": "LG",
            "appliance": "refrigerator",
            "model_number": "ZZ-UNKNOWN-1",
            "symptom": "fridge not cooling",
            "error_code": None,
        },
        {**anchor_job, "error_code": "NO-SUCH-CODE"},
    )
    for job in jobs:
        response = _predict(job)
        assert response.parts
        for recommended in response.parts:
            assert recommended.part_number.startswith("MOCK-")
            assert recommended.part_number in PARTS
            catalogue = part_by_number(recommended.part_number)
            assert catalogue is not None
            assert recommended.part_name == catalogue.part_name


def test_unknown_model_family_still_returns_parts(indexed_history: int) -> None:
    """An unseen family falls back, and the technician still gets a carry list."""
    assert indexed_history > 0
    response = _predict(
        {
            "brand": "LG",
            "appliance": "refrigerator",
            "model_number": "ZZ-UNKNOWN-1",
            "symptom": "fridge not cooling",
            "error_code": None,
        }
    )
    assert response.model_family_matched is False
    assert response.parts


def test_unknown_error_code_is_ignored(
    indexed_history: int,
    anchor_job: dict[str, str | None],
) -> None:
    """A code the catalogue does not know is skipped, and prediction still runs."""
    assert indexed_history > 0
    without_code = _predict(anchor_job, error_code=None)
    with_unknown = _predict(anchor_job, error_code="NO-SUCH-CODE")
    assert [part.model_dump() for part in with_unknown.parts] == [
        part.model_dump() for part in without_code.parts
    ]
    assert with_unknown.model_family_matched is without_code.model_family_matched
    assert with_unknown.similar_jobs_count == without_code.similar_jobs_count


def test_smoke_one_job_from_jobs_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    """One real history row gets a carry list. This is the only test that reads the CSV."""
    import fixfirst.predictor as predictor

    path = ROOT / "data" / "jobs.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(item for item in rows if len(item["symptom"].strip()) >= 3)
    monkeypatch.setattr(predictor, "JOBS_PATH", path.resolve())
    monkeypatch.setattr(predictor, "_INDEX", None)

    response = predict(
        brand=row["brand"],
        appliance=row["appliance"],
        model_number=row["model_number"],
        symptom=row["symptom"],
        error_code=row["error_code"].strip() or None,
    )
    assert response.parts
    assert len(response.parts) <= 3
    assert all(part.part_number.startswith("MOCK-") for part in response.parts)
