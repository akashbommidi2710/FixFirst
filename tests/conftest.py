"""Shared fixtures. Predictor tests use a few synthetic jobs, not the full CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE_JOBS: tuple[dict[str, str], ...] = (
    {
        "job_id": "J-000001",
        "date": "2026-01-01",
        "brand": "Kenmore",
        "appliance": "refrigerator",
        "model_number": "KM-RF-1001",
        "error_code": "ER-FF",
        "symptom": "fridge warm freezer fine",
        "true_fault": "defrost_failure",
        "parts_used": "MOCK-RF-1001;MOCK-RF-1002",
        "first_time_fix": "true",
    },
    {
        "job_id": "J-000002",
        "date": "2026-01-02",
        "brand": "Kenmore",
        "appliance": "refrigerator",
        "model_number": "KM-RF-1002",
        "error_code": "dF",
        "symptom": "frost on back wall",
        "true_fault": "defrost_failure",
        "parts_used": "MOCK-RF-1001",
        "first_time_fix": "true",
    },
    {
        "job_id": "J-000003",
        "date": "2026-01-03",
        "brand": "Whirlpool",
        "appliance": "refrigerator",
        "model_number": "WH-RF-2001",
        "error_code": "",
        "symptom": "fridge not cooling",
        "true_fault": "defrost_failure",
        "parts_used": "MOCK-RF-1002",
        "first_time_fix": "false",
    },
    {
        "job_id": "J-000004",
        "date": "2026-01-04",
        "brand": "GE",
        "appliance": "refrigerator",
        "model_number": "GE-RF-3001",
        "error_code": "",
        "symptom": "clicking no cooling compressor hot",
        "true_fault": "compressor_failure",
        "parts_used": "MOCK-RF-1010;MOCK-RF-1011",
        "first_time_fix": "true",
    },
    {
        "job_id": "J-000005",
        "date": "2026-01-05",
        "brand": "Kenmore",
        "appliance": "washer",
        "model_number": "KM-WA-4001",
        "error_code": "",
        "symptom": "wont drain water stays in drum",
        "true_fault": "drain_failure",
        "parts_used": "MOCK-WA-2001",
        "first_time_fix": "true",
    },
)


def write_job_csv(path: Path, rows: tuple[dict[str, str], ...] | list[dict[str, str]]) -> None:
    """Write job rows with the history columns the predictor reads."""
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(autouse=True)
def force_deterministic_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin tests to retrieval. The app default is hybrid, which would call the network."""
    monkeypatch.setenv("PREDICTOR_MODE", "deterministic")


@pytest.fixture
def anchor_job() -> dict[str, str | None]:
    """A Kenmore refrigerator complaint the sample history has seen."""
    return {
        "brand": "Kenmore",
        "appliance": "refrigerator",
        "model_number": "KM-RF-1001",
        "symptom": "fridge warm freezer fine",
        "error_code": "ER-FF",
    }


@pytest.fixture
def indexed_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    """Point ``predict`` at ``SAMPLE_JOBS`` and return how many jobs that is.

    ``predict`` calls ``load_index()`` with no path, and that loader reads
    ``JOBS_PATH``. The fixture installs the sample file there and drops the
    cached index so a previous full-file load cannot leak into the test.
    """
    import fixfirst.predictor as predictor

    path = tmp_path / "jobs.csv"
    write_job_csv(path, SAMPLE_JOBS)
    resolved = path.resolve()
    monkeypatch.setattr(predictor, "JOBS_PATH", resolved)
    monkeypatch.setattr(predictor, "_INDEX", None)
    predictor.load_index(resolved)
    assert predictor.jobs_loaded() == len(SAMPLE_JOBS)
    return len(SAMPLE_JOBS)
