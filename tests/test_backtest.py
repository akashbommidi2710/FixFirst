"""Pure pieces of the backtest: the date split, the scores, and the history index."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.backtest import (
    ApplianceBaseline,
    Scores,
    parse_args,
    parts_used,
    render_hybrid_comparison,
    render_report,
    score_job,
    split_by_date,
    use_history_file,
    write_jobs,
)


def _job(date: str, job_id: str, **extra: str) -> dict[str, str]:
    row = {
        "job_id": job_id,
        "date": date,
        "brand": "Kenmore",
        "appliance": "washer",
        "model_number": "KM-WA-1001",
        "error_code": "",
        "symptom": "wont drain",
        "parts_used": "MOCK-WA-2001",
    }
    row.update(extra)
    return row


def test_split_by_date_keeps_the_earliest_eighty_percent() -> None:
    """History is the first 80% of jobs after sorting by date, then job id."""
    rows = [
        _job("2026-03-01", "J-3"),
        _job("2026-01-01", "J-1b"),
        _job("2026-01-01", "J-1a"),
        _job("2026-02-01", "J-2"),
        _job("2026-04-01", "J-4"),
    ]
    history, test = split_by_date(rows, history_fraction=0.8)
    assert [row["job_id"] for row in history] == ["J-1a", "J-1b", "J-2", "J-3"]
    assert [row["job_id"] for row in test] == ["J-4"]


def test_split_sizes_follow_the_row_count() -> None:
    """Ten jobs on one day still split 8 / 2. The cut is by count, ordered by date."""
    rows = [_job("2026-01-01", f"J-{index:04d}") for index in range(10)]
    history, test = split_by_date(rows)
    assert len(history) == 8
    assert len(test) == 2
    assert history[-1]["job_id"] == "J-0007"
    assert test[0]["job_id"] == "J-0008"


def test_score_job_hit_and_first_time_fix() -> None:
    """hit@1 / hit@3 look for any used part. First-time-fix requires all of them."""
    assert score_job(["A", "B", "C"], ["B"]) == (False, True, True)
    assert score_job(["A", "B", "C"], ["A", "C"]) == (True, True, True)
    assert score_job(["A", "B", "C"], ["A", "D"]) == (True, True, False)
    assert score_job(["A"], ["A", "B"]) == (True, True, False)
    assert score_job([], ["A"]) == (False, False, False)
    assert score_job(["A"], []) == (False, False, False)


def test_parts_used_splits_on_semicolons() -> None:
    assert parts_used({"parts_used": "MOCK-RF-1001; MOCK-RF-1002;"}) == [
        "MOCK-RF-1001",
        "MOCK-RF-1002",
    ]


def test_baseline_is_the_three_most_common_parts() -> None:
    """Counts come from history only. Equal counts break toward the lower part number."""
    history = [
        _job("2026-01-01", "J-1", parts_used="MOCK-WA-2001"),
        _job("2026-01-02", "J-2", parts_used="MOCK-WA-2001;MOCK-WA-2002"),
        _job("2026-01-03", "J-3", parts_used="MOCK-WA-2002"),
        _job("2026-01-04", "J-4", parts_used="MOCK-WA-2010"),
        _job("2026-01-05", "J-5", appliance="dryer", parts_used="MOCK-DR-2201"),
    ]
    baseline = ApplianceBaseline(history)
    assert baseline.predict(_job("2026-02-01", "J-9")) == [
        "MOCK-WA-2001",
        "MOCK-WA-2002",
        "MOCK-WA-2010",
    ]
    assert baseline.predict(_job("2026-02-01", "J-8", appliance="dryer")) == ["MOCK-DR-2201"]


def test_report_shows_overall_and_both_models() -> None:
    """The printed table has one block per appliance plus an overall FixFirst vs baseline."""
    fixfirst = {"washer": Scores(n=10, hit1=4, hit3=7, ftf=3)}
    baseline = {"washer": Scores(n=10, hit1=2, hit3=5, ftf=1)}
    text = render_report(
        history_count=80,
        test_count=20,
        history_span=("2026-01-01", "2026-09-01"),
        test_span=("2026-09-02", "2026-12-01"),
        fixfirst=fixfirst,
        baseline=baseline,
        index_note="load_index on the history slice only (80 jobs)",
    )
    assert "FixFirst" in text
    assert "Baseline" in text
    assert "overall" in text
    assert "washer" in text
    assert "40.0%" in text
    assert "20.0%" in text
    assert "load_index on the history slice only (80 jobs)" in text


def test_use_history_file_indexes_only_those_rows(tmp_path: Path) -> None:
    """The loader used by the backtest must not keep jobs that were left out of the file."""
    import fixfirst.predictor as predictor

    rows = [
        _job("2026-01-01", "J-1", appliance="refrigerator", model_number="KM-RF-1001", symptom="fridge warm"),
        _job("2026-01-02", "J-2", appliance="refrigerator", model_number="KM-RF-1002", symptom="frost on back wall"),
    ]
    path = tmp_path / "history.csv"
    write_jobs(path, rows)
    before = predictor.JOBS_PATH
    with use_history_file(path, expected_jobs=2):
        assert predictor.jobs_loaded() == 2
        assert predictor.JOBS_PATH.resolve() == path.resolve()
    assert predictor.JOBS_PATH == before


def test_backtest_defaults_to_deterministic_and_limits_hybrid() -> None:
    """Hybrid stays opt-in, and the cost cap defaults to 100 jobs."""
    defaults = parse_args([])
    assert defaults.mode == "deterministic"
    assert defaults.limit == 100
    hybrid = parse_args(["--mode", "hybrid", "--limit", "5"])
    assert hybrid.mode == "hybrid"
    assert hybrid.limit == 5


def test_hybrid_comparison_names_both_scorers() -> None:
    """The side-by-side table shows deterministic and hybrid on the same jobs."""
    scores = Scores(n=10, hit1=4, hit3=7, ftf=3)
    text = render_hybrid_comparison(scores, Scores(n=10, hit1=5, hit3=8, ftf=4), jobs=10)
    assert "Deterministic" in text
    assert "Hybrid" in text
    assert "40.0%" in text
    assert "50.0%" in text


def test_use_history_file_rejects_a_short_read(tmp_path: Path) -> None:
    """A slice that does not load in full is a leak, not a score."""
    path = tmp_path / "history.csv"
    write_jobs(path, [_job("2026-01-01", "J-1")])
    with pytest.raises(RuntimeError, match="expected 2"):
        with use_history_file(path, expected_jobs=2):
            pass
