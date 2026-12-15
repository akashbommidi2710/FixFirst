"""Score FixFirst against a most-common-parts baseline on a date split.

History is the earliest 80% of ``data/jobs.csv``. The test set is the rest.
Predictions for the test set are made from an index built only on the history
slice. Simulated first-time-fix is computed from ``parts_used``: it is the
share of test jobs whose every used part appears in the top 3. The
``first_time_fix`` column in the CSV is not the metric.

Run from the repo root::

    python eval/backtest.py
    python eval/backtest.py --mode hybrid --limit 100

``--mode hybrid`` scores the language-model re-ranker on the first ``--limit``
test jobs (default 100) and prints that slice beside the deterministic scorer.
The default mode never calls the model.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
JOBS_PATH = ROOT / "data" / "jobs.csv"
REPORT_PATH = Path(__file__).resolve().parent / "report.md"

PredictParts = Callable[[Mapping[str, str]], list[str]]


@dataclass(frozen=True)
class Scores:
    """Hit counts for one appliance, or for the whole test set."""

    n: int
    hit1: int
    hit3: int
    ftf: int


def read_jobs(path: Path) -> list[dict[str, str]]:
    """Load job rows from the synthetic history CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No jobs in {path}")
    required = {"date", "job_id", "brand", "appliance", "model_number", "symptom", "error_code", "parts_used"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    return rows


def write_jobs(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write job rows to ``path`` so the predictor can index that slice."""
    if not rows:
        raise ValueError("Cannot write an empty history")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split_by_date(
    rows: Sequence[Mapping[str, str]],
    history_fraction: float = 0.8,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return ``(history, test)`` with the earliest jobs in history.

    Rows are ordered by ``date``, then ``job_id``. History is the first
    ``history_fraction`` of that sequence, rounded down. The remainder is the
    test set. A later job is never used to predict an earlier one. When the
    cut falls in the middle of a calendar day, that day is present in both
    slices; the ratio stays 80/20.
    """
    if not 0 < history_fraction < 1:
        raise ValueError("history_fraction must be between 0 and 1")
    ordered = sorted(rows, key=lambda row: (row["date"], row["job_id"]))
    cut = int(len(ordered) * history_fraction)
    if cut == 0 or cut == len(ordered):
        raise ValueError("split would leave history or the test set empty")
    history = [dict(row) for row in ordered[:cut]]
    test = [dict(row) for row in ordered[cut:]]
    return history, test


def parts_used(row: Mapping[str, str]) -> list[str]:
    """Split a ``parts_used`` cell into part numbers, dropping blanks."""
    return [part.strip() for part in row.get("parts_used", "").split(";") if part.strip()]


def score_job(predicted: Sequence[str], used: Sequence[str]) -> tuple[bool, bool, bool]:
    """Return hit@1, hit@3, and whether every used part is in the top 3.

    hit@1 is true when the first recommendation is a part that was used.
    hit@3 is true when any used part is among the first three recommendations.
    The third flag is the simulated first-time fix. A job with no used parts
    counts as a miss on all three.
    """
    top = list(predicted[:3])
    if not used:
        return False, False, False
    used_set = set(used)
    hit1 = bool(top) and top[0] in used_set
    hit3 = any(part in used_set for part in top)
    fixed = used_set <= set(top)
    return hit1, hit3, fixed


class ApplianceBaseline:
    """Always recommend the three most common parts for the job's appliance.

    Frequencies are counted on the history slice only. When two parts were
    used the same number of times, the lower part number ranks first.
    """

    def __init__(self, history: Sequence[Mapping[str, str]]) -> None:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for row in history:
            for part in parts_used(row):
                counts[row["appliance"]][part] += 1
        self._top: dict[str, list[str]] = {}
        for appliance, counter in counts.items():
            ranked = sorted(counter, key=lambda part: (-counter[part], part))
            self._top[appliance] = ranked[:3]

    def predict(self, row: Mapping[str, str]) -> list[str]:
        """Return the carry list for ``row`` without looking at the test set."""
        return list(self._top.get(row["appliance"], []))


def evaluate(rows: Sequence[Mapping[str, str]], predict_parts: PredictParts) -> dict[str, Scores]:
    """Score ``predict_parts`` on each test job, grouped by appliance."""
    tallies: dict[str, list[int]] = {}
    for row in rows:
        hit1, hit3, fixed = score_job(predict_parts(row), parts_used(row))
        bucket = tallies.setdefault(row["appliance"], [0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += int(hit1)
        bucket[2] += int(hit3)
        bucket[3] += int(fixed)
    return {
        appliance: Scores(n=counts[0], hit1=counts[1], hit3=counts[2], ftf=counts[3])
        for appliance, counts in tallies.items()
    }


def combine(groups: Mapping[str, Scores]) -> Scores:
    """Micro-average appliance scores into one overall score."""
    return Scores(
        n=sum(group.n for group in groups.values()),
        hit1=sum(group.hit1 for group in groups.values()),
        hit3=sum(group.hit3 for group in groups.values()),
        ftf=sum(group.ftf for group in groups.values()),
    )


def _percent(hits: int, total: int) -> str:
    if total == 0:
        return "n/a"
    return f"{hits / total * 100:.1f}%"


def _appliance_order(names: set[str]) -> list[str]:
    try:
        from fixfirst.catalog import APPLIANCES
    except ImportError:
        return sorted(names)
    ordered = [name for name in APPLIANCES if name in names]
    return ordered + sorted(names.difference(ordered))


def render_report(
    *,
    history_count: int,
    test_count: int,
    history_span: tuple[str, str],
    test_span: tuple[str, str],
    fixfirst: Mapping[str, Scores],
    baseline: Mapping[str, Scores],
    index_note: str,
) -> str:
    """Build the markdown report: method, then overall and per-appliance rates."""
    lines = [
        "# FixFirst backtest",
        "",
        (
            f"History is the earliest 80% of `data/jobs.csv` by date, then job id: "
            f"{history_count} jobs, {history_span[0]} through {history_span[1]}."
        ),
        (
            f"The test set is the latest 20%: {test_count} jobs, "
            f"{test_span[0]} through {test_span[1]}."
        ),
        f"Predictor index: {index_note}.",
        (
            "Baseline recommends the 3 most common parts for that appliance in the "
            "history slice. Ties break by part number."
        ),
        "",
        "hit@1: the top recommendation is a part that was actually used.",
        "hit@3: at least one part that was actually used is in the top 3.",
        "Simulated first-time-fix: every part that was actually used is in the top 3.",
        "",
        "| Appliance | Model | Jobs | hit@1 | hit@3 | Simulated first-time-fix |",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = set(fixfirst) | set(baseline)
    empty = Scores(n=0, hit1=0, hit3=0, ftf=0)

    def add_row(appliance: str, model: str, scores: Scores) -> None:
        lines.append(
            f"| {appliance} | {model} | {scores.n} | {_percent(scores.hit1, scores.n)} "
            f"| {_percent(scores.hit3, scores.n)} | {_percent(scores.ftf, scores.n)} |"
        )

    for appliance in _appliance_order(names):
        add_row(appliance, "FixFirst", fixfirst.get(appliance, empty))
        add_row(appliance, "Baseline", baseline.get(appliance, empty))
    add_row("overall", "FixFirst", combine(fixfirst))
    add_row("overall", "Baseline", combine(baseline))
    return "\n".join(lines)


@contextmanager
def use_history_file(path: Path, expected_jobs: int) -> Iterator[int]:
    """Index ``path`` and make ``predict`` use that index until the block exits.

    ``predict`` calls ``load_index()`` with no arguments, and ``load_index``
    reads ``JOBS_PATH``. Installing the history file as ``JOBS_PATH`` is what
    keeps the test jobs out of the index. The previously loaded index is put
    back when the block exits.
    """
    import fixfirst.predictor as predictor

    previous_path = predictor.JOBS_PATH
    previous_index = getattr(predictor, "_INDEX", None)
    resolved = path.resolve()
    predictor.JOBS_PATH = resolved
    if hasattr(predictor, "_INDEX"):
        predictor._INDEX = None
    try:
        loaded = predictor.jobs_loaded()
        if loaded != expected_jobs:
            raise RuntimeError(
                f"Index loaded {loaded} jobs from the history slice; expected {expected_jobs}."
            )
        yield loaded
    finally:
        predictor.JOBS_PATH = previous_path
        if hasattr(predictor, "_INDEX"):
            predictor._INDEX = previous_index


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read ``--mode`` and ``--limit`` for the command-line backtest."""
    parser = argparse.ArgumentParser(description="Score FixFirst against a most-common-parts baseline.")
    parser.add_argument(
        "--mode",
        choices=("deterministic", "hybrid"),
        default="deterministic",
        help="deterministic scores retrieval only. hybrid also re-ranks with the LLM.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="How many test jobs the hybrid comparison scores. Default 100 to control cost.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def render_hybrid_comparison(deterministic: Scores, hybrid: Scores, jobs: int) -> str:
    """Build a deterministic vs hybrid table for the same test jobs."""

    def row(name: str, scores: Scores) -> str:
        return (
            f"| {name} | {scores.n} | {_percent(scores.hit1, scores.n)} "
            f"| {_percent(scores.hit3, scores.n)} | {_percent(scores.ftf, scores.n)} |"
        )

    lines = [
        "",
        (
            f"Hybrid comparison uses the first {jobs} test jobs so the "
            "language-model re-ranker stays bounded."
        ),
        "Deterministic and hybrid are scored on that same slice.",
        "",
        "| Model | Jobs | hit@1 | hit@3 | Simulated first-time-fix |",
        "|---|---:|---:|---:|---:|",
        row("Deterministic", deterministic),
        row("Hybrid", hybrid),
    ]
    return "\n".join(lines)


def _score_mode(mode: str, rows: Sequence[Mapping[str, str]]) -> dict[str, Scores]:
    """Score ``rows`` with ``PREDICTOR_MODE`` set to ``mode`` for this call only."""
    previous = os.environ.get("PREDICTOR_MODE")
    os.environ["PREDICTOR_MODE"] = mode
    try:
        return evaluate(rows, predict_parts)
    finally:
        if previous is None:
            os.environ.pop("PREDICTOR_MODE", None)
        else:
            os.environ["PREDICTOR_MODE"] = previous


def predict_parts(row: Mapping[str, str]) -> list[str]:
    """Return the part numbers ``predict`` would tell the technician to carry."""
    from fixfirst.predictor import predict

    error_code = row.get("error_code", "").strip() or None
    response = predict(
        brand=row["brand"],
        appliance=row["appliance"],
        model_number=row["model_number"],
        symptom=row["symptom"],
        error_code=error_code,
        top_k=3,
    )
    return [part.part_number for part in response.parts]


def _span(rows: Sequence[Mapping[str, str]]) -> tuple[str, str]:
    dates = [row["date"] for row in rows]
    return min(dates), max(dates)


def main(argv: Sequence[str] | None = None) -> None:
    """Split the history, score FixFirst and the baseline, and write the report."""
    args = parse_args(argv)
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    if not JOBS_PATH.is_file():
        raise SystemExit(f"Missing job history: {JOBS_PATH}")

    rows = read_jobs(JOBS_PATH)
    history, test = split_by_date(rows)
    with tempfile.TemporaryDirectory(prefix="fixfirst-history-") as tmp:
        history_file = Path(tmp) / "history.csv"
        write_jobs(history_file, history)
        note = f"load_index on the history slice only ({len(history)} jobs)"
        with use_history_file(history_file, expected_jobs=len(history)):
            fixfirst_scores = _score_mode("deterministic", test)
            baseline_scores = evaluate(test, ApplianceBaseline(history).predict)
            hybrid_block = ""
            if args.mode == "hybrid":
                sample = test[: args.limit]
                deterministic_sample = combine(_score_mode("deterministic", sample))
                hybrid_sample = combine(_score_mode("hybrid", sample))
                hybrid_block = "\n" + render_hybrid_comparison(
                    deterministic_sample,
                    hybrid_sample,
                    len(sample),
                )

    report = render_report(
        history_count=len(history),
        test_count=len(test),
        history_span=_span(history),
        test_span=_span(test),
        fixfirst=fixfirst_scores,
        baseline=baseline_scores,
        index_note=note,
    )
    report = f"{report}{hybrid_block}"
    print(report)
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
